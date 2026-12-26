"""Optional Apple silicon tests for the associative recall baselines."""

from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np

from prime_neuron.recall_data import sample

if find_spec("mlx") is not None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from prime_neuron import recall_transformer as ref


@unittest.skipUnless(
    find_spec("mlx") is not None, "Install optional MLX on Apple silicon"
)
class RecallTransformerTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(42)
        self.rng = np.random.default_rng(42)

    def test_size_includes_frozen_slopes(self):
        for cfg, count, flops in zip(
            ref.CONFIGS, (21_070, 1_191), (406_394, 24_458), strict=True
        ):
            model = ref.Decoder(cfg)
            self.assertEqual(ref.check_size(model, cfg), count)
            trainable = sum(
                p.size for _, p in tree_flatten(model.trainable_parameters())
            )
            self.assertEqual(trainable, count - cfg.depth * len(cfg.slopes))
            self.assertEqual(cfg.forward_flops(9), flops)
            model.extra = mx.zeros((1,))
            with self.assertRaises(ValueError):
                ref.check_size(model, cfg)
            with self.assertRaises(ValueError):
                ref.Decoder(replace(cfg, width=1024))

    def test_no_future_or_query_padding_information(self):
        x, _ = sample(self.rng, 4, length=32)
        suffix = x.copy()
        suffix[:, 7:, 0] = (suffix[:, 7:, 0] + 1) % ref.K
        padded = x.copy()
        padded[:, -1, 2:] = 3
        for cfg in ref.CONFIGS:
            model = ref.Decoder(cfg)
            left = np.asarray(model.hidden(mx.array(x)))
            right = np.asarray(model.hidden(mx.array(suffix)))
            np.testing.assert_allclose(left[:, :7], right[:, :7], atol=1e-6)
            self.assertGreater(float(abs(left[:, 7:] - right[:, 7:]).max()), 1e-4)
            logits = np.asarray(model(mx.array(x)))
            self.assertEqual(logits.shape, (4, ref.V))
            np.testing.assert_array_equal(logits, np.asarray(model(mx.array(padded))))

    def test_train_changes_weights_but_not_slopes(self):
        x, y = sample(self.rng, ref.BATCH)
        for cfg in ref.CONFIGS:
            model = ref.Decoder(cfg)
            step, state = ref.make_step(model, cfg)
            weights = np.asarray(model.classifier.weight).copy()
            ce = step(mx.array(x), mx.array(y))
            mx.eval(ce, state)
            self.assertTrue(np.isfinite(ce.item()))
            self.assertFalse(
                np.array_equal(weights, np.asarray(model.classifier.weight))
            )
            for layer in model.layers:
                np.testing.assert_array_equal(
                    np.asarray(layer.slopes).ravel(), cfg.slopes
                )

    def test_controls_change_only_recency_and_flat_is_permutation_invariant(self):
        x, _ = sample(self.rng, 8, repeat=1.0, conflict=True)
        reversed_records = x.copy()
        reversed_records[:, :-1] = x[:, -2::-1]
        baseline = ref.CONFIGS[1]
        self.assertEqual(baseline.slopes, (0.25,))
        for cfg, slope in zip(ref.RECENCY_CONTROLS, (0.0, 0.0625), strict=True):
            self.assertEqual(cfg, replace(baseline, name=cfg.name, slopes=(slope,)))
            mx.random.seed(42)
            model = ref.Decoder(cfg)
            left = np.asarray(model(mx.array(x)))
            right = np.asarray(model(mx.array(reversed_records)))
            if slope == 0:
                np.testing.assert_allclose(left, right, atol=1e-6)
            else:
                self.assertGreater(float(abs(left - right).max()), 1e-4)

    def test_eval_includes_partial_batch(self):
        x, y = sample(self.rng, 259)
        model = ref.Decoder(ref.CONFIGS[1])
        metrics = ref.evaluate(model, x, y)
        logits = np.asarray(model(mx.array(x)))
        ce = np.logaddexp.reduce(logits, axis=-1) - logits[np.arange(len(y)), y]
        self.assertEqual(metrics["n"], len(y))
        self.assertEqual(metrics["correct"], int((logits.argmax(-1) == y).sum()))
        self.assertAlmostEqual(metrics["nats"], float(ce.mean()), places=5)
