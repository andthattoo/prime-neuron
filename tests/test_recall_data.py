"""Last-write semantics, paired streams, and shortcut checks for associative recall."""

from itertools import product
from unittest import TestCase

import numpy as np

from prime_neuron import recall_data as data


def reconstruct(x):
    """Use a key-value store, without the generator's anchor or rewrite indices."""
    n = len(x)
    rows = np.arange(n)
    memory = np.full((n, data.K, data.F), -1, dtype=np.int16)
    counts = np.zeros((n, data.K), dtype=np.int16)
    for record in x[:, :-1].transpose(1, 0, 2):
        key = record[:, 0]
        memory[rows, key] = record[:, 1:]
        counts[rows, key] += 1
    key, field = x[:, -1, :2].T
    return memory[rows, key, field], counts


class RecallDataTests(TestCase):
    def check_records(self, x, y, pool):
        self.assertEqual(x.shape[2], 1 + data.F)
        self.assertEqual(y.shape, (len(x),))
        self.assertEqual(x.dtype, np.uint8)
        self.assertTrue((x[:, :, 0] < data.K).all())
        self.assertTrue((x[:, :-1, 1:] < data.V).all())
        self.assertTrue((x[:, -1, 1] < data.F).all())
        np.testing.assert_array_equal(x[:, -1, 2:], 0)
        self.assertFalse(np.shares_memory(x, y))
        # Check the whole empirical query support, not just a single sample.
        key, field = x[:, -1, :2].T
        self.assertEqual(
            set(np.unique(key * data.F + field)), {k * data.F + f for k, f in pool}
        )
        expected, counts = reconstruct(x)
        self.assertTrue((expected >= 0).all())
        np.testing.assert_array_equal(expected, y)
        return counts

    def test_training_and_partition(self):
        seen, held = set(data.SEEN), set(data.HELD)
        self.assertEqual(len(held), 6)
        self.assertFalse(seen & held)
        self.assertEqual(seen | held, set(product(range(data.K), range(data.F))))
        self.assertEqual({k for k, _ in seen}, set(range(data.K)))
        self.assertEqual({f for _, f in seen}, set(range(data.F)))
        x, y = data.training(42)
        self.assertEqual(x.shape, (data.BATCH * data.STEPS, 9, 4))
        counts = self.check_records(x, y, seen)
        q = x[:, -1, 0]
        i = np.arange(len(x))
        repeats = counts[i, q]
        self.assertTrue(np.isin(repeats, (1, 2)).all())
        self.assertAlmostEqual(float(np.mean(repeats == 2)), 0.25, delta=0.01)
        counts[i, q] = 0
        self.assertLessEqual(counts.max(), 1)
        # Each query pair has all four answers at near-uniform frequencies.
        # This checks for an accidental lookup shortcut from query IDs alone.
        for k, f in seen:
            selected = y[(q == k) & (x[:, -1, 1] == f)]
            freqs = np.bincount(selected, minlength=data.V) / len(selected)
            np.testing.assert_allclose(freqs, 1 / data.V, atol=0.055, rtol=0)

    def test_validation_contract(self):
        suite = data.validation(45)
        self.assertEqual(
            set(suite),
            {
                "standard",
                "held",
                "all_keys",
                "overwrite",
                "first_32",
                "overwrite_32",
                "many_writes",
            },
        )
        for name, (x, y) in suite.items():
            with self.subTest(split=name):
                length = {"all_keys": 12, "first_32": 32, "overwrite_32": 32}.get(
                    name, 8
                )
                self.assertEqual(x.shape, (data.N_VALID, length + 1, 4))
                counts = self.check_records(
                    x, y, data.HELD if name == "held" else data.SEEN
                )
                keys = x[:, :-1, 0]
                q, f = x[:, -1, :2].T
                i = np.arange(len(x))
                is_rewrite = name in {"overwrite", "overwrite_32", "many_writes"}
                np.testing.assert_array_equal(counts[i, q], 2 if is_rewrite else 1)
                if is_rewrite:
                    old = (keys == q[:, None]).argmax(axis=1)
                    self.assertTrue((x[i, old, 1 + f] != y).all())
                if name == "first_32":
                    np.testing.assert_array_equal(keys[:, 0], q)
                if name == "many_writes":
                    self.assertTrue(np.isin(counts, (0, 2)).all())
                    np.testing.assert_array_equal((counts == 2).sum(axis=1), 4)
                elif name == "all_keys":
                    np.testing.assert_array_equal(counts, 1)
                elif length <= data.K:
                    counts[i, q] = 0
                    self.assertLessEqual(counts.max(), 1)

    def test_all_writes_conflict_in_every_field(self):
        x, _ = data.validation(42)["many_writes"]
        records = x[:, :-1]
        keys = records[:, :, 0]
        rows = np.arange(len(x))[:, None]
        # Sorting by key aligns each pair. A conflicting value or a second
        # occurrence alone cannot identify the query among the four keys.
        ordered = records[rows, keys.argsort(axis=1)]
        np.testing.assert_array_equal(ordered[:, ::2, 0], ordered[:, 1::2, 0])
        self.assertTrue((ordered[:, ::2, 1:] != ordered[:, 1::2, 1:]).all())
        target = keys == x[:, -1, 0, None]
        self.assertTrue((target.sum(axis=0) > 0).all())

    def test_target_only_change(self):
        # Intervene on the raw record draws before the generator extracts y.
        n = 512
        x, y = data.sample(np.random.default_rng(42), n, repeat=0.25)
        _, length, _ = x.shape
        idx = np.arange(n)
        query, field = x[:, -1, :2].T
        hits = x[:, :-1, 0] == query[:, None]
        last = np.where(hits, np.arange(length - 1), -1).max(axis=1)
        cell = (idx, last, field + 1)
        expected = x.copy()
        expected[cell] = (x[cell] + 1) % data.V

        class ChangeOneCell(np.random.Generator):
            def integers(self, *args, **kwargs):
                draw = super().integers(*args, **kwargs)
                if np.shape(draw) == x.shape:
                    draw[cell] = (draw[cell] + 1) % data.V
                return draw

        changed, answer = data.sample(
            ChangeOneCell(np.random.PCG64(42)), n, repeat=0.25
        )
        np.testing.assert_array_equal(changed, expected)
        np.testing.assert_array_equal(answer, (y + 1) % data.V)

    def test_paired_seed_and_separate_streams(self):
        x, y = data.training(42)
        same_x, same_y = data.training(42)
        np.testing.assert_array_equal(x, same_x)
        np.testing.assert_array_equal(y, same_y)
        first = data.validation(42)
        again = data.validation(42)
        other = data.validation(43)
        self.assertFalse(np.array_equal(x[: data.N_VALID], first["standard"][0]))
        for split, (a, b) in first.items():
            np.testing.assert_array_equal(a, again[split][0])
            np.testing.assert_array_equal(b, again[split][1])
            self.assertFalse(np.array_equal(a, other[split][0]))

    def test_invalid_conditions(self):
        for config in (
            dict(length=1),
            dict(first=True, repeat=0.25),
            dict(repeat=-1),
            dict(repeat=1.1),
        ):
            with self.assertRaises(ValueError):
                data.sample(np.random.default_rng(42), 10, **config)
