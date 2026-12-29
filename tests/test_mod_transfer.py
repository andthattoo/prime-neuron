"""Cross-check exhaustive transfer metrics independently of the trainer."""

import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prime_neuron import mod_transfer as mt


def perfect():
    # Reverse the class codes. Cell 1 receives the previous digit flag.
    w = np.zeros((10, 10), dtype=int)
    w[1, 0] = 1
    e = np.zeros((10, 2), dtype=int)
    e[0, 0] = 1
    v = np.zeros(10, dtype=int)
    v[0], v[1] = -1, 1
    return dict(
        seed=42,
        arm="shared",
        moduli=list(mt.PRIMES),
        W=w,
        E=e,
        v=v,
        bias=-1,
        codes=[1] * 26 + [0] * 10,
    )


class TransferTest(unittest.TestCase):
    def test_digits_and_unused_state(self):
        model = perfect()
        model["E"][9, 0] = 5
        a, x = mt._trace(model, 5)
        b, y = mt._trace(model, 7)
        for r in (a, b):
            self.assertEqual(r["accuracy"], 1)
            self.assertEqual(r["step_accuracy"], 1)
            self.assertEqual(r["trajectory_accuracy"], 1)
        self.assertEqual(a["wrap_fraction"], 0.05)
        self.assertEqual(a["projection_changed"], 0.05)
        self.assertEqual(b["wrap_fraction"], 0)
        d = mt._difference(x, y)
        self.assertEqual(d["state_fraction"], 0.5)
        self.assertEqual(d["cell_fraction"], 0.05)
        self.assertEqual(d["pulse_fraction"], 0)
        self.assertEqual(d["pulse_sequences_changed"], 0)

    def test_compare_to_uncompressed_sequences(self):
        rng = np.random.default_rng(55)
        model = perfect()
        model["W"] = rng.integers(-128, 128, (10, 10))
        model["E"] = rng.integers(-128, 128, (10, 2))
        model["v"] = rng.integers(-128, 128, 10)
        bits = np.array(list(product((0, 1), repeat=12)))
        fires = np.zeros_like(bits, dtype=bool)
        fires[:, 1:] = (bits[:, :-1] == 1) & (bits[:, 1:] == 0)
        for p in (0, -1, 4, 5, 9):
            actual, trace = mt._trace(model, p)
            h = np.zeros((10, 4096), dtype=int)
            pulses = []
            for t, x in enumerate(bits.T):
                z = model["W"] @ h + model["E"][:, 1 - x]
                h = np.clip(z, 0, 3) if p == 0 else (z % (4 if p == -1 else p)) % 4
                predicted = model["v"] @ h + model["bias"] >= 0
                np.testing.assert_array_equal(h.T, trace[t][0].repeat(2 ** (11 - t), 0))
                pulses.append(predicted)
            y = np.stack(pulses, axis=1)
            self.assertEqual(actual["accuracy"], np.mean(y.sum(1) == fires.sum(1)))
            self.assertAlmostEqual(actual["step_accuracy"], np.mean(y == fires))
            self.assertEqual(
                actual["trajectory_accuracy"], np.mean((y == fires).all(1))
            )

    def test_pooled_matrix_and_pattern_reduction(self):
        bad = perfect()
        bad["codes"][0] = 0
        with self.assertRaises(ValueError):
            mt._trace(bad, 5)
        data = [
            dict(perfect(), seed=i, arm="independent", moduli=[p])
            for p in mt.PRIMES
            for i in range(2)
        ]
        with TemporaryDirectory() as d:
            mt.run(iter(data + [perfect()]), d)

            def rows(file):
                with (Path(d) / file).open() as src:
                    return list(csv.DictReader(src))

            matrix = rows("independent_matrix.csv")
            self.assertEqual(len(matrix), 25)
            self.assertTrue(all(int(r["seeds"]) == 2 for r in matrix))
            self.assertTrue(all(float(r["accuracy"]) == 1 for r in matrix))
            self.assertEqual(len(rows("field_differences.csv")), 10)
            self.assertEqual(len(rows("transfer.csv")), 67)
