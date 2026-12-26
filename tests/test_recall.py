"""Cross-check packed event snapshots, candidate search and exact routing claims."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from prime_neuron import recall as r
from prime_neuron.recall_data import sample, many_writes
from prime_neuron.recall_fit import certificate


def scalar(record, cell):
    token = int(record[cell[0]])
    return (((int(cell[2 + token]) + 1) << r.SHIFT) % r.BANK[cell[1]]) & 3


def manual(x, model):
    memory = [[[0] * r.N for _ in range(4)] for _ in range(r.N)]
    for record in x[:-1]:
        states = [scalar(record, c) for c in model.cells]
        for j, e in enumerate(states):
            memory[j][e] = states
    j, e, payload, decoder = model.routes(*x[-1, :2])
    return decoder[memory[j][e][payload]]


class TestEvent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.p = r.random_cells(self.rng)
        self.x, self.y = sample(self.rng, 120, repeat=0.5)

    def test_histogram_uses_last_event(self):
        p = self.p[:6]
        hist = r.counts(self.x, self.y, p)
        expected = np.zeros_like(hist)
        for x, y in zip(self.x, self.y):
            k, f = x[-1, :2]
            latest = np.zeros((len(p) * 4, len(p)), np.uint8)
            for record in x[:-1]:
                h = [scalar(record, cell) for cell in p]
                for i, state in enumerate(h):
                    latest[4 * i + state] = h
            for event, values in enumerate(latest):
                expected[k * r.F + f, event, np.arange(len(p)), values, y] += 1
        np.testing.assert_array_equal(hist, expected)
        with self.assertRaises(ValueError):
            r.counts(self.x, self.y, r.random_cells(self.rng, 65))
        invalid = self.y.copy()
        invalid[0] = r.V
        with self.assertRaises(ValueError):
            r.counts(self.x, invalid, p)

    def test_packed_matches_scalar(self):
        free, shared, _ = r.fit_both(self.p, r.counts(self.x, self.y, self.p))
        x, _ = many_writes(self.rng, 90)
        for model in (free, shared):
            y = r.predict(model, x)
            np.testing.assert_array_equal(y, [manual(row, model) for row in x])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.npz"
                model.save(path)
                np.testing.assert_array_equal(y, r.predict(r.Router.load(path), x))
        self.assertEqual(free.stored, 957)
        self.assertEqual(shared.stored, {"shared": 745, "reverse": 772}[shared.style])

    def test_top_bit_and_missing_event(self):
        free = r.fit_free(self.p, r.counts(self.x, self.y, self.p))
        free.address[:] = [1, 2]
        free.read[:] = [31, 0, 1, 2, 3]
        free.cells[1, 0] = 0
        free.cells[31, 0] = 1
        for cell, goal in ((1, 2), (31, 3)):
            i = next(
                i
                for i, prime in enumerate(r.BANK)
                if ((1 << r.SHIFT) % prime) & 3 == goal
            )
            free.cells[cell, 1] = i
            free.cells[cell, 2:] = 0
        np.testing.assert_array_equal(r.predict(free, self.x), 3)
        np.testing.assert_array_equal(r.predict(free, self.x, "event"), 0)

    def test_search_selects_single_realizable_change(self):
        p = self.p.copy()
        i, choice, before, after = r.improve(self.x, self.y, p, self.rng)
        self.assertGreaterEqual(after, before)
        self.assertEqual(bool(choice), after > before)
        np.testing.assert_array_equal(
            np.delete(self.p, i, axis=0), np.delete(p, i, axis=0)
        )
        for cells, hits in ((self.p, before), (p, after)):
            free = r.fit_free(cells, r.counts(self.x, self.y, cells))
            self.assertEqual(int((r.predict(free, self.x) == self.y).sum()), hits)

    def test_saved_solution_certified_and_long_replay(self):
        folder = Path(__file__).resolve().parents[1] / "results/recall-v1/events"
        for seed in range(42, 47):
            model = r.Router.load(folder / f"shared-{seed}.npz")
            self.assertEqual(model.stored, 745)
            self.assertTrue(all(c["certified"] for c in certificate(model)))
            x, y = sample(self.rng, 6, length=1024, held=True, first=True)
            np.testing.assert_array_equal(r.predict(model, x), y)
            x, y = many_writes(self.rng, 128)
            np.testing.assert_array_equal(r.predict(model, x), y)
            self.assertFalse((r.predict(model, x, "oldest") == y).any())
