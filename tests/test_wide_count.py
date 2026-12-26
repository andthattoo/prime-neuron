"""Check packing, range, opaque-label search, and sensitivity to the modulus."""

from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from prime_neuron import wide_count as wc


def reference(m, seq):
    h = total = 0
    for token in seq:
        p = m.bank[(m.a * h + m.b) % len(m.bank)]
        h = ((m.embeddings[token] + 1) * 2**m.shift) % p % 4
        total += int(h == 2)
    return total


class WideTests(unittest.TestCase):
    def test_packed_streams_match_unbounded_arithmetic(self):
        rng = np.random.default_rng(51)
        m = wc.Neuron(
            (10**12 + 61, 10**12 + 93, 10**12 + 97, 10**12 + 121),
            3,
            2,
            tuple(range(16)),
        )
        for n in (1, 2, 3, 4, 5, 9, 64):
            x = rng.integers(16, size=(n, 73))
            np.testing.assert_array_equal(
                m.predict(x), [reference(m, row) for row in x.tolist()]
            )
        self.assertEqual(wc.update(15, 10**12 + 61), (2**52 % (10**12 + 61)) % 4)
        with self.assertRaises(ValueError):
            replace(m, shift=62)
        with self.assertRaises(ValueError):
            replace(m, embeddings=(16,))

    def test_all_four_lanes_have_independent_state(self):
        packed = np.array([0b11100100], dtype=np.uint8)
        total = np.zeros(4, dtype=np.int64)
        bank = np.array([5, 7, 11, 13])
        values = np.array([2, 5, 8, 15])
        expected = [
            wc.update(int(e), int(p)) for e, p in zip(values, bank, strict=True)
        ]
        wc._step(packed, values, bank, 1, 0, 48, total)
        self.assertEqual(
            packed.item(), sum(x << (i * 2) for i, x in enumerate(expected))
        )
        np.testing.assert_array_equal(total, np.array(expected) == 2)

    def test_fit_and_no_expansion(self):
        # Repeated symbols and totals only. No digit/letter metadata.
        ids = np.array(list(product((0, 1), repeat=5)))
        y = ((ids[:, :-1] == 0) & (ids[:, 1:] == 1)).sum(1)
        data = [(ids, y)]
        bank = (1003906250041, 1007812500001, 1011718750057, 1015625000029)
        self.assertIsNone(wc.fit(data, bank, vocab=2, shift=0))
        model = wc.fit(data, bank, vocab=2)
        self.assertIsNotNone(model)
        self.assertTrue(wc.exact(model, data))
        self.assertFalse(wc.exact(replace(model, a=0), data))
        self.assertEqual(model.stored, 9)

    def test_merged_model_and_composites(self):
        bank = (1003906250041, 1007812500001, 1011718750057, 1015625000029)
        m = wc.Neuron(bank, 1, 0, (1,) * 26 + (14,) * 10)
        self.assertEqual(m.audit(), ([bank[0], bank[2], bank[3]], None))
        self.assertEqual(m.predict(np.tile([26, 0], (1, 2048))).item(), 2048)
        self.assertIsNotNone(replace(m, a=0).audit()[1])
        for p, q in zip(bank, wc.composites(bank), strict=True):
            self.assertEqual(q % 5, 0)
            self.assertEqual(q % 4, p % 4)
            for e in range(16):
                self.assertEqual(wc.update(e, p), wc.update(e, q))

    def test_prime_construction(self):
        bank = wc.prime_bank(10**6)
        self.assertEqual(len(set(bank)), 256)
        self.assertTrue(
            all(wc.rc._prime(p) and p % 4 == 1 and 10**6 <= p < 2 * 10**6 for p in bank)
        )


if __name__ == "__main__":
    unittest.main()
