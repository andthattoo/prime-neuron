"""Compare exact aggregate fitting against independent, direct enumeration."""

import unittest
from itertools import product

import numpy as np

from prime_neuron import prime_count as pc


def brute_force(ids, targets, high_bit):
    answers = set()
    for pair in product((2, 3, 4, 5), repeat=2):
        for table in product(range(16), repeat=2):
            if any(e % p >= 4 for e in table for p in pair):
                continue
            counts = []
            for seq in ids:
                state = count = 0
                for token in seq:
                    state = table[token] % pair[state % 2]
                    count += int(state >= 2 if high_bit else state == 2)
                counts.append(count)
            if np.array_equal(counts, targets):
                answers.add((pair, table))
    return answers


class PrimeCountTests(unittest.TestCase):
    def test_repeated_tokens_and_unresolved_choices(self):
        # Raw integers mapping to the same behavior must all be recovered.
        ids = np.array([[0, 0, 1, 1], [1, 0, 0, 0]])
        for high_bit in (False, True):
            for y in (np.array([1, 0]), np.array([0, 0])):
                fits = pc.fit(ids, y, vocab=2, moduli=(2, 3, 4, 5), high_bit=high_bit)
                found = [
                    (f.model.moduli, table)
                    for f in fits
                    for table in product(*f.choices)
                ]
                self.assertEqual(len(found), len(set(found)))
                self.assertEqual(set(found), brute_force(ids, y, high_bit))

    def test_contradictory_totals(self):
        ids = np.array([[0, 1, 0, 1]] * 2)
        self.assertEqual(pc.fit(ids, np.array([0, 1]), vocab=2), [])

    def test_state_three_and_bounds(self):
        ids = np.array([[0, 0, 0]])
        self.assertEqual(pc.Neuron((4, 5), (3,)).predict(ids).item(), 0)
        self.assertEqual(pc.Neuron((4, 5), (3,), True).predict(ids).item(), 3)
        with self.assertRaises(ValueError):
            pc.Neuron((5, 3), (4,))
        with self.assertRaises(ValueError):
            pc.fit(ids, np.array([0]), vocab=999_998)

    def test_blinded_fit_recovers_rule_but_multiple_moduli(self):
        ids, y, permutation = pc.training_data(42)
        fits = pc.fit(permutation[ids[:512]], y[:512])
        pairs = {f.model.moduli for f in fits}
        self.assertEqual(len({f.behavior for f in fits}), 1)
        self.assertEqual(len([p for p in pairs if set(p) <= pc.PRIMES]), 14)
        self.assertTrue({(2, 3), (5, 3), (6, 4)} <= pairs)
        self.assertFalse(any(a == b for a, b in pairs))
        for f in fits:
            self.assertEqual(f.model.stored, 38)
            self.assertTrue(pc.certified(pc._restore(f.model, permutation)))
            np.testing.assert_array_equal(f.model.predict(permutation[ids]), y)

    def test_accumulator_does_not_wrap_or_count_a_leading_letter(self):
        model = pc.Neuron((2, 3), (2, 1))
        ids = np.tile([1, 0], (1, 2048))
        self.assertEqual(model.predict(ids).item(), 2048)
        self.assertEqual(model.predict(ids[:, ::-1]).item(), 2047)
        self.assertEqual(model.predict(ids[:, :0]).item(), 0)


if __name__ == "__main__":
    unittest.main()
