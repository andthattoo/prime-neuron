"""Check aggregate-only prime routing against independent enumeration."""

from itertools import product
import unittest

import numpy as np

from prime_neuron import routed_count as rc


def exhaustive(primes, examples):
    # Two opaque tokens. Try every actual embedding, without merging outcomes.
    k = len(primes)
    fits = set()
    for a, b in product(range(k), repeat=2):
        for emb in product(range(16), repeat=2):
            if any(e % primes[(a * h + b) % k] > 3 for h in range(4) for e in emb):
                continue
            for seq, target in examples:
                h = total = 0
                for token in seq:
                    h = emb[token] % primes[(a * h + b) % k]
                    total += h == 2
                if total != target:
                    break
            else:
                fits.add((a, b))
                break
    return fits


class RoutedTests(unittest.TestCase):
    def test_exact_selectors_and_repeat_constraints(self):
        for labels in [(1, 0, 1), (0, 0, 0), (1, 1, 2)]:
            rows = [(0, 0, 1, 1), (1, 0, 0, 0), (0, 1, 0, 1)]
            data = list(zip(rows, labels, strict=True))
            search = rc.Search(data, vocab=2)
            for k in (3, 6, 8):
                primes = rc.bank(k)
                fits = search.fit(primes)
                self.assertEqual({(m.a, m.b) for m in fits}, exhaustive(primes, data))
                for m in fits:
                    np.testing.assert_array_equal(m.predict(np.array(rows)), labels)
        self.assertFalse(rc.Search([([0, 1], 1), ([0, 1], 0)], vocab=2).fit(rc.bank(3)))

    def test_candidate_filter_preserves_all_responses(self):
        for bits in (4, 8):
            for key in [(2, 2, 2, 2), (2, 3, 5, 7), (3, 2, 2, 3), (2, 257, 3, 11)]:
                expected = {}
                for x in range(1 << bits):
                    outcomes = tuple(x % p for p in key)
                    if max(outcomes) < 4:
                        expected.setdefault(outcomes, x)
                self.assertEqual(rc._candidates(key, bits), expected)

    def test_same_tokens_and_learned_256_prime_selector(self):
        data, perm = rc.batches(42, True)
        old, first_perm = rc.batches(42, False)
        np.testing.assert_array_equal(perm, first_perm)
        np.testing.assert_array_equal(
            old[0][0].ravel(), np.concatenate([x.ravel() for x, _ in data])
        )
        self.assertEqual([len(x) for x, _ in data], [512, 256])
        examples = [
            (perm[row].tolist(), int(total))
            for ids, y in data
            for row, total in zip(ids, y, strict=True)
        ]
        fits = rc.Search(examples).fit(rc.bank(256))
        self.assertEqual([(m.a, m.b) for m in fits], [(128, 0)])
        m = fits[0]
        self.assertEqual(m.stored, 294)
        for ids, y in data:
            np.testing.assert_array_equal(m.predict(perm[ids]), y)
        decoded = rc.Neuron(m.primes, m.a, m.b, tuple(m.embeddings[j] for j in perm))
        self.assertEqual(rc.audit(decoded), ([2, 727], None))

    def test_shortest_failure_and_nonparity(self):
        emb = (8,) * 26 + (1,) * 10
        short = rc.Neuron(rc.bank(256), 1, 0, emb)
        long = rc.Neuron(rc.bank(3), 1, 0, emb)
        self.assertEqual(rc.audit(short), ([2, 3, 5, 7], "1aaaa"))
        self.assertEqual(rc.audit(long), ([2, 3, 5], None))
        x = np.array([[26, 0, 0, 0, 0]])
        self.assertEqual(short.predict(x).item(), 2)
        self.assertEqual(long.predict(x).item(), 1)
        for size in range(1, 5):
            ids = np.array(list(product([0, 26], repeat=size)))
            np.testing.assert_array_equal(
                short.predict(ids), rc.task.transition_targets(ids)
            )

    def test_width_and_parameter_limits(self):
        with self.assertRaises(ValueError):
            rc.Neuron((2, 3, 5), 1, 0, (4,))
        with self.assertRaises(ValueError):
            rc.bank(999_962)
        with self.assertRaises(ValueError):
            rc.Neuron((2, 3), 2, 0, (1,))
        with self.assertRaises(ValueError):
            rc.Neuron((2, 4), 1, 0, (1,))

    def test_four_reachable_fields_separate_same_parity_states(self):
        model = rc.Neuron(rc.bank(256), 1, 2, (198,) * 26 + (1,) * 10, bits=8)
        self.assertEqual(rc.audit(model), ([5, 7, 11, 13], None))
        self.assertEqual([198 % model.route(h) for h in range(4)], [3, 2, 0, 3])
        for size in (4, 8):
            ids = np.array(list(product([0, 26], repeat=size)))
            np.testing.assert_array_equal(
                model.predict(ids), rc.task.transition_targets(ids)
            )


if __name__ == "__main__":
    unittest.main()
