"""Check four-state training, reachability and capacity calculations."""

from itertools import product
import re
import unittest

import numpy as np

from prime_neuron import four_count as fc


def encode(strings):
    return np.array([[fc.task.ALPHABET.index(c) for c in s] for s in strings])


def scalar_trace(pair, word, start=0):
    h = start
    trace = []
    for x in word:
        signature = pair & 255 if x else pair >> 8
        h = (signature >> (2 * h)) & 3
        trace.append(h == 2)
    return tuple(trace)


class FourTests(unittest.TestCase):
    def test_run_counts_and_necessity(self):
        prefixes = ["111aaa", "11aaaa", "1aaaaa", "aaaaaa"]
        np.testing.assert_array_equal(fc.targets(encode(prefixes)), [1] * 4)
        next_pulse = [
            next(i for i in range(1, 5) if fc.targets(encode([s + "a" * i]))[0] == 2)
            for s in prefixes
        ]
        self.assertEqual(next_pulse, [4, 3, 2, 1])
        for n in (4, 8, 11):
            strings = ["".join(s) for s in product("z4", repeat=n)]
            expected = [
                sum((len(run) + 1) // 4 for run in re.findall(r"z+", s))
                for s in strings
            ]
            np.testing.assert_array_equal(fc.targets(encode(strings)), expected)

    def test_vectorized_simulator(self):
        for word in (b"", bytes([1, 1, 1]), bytes([0, 1, 1, 1, 0, 1, 0, 1])):
            totals = fc.responses(word)
            for pair in range(0, 65536, 257 - 2):
                self.assertEqual(totals[pair], sum(scalar_trace(pair, word)))
        remaining = np.arange(65536)
        for width in (4, 8):
            for word in product(range(2), repeat=width):
                answer = fc.targets(np.array([[0 if c else 26 for c in word]]))[0]
                remaining = remaining[fc.responses(bytes(word))[remaining] == answer]
        self.assertEqual(set(remaining), set(fc.correct_pairs()))

    def test_behavior_equivalence(self):
        minimal, swapped = fc.minimal_rules()
        probes = list(product(range(2), repeat=4))
        for pair in list(range(0, 65536, 197)) + fc.correct_pairs():
            traces = {tuple(scalar_trace(pair, w, h) for w in probes) for h in range(4)}
            reachable = {0}
            for _ in range(3):
                reachable |= {
                    ((pair >> s) >> (h * 2)) & 3 for h in reachable for s in (0, 8)
                }
            self.assertEqual(minimal[pair], len(reachable) == 4 and len(traces) == 4)
            for w in probes:
                self.assertEqual(
                    scalar_trace(pair, w), scalar_trace(int(swapped[pair]), w)
                )
        self.assertEqual(int(minimal.sum()), 20726)

    def test_exact_search_uses_real_cell(self):
        data, perm = fc.training(42, 768)
        partitions = list(fc.surviving(data))
        self.assertTrue(partitions)
        for arm, bank in fc.banks().items():
            table = fc.signatures(bank)
            index = fc.inventory(table)
            self.assertEqual(int(index[0].sum()), 2**24)
            m, ways = fc.fit(arm, bank, index, partitions)
            self.assertGreater(ways, 0)
            self.assertEqual(m.stored, 44 if arm == "neural" else 295)
            for x, y in data:
                np.testing.assert_array_equal(m.predict(x), y)
            model = fc.Model(arm, m.index, tuple(m.codes[i] for i in perm), bank)
            self.assertEqual(fc.audit(model), (4, None))
            wrong = fc.Model(arm, m.index, (m.codes[0],) * 36, bank)
            _, failure = fc.audit(wrong)
            x = encode([failure])
            self.assertNotEqual(wrong.predict(x)[0], fc.targets(x)[0])
            self.assertEqual(
                fc.capacity(arm, table, index[0])["represented_rules"],
                868 if arm == "neural" else 10363,
            )

    def test_invalid_bit_widths(self):
        with self.assertRaises(ValueError):
            fc.Model("neural", 65536, (1,) * 36, ())
        with self.assertRaises(ValueError):
            fc.Model("small", 0, (16,) * 36, tuple(range(2, 258)))


if __name__ == "__main__":
    unittest.main()
