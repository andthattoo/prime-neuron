"""Checks for direct integer search on five distinct binary tasks."""

from itertools import product
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prime_neuron import mod_tasks_direct as tasks


def penultimate():
    # h0 stores the current bit and h1 stores the previous bit.
    w = np.zeros((10, 10), np.int32)
    w[1, 0] = 1
    e = np.zeros((10, 2), np.int32)
    e[0, 1] = 1
    v = np.zeros(10, np.int32)
    v[1] = 1
    return dict(arm="joint", seed=42, moduli=list(tasks.PRIMES), W=w, E=e, v=v, bias=-1)


class DirectTests(unittest.TestCase):
    def test_label_mapping_and_leading_zeroes(self):
        expected = tuple(
            "".join(bits) for n in range(1, 7) for bits in product("01", repeat=n)
        )
        self.assertEqual(tasks.WORDS, expected)
        self.assertEqual(len(tasks.WORDS), 126)
        self.assertEqual(tasks.PRIMES, (5, 7, 11, 13, 17))
        for w in expected:
            odd = first = prior = previous = contains = remainder = 0
            for i, char in enumerate(w):
                bit = int(char)
                if not i:
                    first = bit
                odd ^= bit
                contains |= previous & bit
                prior, previous = previous, bit
                remainder = (remainder * 2 + bit) % 3
            self.assertEqual(
                tasks.targets(w), (odd, first, prior, contains, int(remainder == 0))
            )
        for bad in ("2", "", "1x"):
            with self.assertRaises(ValueError):
                tasks.targets(bad)

    def test_final_bit_only_and_storage(self):
        model = penultimate()
        for p in tasks.PRIMES:
            expected = sum(
                tasks.targets(w)[2] != y
                for w, y in zip(tasks.WORDS, tasks.LABELS[p], strict=True)
            )
            self.assertEqual(tasks.errors(model, p), expected)
        self.assertEqual(tasks.errors(model, 11), 0)
        self.assertEqual(tasks.storage(model), 136)
        self.assertEqual(tasks.storage(dict(model, arm="independent", moduli=[5])), 660)
        for bad in (
            dict(model, bias=-129),
            dict(model, W=[[1]]),
            dict(model, moduli=[11]),
        ):
            with self.assertRaises(ValueError):
                tasks.storage(bad)

    @unittest.skipUnless(shutil.which("clang++"), "Requires clang++")
    def test_same_initialization_and_training_replay(self):
        with TemporaryDirectory() as folder:
            program = Path(folder) / "direct"
            tasks.compile_search(program)
            first_networks = []
            for arm, moduli in tasks.JOBS:
                first, _ = tasks.fit(program, 42, arm, moduli, budget=1, restart=16)
                first_networks.append(
                    tuple(str(first[k]) for k in ("W", "E", "v", "bias"))
                )
                model, log = tasks.fit(program, 42, arm, moduli, budget=300, restart=16)
                self.assertEqual(log["passes"], log["steps"] * len(moduli))
                self.assertEqual(log["updates"], 126 * log["passes"])
                self.assertEqual(log["moves"], log["steps"] - (log["steps"] + 15) // 16)
                self.assertLessEqual(log["conflict"], log["improves"])
                self.assertLessEqual(log["traded"], log["accepted"])
                if arm == "independent":
                    self.assertEqual(log["conflict"], 0)
                    self.assertEqual(log["traded"], 0)
                scores = [tasks.errors(model, p) for p in moduli]
                self.assertEqual(list(map(int, log["errors"].split())), scores)
                self.assertAlmostEqual(log["train_accuracy"], 1 - np.mean(scores) / 126)
            self.assertEqual(len(set(first_networks)), 1)
