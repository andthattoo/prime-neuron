"""Verify selectable-modulus witnesses on every nonempty input."""

import csv
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "02-selectable-moduli"
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53}
LITERAL = set(range(2, 16))
OPTIONS = {
    "prime4": LITERAL & PRIMES,
    "composite4": LITERAL - PRIMES,
    "literal4": LITERAL,
    "prime_index": PRIMES,
    "offset2": set(range(2, 18)),
}


def reference(name, s, bit):
    if name == "first":
        return (bit if s is None else s,) * 2
    if name == "last":
        return bit, bit
    if name == "penultimate":
        return bit, s or 0
    if name == "parity":
        return ((s or 0) ^ bit,) * 2
    if name in {"divisible3", "ones_mod3"}:
        remainder = ((s or 0) * (2 if name == "divisible3" else 1) + bit) % 3
        return remainder, remainder == 0
    if name in {"contains01", "contains11"}:
        match = s == 2 or (s == int(name[-2]) and bit)
        return (2 if match else bit), bool(match)
    raise ValueError(name)


class SelectableTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_brute_force(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "flex"
            run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    str(ROOT / "tools" / "selectable_moduli.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            self.assertEqual(check_output([exe, "--self-test"], text=True), "ok\n")

    def test_witnesses(self):
        sets = {arm: set() for arm in OPTIONS}
        with (REPORT / "witnesses.csv").open() as f:
            for row in csv.DictReader(f):
                arm = row["arm"]
                names = [row[f"task{i}"] for i in range(3)]
                selectors = [int(row[f"p{i}"]) for i in range(3)]
                self.assertEqual(len(set(names)), 3)
                self.assertEqual(len(set(selectors)), 3)
                self.assertLessEqual(set(selectors), OPTIONS[arm])
                sets[arm].add(frozenset(names))
                weights = [
                    int(row[k]) for k in "w00 w01 e00 e01 w10 w11 e10 e11".split()
                ]
                self.assertTrue(all(-4 <= v <= 3 for v in weights))
                for name, p in zip(names, selectors, strict=True):
                    pending = [(0, 0, None)]
                    seen = set(pending)
                    for a, b, s in pending:
                        for x in (0, 1):
                            u = (
                                (weights[0] * a + weights[1] * b + weights[2 + x])
                                % p
                                % 4
                            )
                            v = (
                                (weights[4] * a + weights[5] * b + weights[6 + x])
                                % p
                                % 4
                            )
                            t, correct = reference(name, s, x)
                            self.assertEqual(u >= 2, correct, row)
                            if (u, v, t) not in seen:
                                seen.add((u, v, t))
                                pending.append((u, v, t))
        with (REPORT / "summary.csv").open() as f:
            for r in csv.DictReader(f):
                self.assertEqual(len(sets[r["arm"]]), int(r["named_sets"]))
                self.assertEqual(int(r["named_triples"]), 6 * int(r["named_sets"]))
                self.assertEqual(int(r["ordered_triples"]), 6 * int(r["sets"]))
