"""Independent checks of equivalence classes, compression and literal witnesses."""

import csv
from itertools import product
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prime_neuron import mod_capacity as cap
from prime_neuron.mod_capacity_banks import SELECTORS

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "01-one-cell-capacity"


def canonical(code):
    """Minimize by partition refinement, then number reachable classes by BFS."""
    dest = [((code >> (2 * h)) & 3, (code >> (8 + 2 * h)) & 3) for h in range(4)]
    colors = [0, 0, 1, 1]
    while True:
        ids = {}
        new = [
            ids.setdefault((c, colors[x], colors[y]), len(ids))
            for c, (x, y) in zip(colors, dest, strict=True)
        ]
        if colors == new:
            break
        colors = new
    order = [colors[0]]
    key = []
    for c in order:
        h = colors.index(c)
        key.append(int(h >= 2))
        for nxt in dest[h]:
            if colors[nxt] not in order:
                order.append(colors[nxt])
            key.append(order.index(colors[nxt]))
    return tuple(key)


def literal(lut, w, a, b, bias=0, p=0):
    code = 0
    for x, offset in enumerate((a, b)):
        for h in range(4):
            z = int(w) * h + int(offset) + int(bias)
            v = z % p % 4 if p else min(3, max(0, z))
            code += v << (8 * x + 2 * h)
    return int(lut[code])


def rule(name, residue):
    # Return an initial reference state, transition and output test.
    if name == "last":
        return 0, lambda s, x: x, bool
    if name == "parity":
        return 0, lambda s, x: s ^ x, bool
    if name == "penultimate":
        return 0, lambda s, x: (2 * s + x) % 4, lambda s: s >= 2
    if name == "ones_mod3":
        return 0, lambda s, x: (s + x) % 3, lambda s: s == residue
    if name == "first":
        return None, lambda s, x: x if s is None else s, bool
    if name in ("contains01", "contains11"):
        start_bit = int(name == "contains11")
        return (
            0,
            lambda s, x: 2 if s == 2 or s == 1 and x else int(x == start_bit),
            lambda s: s == 2,
        )
    raise AssertionError(name)


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lut, cls.ids = cap.catalog()

    def test_minimized_dfa_partitions(self):
        # All cells reject the empty word. Equality with or without it
        # therefore induces the same partition over cell transition tables.
        classes = {}
        for code, idx in enumerate(self.lut):
            self.assertEqual(classes.setdefault(canonical(code), idx), idx)
        self.assertEqual(len(classes), len(self.ids))
        self.assertEqual(len(classes), 13294)
        impossible = {k for k, v in cap.targets(self.ids).items() if v is None}
        self.assertEqual(impossible, {"ones_mod3", "divisible3"})

    def test_exact_search_reductions(self):
        vals = np.array([-128, -8, -1, 0, 1, 7, 127], dtype=np.int32)
        biases = np.array([-8, -2, 0, 5, 7], dtype=np.int32)
        for bank in cap.BANKS.values():
            actual = cap.modular(self.lut, bank, vals).ravel()
            expected = [
                cap.pack(*(literal(self.lut, *abc, p=p) for p in bank))
                for abc in product(vals, repeat=3)
            ]
            np.testing.assert_array_equal(actual, expected)
        full = {
            cap.pack(*(literal(self.lut, *abc, bias=b) for b in triple))
            for abc in product(vals, repeat=3)
            for triple in product(biases, repeat=3)
        }
        np.testing.assert_array_equal(
            cap.cartesian(cap.clipped(self.lut, vals, biases)), sorted(full)
        )
        cells = [literal(self.lut, *abc) for abc in product(cap.NIBBLE, repeat=3)]
        np.testing.assert_array_equal(cap.one_slot(self.lut, cap.NIBBLE).ravel(), cells)
        self.assertEqual(len(set(cells)), 62)

    def test_all_witnesses_by_reachable_states(self):
        with (REPORT / "witnesses.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 27)
        with (REPORT / "banks_witnesses.csv").open() as f:
            extra = list(csv.DictReader(f))
        with (REPORT / "banks.csv").open() as f:
            self.assertEqual(
                len(extra), sum(int(r["named_triples"]) for r in csv.DictReader(f))
            )
        for row in rows + extra:
            values = list(map(int, row["coefficients"].split()))
            bank = tuple(values[-3:])
            self.assertTrue(set(bank) <= set(SELECTORS[row["arm"]]))
            self.assertEqual(len(set(bank)), 3)
            cap.check_model(row["arm"], values, bank=bank if row in extra else None)
            w, a, b, *bank = values
            for j, p in enumerate(bank):
                start, step, yes = rule(row[f"slot{j}"], int(row["count_residue"]))
                seen = set()
                pending = [(0, start)]
                for h, s in pending:
                    if (h, s) in seen:
                        continue
                    seen.add((h, s))
                    for x in (0, 1):
                        nh, ns = (w * h + (a, b)[x]) % p % 4, step(s, x)
                        self.assertEqual(nh >= 2, yes(ns), row)
                        pending.append((nh, ns))

    def test_parameter_guard(self):
        for a in cap.ARMS:
            values = [0] * len(cap.LAYOUT[a])
            if a in cap.BANKS:
                values[-3:] = cap.BANKS[a]
            self.assertEqual(cap.check_model(a, values), 9 if a == "independent" else 6)
            with self.assertRaises(ValueError):
                cap.check_model(a, values + [0])
            values[0] = 128
            with self.assertRaises(ValueError):
                cap.check_model(a, values)

    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_latency_kernels(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "latency"
            run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    str(ROOT / "tools" / "cell_latency.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            self.assertEqual(
                check_output([exe, "--self-test"], text=True).strip(), "ok"
            )
