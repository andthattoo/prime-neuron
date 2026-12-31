"""Check the exact C++ counts using reachable pairs instead of minimization."""

import csv
from itertools import product
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "02-two-cell-capacity"
BANKS = {"prime": (5, 7, 11), "composite": (6, 9, 10)}


def transitions(rows, p):
    result = []
    for state in range(16):
        for x in (0, 1):
            dest = 0
            for a, b, e0, e1 in rows:
                z = a * (state // 4) + b * (state % 4) + (e0, e1)[x]
                dest = 4 * dest + (z % p % 4 if p else max(0, min(z, 3)))
            result.append(dest)
    return result


def equivalent(left, right):
    pending = [(0, 0)]
    seen = set(pending)
    for i, j in pending:
        for x in (0, 1):
            a, b = left[2 * i + x], right[2 * j + x]
            if (a >= 8) != (b >= 8):
                return False
            if (a, b) not in seen:
                seen.add((a, b))
                pending.append((a, b))
    return True


def recount(arm):
    """All independent weights, or {-1,0,1}^8 for the two modular banks."""
    bank = BANKS.get(arm, (0,))
    signs = (-1, 1)
    w = range(-1, 2) if arm in BANKS else signs
    e = range(4) if arm == "independent" else w
    buckets = {}

    def identify(machine):
        # A short prefix only narrows the list of possible matches.
        states = [0]
        for i in range(15):
            states.extend(machine[2 * states[i] : 2 * states[i] + 2])
        key = bytes(v >= 8 for v in states[1:])
        bucket = buckets.setdefault(key, [])
        for index, previous in enumerate(bucket):
            if equivalent(machine, previous):
                return key, index
        bucket.append(machine)
        return key, len(bucket) - 1

    constants = {identify([v] * 32) for v in (0, 8)}
    domains = [set() for _ in bank]
    valid = set()
    for rows in product(product(w, w, e, e), repeat=2):
        ids = tuple(identify(transitions(rows, p)) for p in bank)
        for domain, idx in zip(domains, ids, strict=True):
            if idx not in constants:
                domain.add(idx)
        if len(set(ids)) == 3 and constants.isdisjoint(ids):
            valid.add(ids)
    n = len(set.union(*domains))
    if len(bank) == 1:
        return [n, n, n, n, n * (n - 1) * (n - 2)]
    return [*map(len, domains), n, len(valid)]


class TwoCellTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_product_equivalence(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "capacity"
            run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    str(ROOT / "tools" / "two_cell_capacity.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            output = check_output([exe, "--small"], text=True)
        rows = list(csv.DictReader(output.splitlines()))
        self.assertEqual([r["arm"] for r in rows], ["independent", "binary", *BANKS])
        with (REPORT / "summary.csv").open() as f:
            saved = list(csv.DictReader(f))
        self.assertEqual(rows[:2], saved[:2])
        for r in rows:
            actual = [
                int(r[k]) for k in ("slot0", "slot1", "slot2", "union", "triples")
            ]
            self.assertEqual(actual, recount(r["arm"]), r["arm"])

    def test_composite_witnesses(self):
        # The first and third selectors compute last bit and parity.
        middle = {
            "penultimate": ((3, 3, 0, -4), (-3, -3, -2, -4)),
            "divisible3": ((-3, -2, -2, -4), (0, -1, 0, -3)),
            "ones_mod3": ((-3, 2, -2, -4), (0, 1, 0, -2)),
        }
        with (REPORT / "summary.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["arm"] == "composite")
        self.assertEqual(
            set(row["assignments"].split()), {f"last/{name}/parity" for name in middle}
        )
        for name, rows in middle.items():
            machines = [transitions(rows, p) for p in BANKS["composite"]]
            # Track the reference value mod 3, count mod 3, parity and last bit.
            pending = [((0, 0, 0), 0, 0, 0, 0)]
            seen = set(pending)
            for states, value, count, parity, last in pending:
                for x in (0, 1):
                    dest = tuple(
                        m[2 * s + x] for m, s in zip(machines, states, strict=True)
                    )
                    v, c, y = (2 * value + x) % 3, (count + x) % 3, parity ^ x
                    expected = {
                        "penultimate": last,
                        "divisible3": v == 0,
                        "ones_mod3": c == 0,
                    }
                    self.assertEqual(
                        tuple(s >= 8 for s in dest), (x, expected[name], y)
                    )
                    item = (dest, v, c, y, x)
                    if item not in seen:
                        seen.add(item)
                        pending.append(item)
