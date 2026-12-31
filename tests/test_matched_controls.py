"""Verify Experiment 5 matched controls, task scaling and latency invariants."""

import csv
import math
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "05-matched-controls"


def dense_modulus(code):
    return 4 if code == 0 else code + 2 + (code + 1) // 3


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
    if name == "alternating":
        bad = s is not None and (s == 2 or s == bit)
        return (2 if bad else bit), not bad
    raise ValueError(name)


def step_and_readout(arm, trunk, code, a, b, x):
    if arm in {"offset_mod", "dense_mod"}:
        p = 2 + code if arm == "offset_mod" else dense_modulus(code)
        u = ((trunk[0] * a + trunk[1] * b + trunk[2 + x]) % p) % 4
        v = ((trunk[4] * a + trunk[5] * b + trunk[6 + x]) % p) % 4
        return u, v, u >= 2
    if arm == "clip_bias":
        b0, b1 = (code & 3) - 2, ((code >> 2) & 3) - 2
        u = min(3, max(0, trunk[0] * a + trunk[1] * b + trunk[2 + x] + b0))
        v = min(3, max(0, trunk[4] * a + trunk[5] * b + trunk[6 + x] + b1))
        return u, v, u >= 2
    if arm in {"clip_quad_head", "clip_linear_head"}:
        u = min(3, max(0, trunk[0] * a + trunk[1] * b + trunk[2 + x]))
        v = min(3, max(0, trunk[4] * a + trunk[5] * b + trunk[6 + x]))
        if arm == "clip_quad_head":
            q = (u >= 2) + 2 * (v >= 2)
            return u, v, bool((code >> q) & 1)
        u0, u1 = (code & 3) - 2, ((code >> 2) & 3) - 2
        return u, v, (u0 * (2 * u - 3) + u1 * (2 * v - 3)) >= 0
    if arm == "mod4_bias":
        b0, b1 = code & 3, (code >> 2) & 3
        u = (trunk[0] * a + trunk[1] * b + trunk[2 + x] + b0) & 3
        v = (trunk[4] * a + trunk[5] * b + trunk[6 + x] + b1) & 3
        return u, v, u >= 2
    if arm in {"mod4_quad_head", "mod4_linear_head"}:
        u = (trunk[0] * a + trunk[1] * b + trunk[2 + x]) & 3
        v = (trunk[4] * a + trunk[5] * b + trunk[6 + x]) & 3
        if arm == "mod4_quad_head":
            q = (u >= 2) + 2 * (v >= 2)
            return u, v, bool((code >> q) & 1)
        u0, u1 = code & 3, (code >> 2) & 3
        return u, v, ((u0 * u + u1 * v) & 3) >= 2
    if arm == "mod4_task_input":
        e00, e01, e10, e11 = (
            (code >> 6) & 3,
            (code >> 4) & 3,
            (code >> 2) & 3,
            code & 3,
        )
        e0 = e01 if x else e00
        e1 = e11 if x else e10
        u = (trunk[0] * a + trunk[1] * b + e0) & 3
        v = (trunk[4] * a + trunk[5] * b + e1) & 3
        return u, v, u >= 2
    if arm in {
        "independent_clip",
        "independent_mod4_sign",
        "independent_mod4_mask",
    }:
        def dec_w(bit):
            return bit if arm == "independent_mod4_mask" else (1 if bit else -1)

        w00, w01 = dec_w((code >> 11) & 1), dec_w((code >> 10) & 1)
        e00, e01 = (code >> 8) & 3, (code >> 6) & 3
        w10, w11 = dec_w((code >> 5) & 1), dec_w((code >> 4) & 1)
        e10, e11 = (code >> 2) & 3, code & 3
        z0 = w00 * a + w01 * b + (e01 if x else e00)
        z1 = w10 * a + w11 * b + (e11 if x else e10)
        if arm == "independent_clip":
            u, v = min(3, max(0, z0)), min(3, max(0, z1))
        else:
            u, v = z0 & 3, z1 & 3
        return u, v, u >= 2
    raise ValueError(arm)


class MatchedControlTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_cpp_self_tests(self):
        with TemporaryDirectory() as tmp:
            for src in ("matched_controls.cpp", "two_cell_latency.cpp"):
                exe = Path(tmp) / Path(src).stem
                run(
                    [
                        "clang++",
                        "-std=c++17",
                        "-O3",
                        "-pthread",
                        "-Wall",
                        "-Wextra",
                        "-pedantic",
                        str(ROOT / "tools" / src),
                        "-o",
                        str(exe),
                    ],
                    check=True,
                )
                self.assertEqual(check_output([exe, "--self-test"], text=True), "ok\n")

    def test_witnesses_and_regressions(self):
        with (REPORT / "summary.csv").open() as f:
            summaries = {r["arm"]: r for r in csv.DictReader(f)}
        self.assertEqual(len(summaries), 12)

        for r in summaries.values():
            self.assertLessEqual(int(r["stored_bits"]), 36)
            self.assertLessEqual(int(r["effective_bits"]), 36)
            self.assertEqual(int(r["ordered_triples"]), 6 * int(r["sets"]))
            self.assertEqual(int(r["named_triples"]), 6 * int(r["named_sets"]))

        # Exact regression against Experiment 2 and Experiment 2 follow-up.
        with (ROOT / "results" / "02-selectable-moduli" / "summary.csv").open() as f:
            exp2b = next(r for r in csv.DictReader(f) if r["arm"] == "offset2")
        self.assertEqual(summaries["offset_mod"]["sets"], exp2b["sets"])
        self.assertEqual(
            summaries["offset_mod"]["ordered_triples"], exp2b["ordered_triples"]
        )
        self.assertEqual(summaries["offset_mod"]["named_sets"], exp2b["named_sets"])
        self.assertEqual(
            summaries["offset_mod"]["successful_trunks"], exp2b["successful_weights"]
        )

        with (ROOT / "results" / "02-two-cell-capacity" / "summary.csv").open() as f:
            exp2 = next(r for r in csv.DictReader(f) if r["arm"] == "independent")
        self.assertEqual(summaries["independent_clip"]["union_functions"], exp2["union"])
        self.assertEqual(
            summaries["independent_clip"]["ordered_triples"], exp2["triples"]
        )
        self.assertEqual(
            summaries["independent_clip"]["named_sets"], exp2["named_sets"]
        )

        # Product-automaton verification of every saved witness over all nonempty words.
        seen_sets = {arm: set() for arm in summaries}
        with (REPORT / "witnesses.csv").open() as f:
            for row in csv.DictReader(f):
                arm = row["arm"]
                tasks = [row[f"task{i}"] for i in range(3)]
                codes = [int(row[f"s{i}"]) for i in range(3)]
                trunk = [
                    int(row[k]) for k in "w00 w01 e00 e01 w10 w11 e10 e11".split()
                ]
                self.assertEqual(len(set(tasks)), 3)
                self.assertEqual(len(set(codes)), 3)
                limit = int(summaries[arm]["selector_space"])
                self.assertTrue(all(0 <= c < limit for c in codes))
                seen_sets[arm].add(frozenset(tasks))
                for name, code in zip(tasks, codes, strict=True):
                    pending = [(0, 0, None)]
                    visited = set(pending)
                    for a, b, s in pending:
                        for x in (0, 1):
                            u, v, pred = step_and_readout(arm, trunk, code, a, b, x)
                            t, truth = reference(name, s, x)
                            self.assertEqual(pred, truth, row)
                            if (u, v, t) not in visited:
                                visited.add((u, v, t))
                                pending.append((u, v, t))

        for arm, r in summaries.items():
            self.assertEqual(len(seen_sets[arm]), int(r["named_sets"]), arm)

    def test_scaling_and_latency_consistency(self):
        with (REPORT / "summary.csv").open() as f:
            summaries = {r["arm"]: r for r in csv.DictReader(f)}
        with (REPORT / "scaling.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12 * 9)
        for r in rows:
            k = int(r["k"])
            self.assertEqual(int(r["possible_named_sets"]), math.comb(9, k))
            self.assertEqual(
                int(r["ordered_named_tuples"]),
                math.factorial(k) * int(r["realized_named_sets"]),
            )
            if k == 1:
                self.assertEqual(
                    r["realized_named_sets"], summaries[r["arm"]]["named_individual"]
                )
            if k == 3:
                self.assertEqual(
                    r["realized_named_sets"], summaries[r["arm"]]["named_sets"]
                )
                self.assertEqual(
                    r["successful_trunks"], summaries[r["arm"]]["successful_trunks"]
                )
            if k >= 4:
                # Confirm the two-cell interference ceiling at K >= 4 across all 12 arms.
                self.assertEqual(int(r["realized_named_sets"]), 0)

        by_trial = {}
        with (REPORT / "latency.csv").open() as f:
            for r in csv.DictReader(f):
                t = int(r["trial"])
                by_trial.setdefault(t, {})[(r["arm"], r["kernel"])] = r["checksum"]
        self.assertEqual(len(by_trial), 21)
        for checks in by_trial.values():
            self.assertEqual(
                checks[("offset_mod", "runtime_div")],
                checks[("offset_mod", "switch_div")],
            )
            self.assertEqual(
                checks[("dense_mod", "runtime_div")],
                checks[("dense_mod", "switch_div")],
            )
            self.assertEqual(
                checks[("clip_linear_head", "three_pass")],
                checks[("clip_linear_head", "single_pass")],
            )
            self.assertEqual(
                checks[("mod4_linear_head", "three_pass")],
                checks[("mod4_linear_head", "single_pass")],
            )
