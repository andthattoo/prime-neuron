"""Verify Experiment 6 existence witnesses, frozen 88-bit fits and summary totals."""

import csv
import gzip
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "06-trainability-cliff"
MAX_UPDATES = 1 << 25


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


def verify_4cell_exact(arm, weights24, code, task_name):
    p = dense_modulus(code)
    biases = [2 if ((code >> i) & 1) else -2 for i in range(4)]
    pending = [((0, 0, 0, 0), None)]
    seen = set(pending)
    for h, s in pending:
        for x in (0, 1):
            nh = []
            for i in range(4):
                row = weights24[6 * i : 6 * (i + 1)]
                z = (
                    row[0] * h[0]
                    + row[1] * h[1]
                    + row[2] * h[2]
                    + row[3] * h[3]
                    + row[4 + x]
                )
                if arm == "dense_mod_4c":
                    nh.append((z % p) & 3)
                elif arm == "clip_bias_4c":
                    nh.append(min(3, max(0, z + biases[i])))
                elif arm == "clip_head_4c":
                    nh.append(min(3, max(0, z)))
                else:
                    raise ValueError(arm)
            nh = tuple(nh)
            if arm == "clip_head_4c":
                pred = (
                    sum((2 * nh[i] - 3) for i in range(4) if (code >> i) & 1) >= 0
                    if code
                    else False
                )
            else:
                pred = nh[0] >= 2
            ns, truth = reference(task_name, s, x)
            if pred != truth:
                return False
            if (nh, ns) not in seen:
                seen.add((nh, ns))
                pending.append((nh, ns))
    return True


def verify_2cell_22b_exact(arm, w8, code, task_name):
    p = dense_modulus(code)
    pending = [((0, 0), None)]
    seen = set(pending)
    for (h0, h1), s in pending:
        for x in (0, 1):
            z0 = w8[0] * h0 + w8[1] * h1 + w8[2 + x]
            z1 = w8[4] * h0 + w8[5] * h1 + w8[6 + x]
            if arm == "independent_clip_22b":
                nh = (min(3, max(0, z0)), min(3, max(0, z1)))
            elif arm == "independent_mod_22b":
                nh = ((z0 % p) & 3, (z1 % p) & 3)
            else:
                raise ValueError(arm)
            ns, truth = reference(task_name, s, x)
            if (nh[0] >= 2) != truth:
                return False
            if (nh, ns) not in seen:
                seen.add((nh, ns))
                pending.append((nh, ns))
    return True


class TrainabilityCliffTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_cpp_self_test(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "cliff"
            run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    "-Wall",
                    "-Wextra",
                    "-pedantic",
                    str(ROOT / "tools" / "trainability_cliff.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            self.assertEqual(check_output([exe, "--self-test"], text=True), "ok\n")

    def test_constructive_4task_existence_witnesses(self):
        with (REPORT / "existence_witnesses.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 2)
        for r in rows:
            tasks = [r[f"task{i}"] for i in range(4)]
            codes = [int(r[f"c{i}"]) for i in range(4)]
            weights = list(map(int, r["weights_24"].split()))
            self.assertEqual(len(set(tasks)), 4)
            self.assertEqual(len(set(codes)), 4)
            self.assertEqual(len(weights), 24)
            self.assertTrue(all(-4 <= w <= 3 for w in weights))
            self.assertTrue(all(0 <= c < 16 for c in codes))
            for name, code in zip(tasks, codes, strict=True):
                self.assertTrue(
                    verify_4cell_exact("dense_mod_4c", weights, code, name), r
                )

    def test_frozen_runs_and_summary_consistency(self):
        with (REPORT / "summary.csv").open() as f:
            summaries = {(r["arm"], r["optimizer"]): r for r in csv.DictReader(f)}
        self.assertEqual(len(summaries), 15)

        counts = {
            k: {
                "panels": 0,
                "zero": 0,
                "all4": 0,
                "sets": set(),
                "slots": 0,
                "err": 0,
                "upd": [],
            }
            for k in summaries
        }

        with gzip.open(REPORT / "frozen.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                key = (r["arm"], r["optimizer"])
                arm = r["arm"]
                upd = int(r["updates"])
                err = int(r["train_err"])
                exact_slots = int(r["exact_slots"])
                all4 = int(r["all4_exact"])
                self.assertTrue(0 < upd <= MAX_UPDATES)
                self.assertTrue(0 <= err <= 1016)
                self.assertTrue(0 <= exact_slots <= 4)
                self.assertEqual(all4, int(exact_slots == 4))

                vals = list(map(int, r["model"].split()))
                self.assertLess(len(vals), 1_000_000)
                slots = r["slots"].split()
                self.assertEqual(len(slots), 4)

                if arm in {"dense_mod_4c", "clip_bias_4c", "clip_head_4c"}:
                    self.assertEqual(len(vals), 28)
                    self.assertTrue(all(-4 <= v <= 3 for v in vals[:24]))
                    self.assertTrue(all(0 <= c < 16 for c in vals[24:]))
                    if all4:
                        for name, c in zip(slots, vals[24:], strict=True):
                            self.assertTrue(verify_4cell_exact(arm, vals[:24], c, name))
                else:
                    self.assertEqual(len(vals), 36)
                    for idx, name in enumerate(slots):
                        block = vals[9 * idx : 9 * (idx + 1)]
                        w8, c = block[:8], block[8]
                        if arm == "independent_clip_22b":
                            self.assertTrue(all(-4 <= v <= 3 for v in w8[:6]))
                            self.assertTrue(all(-2 <= v <= 1 for v in w8[6:]))
                            self.assertEqual(c, 0)
                        else:
                            self.assertTrue(
                                all(-2 <= w8[j] <= 1 for j in (0, 1, 4, 5, 6, 7))
                            )
                            self.assertTrue(all(-4 <= w8[j] <= 3 for j in (2, 3)))
                            self.assertTrue(0 <= c < 16)
                        if all4:
                            self.assertTrue(verify_2cell_22b_exact(arm, w8, c, name))

                st = counts[key]
                st["panels"] += 1
                st["zero"] += int(err == 0)
                st["all4"] += all4
                if all4:
                    st["sets"].add(int(r["set"]))
                st["slots"] += exact_slots
                st["err"] += err
                st["upd"].append(upd)

        for key, exp in summaries.items():
            st = counts[key]
            self.assertEqual(int(exp["stored_bits"]), 88)
            self.assertEqual(st["panels"], 378)
            self.assertEqual(int(exp["panels"]), 378)
            self.assertEqual(int(exp["zero_train_err_panels"]), st["zero"])
            self.assertEqual(int(exp["exact_all4_panels"]), st["all4"])
            self.assertEqual(int(exp["distinct_sets_solved"]), len(st["sets"]))
            self.assertEqual(int(exp["exact_individual_slots"]), st["slots"])
            self.assertEqual(
                exp["mean_train_err"], f"{st['err'] / st['panels']:.2f}"
            )
            st["upd"].sort()
            self.assertEqual(int(exp["median_updates"]), st["upd"][len(st["upd"]) // 2])
