"""Verify Experiment 7 BPTT gradients, parameter budgets and benchmark CSV invariants."""

from collections import defaultdict
import csv
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "07-coprime-wells"
EXPECTED_PARAMS = {
    "coprime_wells": 241,
    "composite_wells": 249,
    "continuous_phase": 241,
    "complex_lru": 245,
    "gru": 260,
    "coprime_wells_2L": 115,
    "dihedral_wells": 257,
}


class CoprimeWellsTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_cpp_finite_difference_self_test(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "coprime_wells"
            run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    "-Wall",
                    "-Wextra",
                    "-pedantic",
                    "-Werror",
                    str(ROOT / "tools" / "coprime_wells.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            self.assertEqual(check_output([exe, "--self-test"], text=True), "ok\n")

    def test_suite_a_crt_horizon_extrapolation(self):
        with (REPORT / "horizon.csv").open() as f:
            rows = list(csv.DictReader(f))
        # 5 arms * 3 seeds * 16 depths + 2 int_wells arms * 3 seeds * 16 depths = 336 rows
        self.assertEqual(len(rows), 336)

        by_key = defaultdict(list)
        for r in rows:
            arm = r["arm"]
            params = int(r["params"])
            depth = int(r["depth"])
            acc = float(r["balanced_acc"])
            self.assertEqual(params, EXPECTED_PARAMS[arm])
            self.assertLess(params, 1_000_000)
            self.assertEqual(int(r["in_train_range"]), int(depth <= 120))
            self.assertTrue(0.0 <= acc <= 1.0)
            by_key[(arm, r["mode"], depth)].append(acc)

        for key, vals in by_key.items():
            self.assertEqual(len(vals), 3, key)

        mean = lambda arm, mode, d: sum(by_key[(arm, mode, d)]) / 3.0
        # Co-prime 12-bit integer wells extrapolate nearly 10x past D=120 to D=1154, then alias at CRT=1155.
        for d in (144, 216, 360, 500, 720, 1000, 1154):
            self.assertGreaterEqual(mean("coprime_wells", "int_wells_12b", d), 0.99)
            self.assertGreater(
                mean("coprime_wells", "int_wells_12b", d),
                mean("composite_wells", "fp32", d) + 0.25,
            )
        self.assertLess(mean("coprime_wells", "int_wells_12b", 1155), 0.55)
        self.assertEqual(mean("complex_lru", "fp32", 720), 0.5)
        self.assertLess(mean("gru", "fp32", 1154), 0.56)

    def test_suite_b_long_rollout_and_well_contraction(self):
        with (REPORT / "noise_rollout.csv").open() as f:
            rows = list(csv.DictReader(f))
        # (2 arms * 5 conds + 3 arms * 4 conds) * 3 seeds * 4 lengths = 264 rows
        self.assertEqual(len(rows), 264)

        by_key = defaultdict(list)
        for r in rows:
            arm = r["arm"]
            params = int(r["params"])
            acc = float(r["balanced_acc"])
            self.assertEqual(params, EXPECTED_PARAMS[arm])
            self.assertLess(params, 1_000_000)
            self.assertTrue(0.0 <= acc <= 1.0)
            by_key[(arm, r["condition"], int(r["length"]))].append(acc)

        mean = lambda arm, cond, L: sum(by_key[(arm, cond, L)]) / 3.0
        self.assertGreater(mean("coprime_wells", "int_wells_12b", 10000), 0.99)
        self.assertGreater(
            mean("coprime_wells", "noise_0.04", 10000),
            mean("continuous_phase", "noise_0.04", 10000) + 0.08,
        )
        self.assertGreater(
            mean("coprime_wells", "noise_0.08", 10000),
            mean("continuous_phase", "noise_0.08", 10000) + 0.05,
        )

    def test_suite_c_non_abelian_s3_boundary(self):
        with (REPORT / "s3_boundary.csv").open() as f:
            rows = list(csv.DictReader(f))
        # (4 arms * 3 conds + 3 arms * 2 conds) * 3 seeds * 2 lengths = 108 rows
        self.assertEqual(len(rows), 108)

        by_key = defaultdict(list)
        for r in rows:
            arm = r["arm"]
            params = int(r["params"])
            acc = float(r["balanced_acc"])
            self.assertEqual(params, EXPECTED_PARAMS[arm])
            self.assertLess(params, 1_000_000)
            self.assertTrue(0.0 <= acc <= 1.0)
            by_key[(arm, r["condition"], int(r["length"]))].append(acc)

        mean = lambda arm, cond, L: sum(by_key[(arm, cond, L)]) / 3.0
        for abelian_arm in (
            "coprime_wells",
            "composite_wells",
            "continuous_phase",
            "complex_lru",
            "coprime_wells_2L",
        ):
            self.assertLess(mean(abelian_arm, "fp32_clean", 2000), 0.53)

        self.assertEqual(mean("gru", "fp32_clean", 2000), 1.0)
        # Dihedral wells solves S3 to 1.0000 on 2/3 seeds across clean, noisy and 12b int_wells.
        for cond in ("fp32_clean", "noise_0.05", "int_wells"):
            exact_seeds = sum(
                1 for v in by_key[("dihedral_wells", cond, 2000)] if v >= 0.999
            )
            self.assertEqual(exact_seeds, 2, cond)
