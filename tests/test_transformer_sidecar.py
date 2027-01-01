"""Verify Experiment 8 Transformer + Co-Prime Sidecar gradients, monoid scan and CSV invariants."""

from collections import defaultdict
import csv
from pathlib import Path
import shutil
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "08-transformer-sidecar"
EXPECTED_PARAMS = {
    "sw_tf_coprime": 5441,
    "sw_tf_composite": 5465,
    "sw_tf_coprime_nosnap": 5441,
    "sw_tf_coprime_nogate": 5305,
    "sw_tf_selective_lru": 5441,
    "full_tf_only": 5471,
    "sw_tf_only": 5471,
    "coprime_notf": 5401,
}


class TransformerSidecarTests(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("clang++") or shutil.which("g++"), "C++17 compiler required"
    )
    def test_cpp_self_test_and_associative_monoid(self):
        cxx = shutil.which("clang++") or shutil.which("g++")
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "transformer_sidecar"
            run(
                [
                    cxx,
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    "-Wall",
                    "-Wextra",
                    "-pedantic",
                    "-Werror",
                    str(ROOT / "tools" / "transformer_sidecar.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            self.assertEqual(check_output([exe, "--self-test"], text=True), "ok\n")

    def test_horizon_and_bit_exact_associative_scan(self):
        with (REPORT / "sidecar_horizon.csv").open() as f:
            rows = list(csv.DictReader(f))
        # (2 arms * 4 modes + 6 arms * 1 mode) * 3 seeds * 10 depths = 420 rows
        self.assertEqual(len(rows), 420)

        by_key = defaultdict(list)
        per_seed = {}
        for r in rows:
            arm = r["arm"]
            params = int(r["params"])
            depth = int(r["depth"])
            acc = float(r["balanced_acc"])
            self.assertEqual(params, EXPECTED_PARAMS[arm])
            self.assertLess(params, 1_000_000)
            self.assertEqual(int(r["in_train_range"]), int(depth <= 24))
            self.assertTrue(0.0 <= acc <= 1.0)
            by_key[(arm, r["mode"], depth)].append(acc)
            per_seed[(arm, int(r["seed"]), r["mode"], depth)] = acc

        # Bit-exact equivalence of fp32, bf16_state, int_wells_48b and assoc_scan_48b on sw_tf_coprime
        for s in range(3):
            for d in (18, 24, 72, 144, 240, 500, 720, 1000, 1154, 1155):
                fp = per_seed[("sw_tf_coprime", s, "fp32", d)]
                for m in ("bf16_state", "int_wells_48b", "assoc_scan_48b"):
                    self.assertEqual(per_seed[("sw_tf_coprime", s, m, d)], fp)

        mean = lambda arm, mode, d: sum(by_key[(arm, mode, d)]) / 3.0
        self.assertGreater(
            mean("sw_tf_coprime", "assoc_scan_48b", 720),
            mean("sw_tf_coprime_nosnap", "fp32", 720) + 0.25,
        )
        self.assertGreater(
            mean("sw_tf_coprime", "assoc_scan_48b", 720),
            mean("sw_tf_selective_lru", "fp32", 720) + 0.20,
        )

    def test_distractor_desert_and_local_order_syntax(self):
        with (REPORT / "sidecar_desert.csv").open() as f:
            drows = list(csv.DictReader(f))
        self.assertEqual(len(drows), 144)

        des = defaultdict(list)
        for r in drows:
            self.assertEqual(int(r["params"]), EXPECTED_PARAMS[r["arm"]])
            des[(r["arm"], r["mode"], int(r["distractor_span"]))].append(
                float(r["balanced_acc"])
            )
        dmean = lambda arm, mode, sp: sum(des[(arm, mode, sp)]) / 3.0
        # At 4,000 distractors, 48-bit associative scan holds 75% while nosnap, LRU and full_tf drop to <= 50%.
        self.assertEqual(dmean("sw_tf_coprime", "assoc_scan_48b", 4000), 0.75)
        for base in ("sw_tf_coprime_nosnap", "sw_tf_selective_lru", "full_tf_only"):
            self.assertLessEqual(dmean(base, "fp32", 4000), 0.51)

        with (REPORT / "sidecar_syntax.csv").open() as f:
            srows = list(csv.DictReader(f))
        self.assertEqual(len(srows), 27)
        syn = defaultdict(list)
        for r in srows:
            syn[(r["arm"], r["mode"])].append(float(r["balanced_acc"]))
        smean = lambda arm, mode="fp32": sum(syn[(arm, mode)]) / 3.0
        # Without causal self-attention, coprime_notf stays near chance (~52%) on VOID order.
        self.assertLess(smean("coprime_notf"), 0.56)
        self.assertGreater(smean("sw_tf_coprime", "assoc_scan_48b"), 0.65)
