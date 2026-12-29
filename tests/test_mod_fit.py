"""Regressions for the five-way experiment, including the trained network."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import shutil

import numpy as np

from prime_neuron import mod_fit as fit, mod_report as report, mod_trace
from prime_neuron.mod_audit import Field


class FitTests(unittest.TestCase):
    def test_data_and_grouping(self):
        self.assertEqual(fit.target("7aa1a0b"), 3)
        self.assertEqual(fit.target("a123"), 0)
        flips = set()
        for seed in fit.SEEDS:
            data, codes, stats = fit.training(seed)
            self.assertEqual(len(set(codes[:26])), 1)
            self.assertEqual(len(set(codes[26:])), 1)
            self.assertNotEqual(codes[0], codes[26])
            flips.add(codes[0])
            self.assertGreaterEqual(stats["patterns"], 112)
            for w, y in data.items():
                text = "".join("a" if int(c) == codes[0] else "0" for c in w)
                self.assertEqual(y, fit.target(text))
        self.assertEqual(flips, {0, 1})

    def test_storage_and_validation(self):
        self.assertEqual(
            [fit.storage(a) for a in fit.ARMS],
            [(168, 1092), (696, 5316), (172, 1124), (172, 1124), (167, 1084)],
        )
        rec = json.loads(mod_trace.SAVED.read_text())[0]
        fit.validate(rec)
        broken = deepcopy(rec)
        broken["W"][8][1] = 128
        with self.assertRaises(ValueError):
            fit.validate(broken)
        with self.assertRaises(ValueError):
            fit.validate(dict(rec, v=[1] * 11))
        with self.assertRaises(ValueError):
            fit.validate(dict(rec, moduli=[5] * 5))

    @unittest.skipUnless(shutil.which("clang++"), "C++17 compiler unavailable")
    def test_native_mean_loss_and_budget(self):
        with TemporaryDirectory() as td:
            program = Path(td) / "trial"
            fit.compile_search(program)
            data = fit.training(42)
            for arm, fields in fit.JOBS:
                result = fit.fit(program, 42, arm, fields, data, 1000, 50)
                for (rec, log), cap in zip(result, (200, 1000), strict=True):
                    self.assertLessEqual(
                        log["passes"] * (5 if arm == "independent" else 1), cap
                    )
                    self.assertEqual(log["steps"] * len(fields), log["passes"])
                    terms = fit.losses(rec, data[0])
                    self.assertAlmostEqual(log["mae"], np.mean(terms) / len(data[0]))
                    self.assertEqual(
                        log["moves"], log["steps"] - (log["steps"] + 49) // 50
                    )
                    self.assertLessEqual(log["traded"], log["accepted"])
                    self.assertLessEqual(log["conflict"], log["improves"])

    def test_example_uses_identical_parameters(self):
        rec = next(
            r
            for r in json.loads(mod_trace.SAVED.read_text())
            if r["seed"] == 59 and r["arm"] == "shared"
        )
        original = deepcopy(rec)
        for cut, expected in [
            (None, [5, 5, 1, 5, 3]),
            ((4, 5), [-1, -1, 1, -1, -1]),
            ((7, 3), [1, 1, -3, 1, -1]),
        ]:
            for p, score in zip(fit.PRIMES, expected, strict=True):
                one, two = mod_trace.trace(rec, "0a", [p], cut)
                self.assertEqual(one["count"], 0)
                self.assertEqual(two["score"], score)
                self.assertEqual(two["count"], int(score >= 0))
                self.assertEqual(
                    Field(rec, p).check(cut=cut).status,
                    "exact" if score >= 0 else "failed",
                )
        self.assertEqual(original, rec)

    def test_one_sided_changes_are_not_reversals(self):
        rows = [
            dict(arm="a", seed="1", modulus=i, essential_cells=c, essential_edges=e)
            for i, c, e in [(5, "1 2", "1>2"), (7, "1 2 3", "1>3")]
        ]
        minima = {("a", "1", 5): {"1 2", "1 3"}, ("a", "1", 7): {"1 2"}}
        result = report.dependencies(rows, minima)
        self.assertEqual(result["reversal_cells"], 0)
        self.assertEqual(result["reversal_edges"], 1)
        self.assertEqual(result["same_minimum_possible"], 1)

    def test_counterexample_replay_and_paired_seed(self):
        models = json.loads(mod_trace.SAVED.read_text())
        saved = mod_trace.SAVED.parent
        audit = report.rows(saved / "audit.csv")
        bykey = {(r["seed"], r["arm"], p): r for r in models for p in r["moduli"]}
        for r in audit:
            key = int(r["seed"]), r["arm"], int(r["modulus"])
            model = bykey[key]
            if r["witness"]:
                steps = list(mod_trace.trace(model, r["witness"], [key[2]]))
                self.assertNotEqual(fit.target(r["witness"]), steps[-1]["count"])
            if r["arm"] == "single":
                self.assertEqual(
                    dict(model, arm="independent"), bykey[key[0], "independent", 11]
                )
        for r in report.rows(saved / "switching.csv"):
            if r["witness"]:
                model = bykey[int(r["seed"]), r["arm"], int(r["moduli"].split()[0])]
                seq = list(map(int, r["moduli"].split()))
                final = list(mod_trace.trace(model, r["witness"], seq))[-1]
                self.assertNotEqual(fit.target(r["witness"]), final["count"])
