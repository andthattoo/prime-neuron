"""Regression checks for the Experiment 3 benchmark, fitter and verifier."""

import csv
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools import example_fit as fit


class ExampleFitTests(unittest.TestCase):
    def test_task_panel_and_reference_labels(self):
        with (fit.REPORT / "tasks.csv").open() as f:
            panel = {frozenset(row) for row in csv.reader(f)}
        # Only the audit checks the list against the feasibility report.
        source = fit.REPORT.parent / "02-selectable-moduli" / "witnesses.csv"
        with source.open() as f:
            feasible = {
                frozenset(row[f"task{i}"] for i in range(3))
                for row in csv.DictReader(f)
                if row["arm"] == "offset2"
            }
        self.assertEqual(panel, feasible)
        for name in fit.RULES:
            for word in fit.WORDS:
                state = None
                for x in map(int, word):
                    state, bit = fit.transition(name, state, x)
                self.assertEqual(bit, fit.RULES[name](word))

    def test_replay_frozen_models(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            fit.verify(fit.REPORT / "frozen.csv", path)
            self.assertEqual(
                path.read_bytes(), (fit.REPORT / "scores.csv").read_bytes()
            )
            with path.open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 150)
        for method, expected in zip(fit.METHODS, [75, 6], strict=True):
            self.assertEqual(
                sum(
                    row["method"] == method and row["result"] == "exact" for row in rows
                ),
                expected,
            )

    def test_verifier_rejects_mismatch(self):
        self.assertEqual(fit.counterexample([0] * 8, 5, "penultimate"), "10")
        with (fit.REPORT / "frozen.csv").open() as f:
            row = next(csv.DictReader(f))
        row["model"] = "0 0 0 0 0 0 0 0 0 1 16"
        with self.assertRaises(ValueError):
            fit.audit(row)

    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_repeat_from_labels_alone(self):
        root = fit.REPORT.parents[1]
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fit"
            subprocess.run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    str(root / "tools" / "fit_examples.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            with (fit.REPORT / "frozen.csv").open() as f:
                rows = list(csv.DictReader(f))
            # Reproduce all 75 constraint runs plus a successful and capped
            # random control, from an empty working directory.
            for i, row in enumerate(rows):
                if row["method"] == "random" and i not in (1, 7):
                    continue
                out = (
                    subprocess.check_output(
                        [exe, row["method"], row["rng"]],
                        cwd=tmp,
                        input="\n".join(map(fit.labels, row["slots"].split())) + "\n",
                        text=True,
                    )
                    .strip()
                    .split(",")
                )
                self.assertEqual(
                    out[:4] + out[5:],
                    [
                        row[k]
                        for k in ("fit", "partial_rows", "trials", "updates", "model")
                    ],
                )
