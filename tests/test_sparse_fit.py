"""Regression checks for masked training, exact recovery and panel scoring."""

from contextlib import redirect_stdout
import csv
import io
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools import sparse_fit as sparse


class SparseTests(unittest.TestCase):
    def test_nested_corpora_and_hidden_answers(self):
        seed = 10103
        for policy in ("uniform", "short", *sparse.CORES):
            order = sparse.ordering(policy, seed)
            self.assertEqual(sorted(order), list(range(254)))
            for n in (1, 30, 64, 253, 254):
                corpus = set(order[:n])
                for name, column in sparse.masked(policy, n, seed).items():
                    self.assertEqual(
                        {i for i, y in enumerate(column) if y != "?"}, corpus
                    )
                    expected = sparse.dense.labels(name)
                    self.assertTrue(all(column[i] == expected[i] for i in corpus))
            if policy in sparse.CORES:
                core = sparse.CORES[policy]
                self.assertEqual(set(order[:core]), set(range(core)))
        self.assertEqual(set(sparse.ordering("short", seed)[:62]), set(range(62)))
        self.assertNotEqual(
            sparse.ordering("short", seed), sparse.ordering("short", seed + 1)
        )

    def test_plans_and_false_qualification_bound(self):
        phases = [
            {seed for _, _, seed in sparse.plans(sparse.REPORT / f"{phase}.csv")}
            for phase in sparse.STAGES
        ]
        self.assertEqual(sum(map(len, phases)), len(set.union(*phases)))
        self.assertEqual(list(map(len, phases)), [20, 30, 160, 500])
        with (sparse.REPORT / "confirm.csv").open() as f:
            grids = {}
            for row in csv.DictReader(f):
                grids.setdefault(row["policy"], []).append(int(row["n"]))
        self.assertEqual(set(grids), {"uniform", "short", "core30"})
        for sizes in grids.values():
            self.assertEqual(sizes, sorted(set(sizes), reverse=True))

        def tail(n, missed=2):
            return sum(
                math.comb(n, i) * 0.05**i * 0.95 ** (n - i) for i in range(missed + 1)
            )

        self.assertLess(2 * tail(150) + tail(160) + tail(500, 11), 0.05)

    @unittest.skipUnless(shutil.which("clang++"), "C++17 required")
    def test_sparse_batch_and_independent_fits(self):
        root = sparse.REPORT.parents[1]
        with TemporaryDirectory() as temp:
            exe = Path(temp) / "fit"
            subprocess.run(
                [
                    "clang++",
                    "-O3",
                    "-std=c++17",
                    str(root / "tools" / "fit_examples.cpp"),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            # A right-only branch with no observed ancestors requires working
            # through the unknown labels on the path to '111'.
            index = sparse.dense.WORDS.index("111")
            slots = ["last", "ones_mod3", "contains01"]
            cols = [
                "?" * index + sparse.dense.labels(name)[index] + "?" * (253 - index)
                for name in slots
            ]
            payload = " ".join(cols) + "\n"
            one = subprocess.check_output(
                [exe, "constraint", "71"], input=payload, text=True
            ).strip()
            batch = subprocess.check_output(
                [exe, "batch"], input=("71 " + payload) * 2, text=True
            ).splitlines()

            def stable(line):
                fields = line.split(",")
                return fields[:4] + fields[5:]

            self.assertEqual([stable(s) for s in batch], [stable(one)] * 2)
            values = list(map(int, one.split(",")[-1].split()))
            self.assertEqual(len(values), 11)
            for name, c in zip(slots, values[8:], strict=True):
                a = b = 0
                for _ in range(3):
                    a, b = sparse.dense.step(values[:8], 2 + c, a, b, 1)
                self.assertEqual(a >= 2, sparse.dense.RULES[name]("111"))

    def test_replay_saved_confirmations(self):
        # Score the saved parameters again without running the optimizer.
        report = sparse.REPORT
        with TemporaryDirectory() as temp:
            for phase in ("confirm", "replicate"):
                scores = Path(temp) / f"{phase}.csv"
                sparse.verify(
                    report / f"{phase}.csv", report / f"{phase}-frozen.csv.gz", scores
                )
                stream = io.StringIO()
                with redirect_stdout(stream):
                    sparse.summarize(scores)
                self.assertEqual(
                    stream.getvalue(), (report / f"{phase}-summary.csv").read_text()
                )

    def test_budget_is_distinct_from_wrong_rule(self):
        row = {"fit": "0", "trials": "131072", "updates": "1000", "model": ""}
        self.assertEqual(sparse.score(row, [], []), "budget")
        row.update(fit="1", model="0 0 0 0 0 0 0 0 0 1 2")
        slots = ["first", "last", "parity"]
        self.assertEqual(sparse.score(row, slots, [0]), "first=1 last=1 parity=1")
        with self.assertRaises(ValueError):
            sparse.score(row, slots, [1])
