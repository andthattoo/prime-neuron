"""Check the learned coefficients, fixed readout and reassignment evidence."""

import csv
import json
from itertools import product
import unittest

import numpy as np

from prime_neuron import mod_tasks_audit as audit
from prime_neuron import mod_tasks_direct as direct
from prime_neuron import mod_tasks_report as report
from prime_neuron import mod_tasks_solve as solve
from prime_neuron import mod_tasks_trace as trace


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(trace.DEFAULT.read_text())[0]

    def test_primary_recoverable_from_labels(self):
        model, counts = solve.solve(tuple(direct.LABELS[p] for p in direct.PRIMES))
        self.assertEqual(model, self.model)
        self.assertEqual(direct.storage(model), 136)
        self.assertEqual(counts["roles"], "1 2 3 2 3")
        for p in direct.PRIMES:
            self.assertEqual(direct.errors(model, p), 0)
            self.assertEqual(audit.Audit(model, p).check().status, "exact")
            for n in (1, 6, 12):
                results = audit.validation(model, p)
                self.assertEqual(results["correct"], results["n"])
                for text in ("0" * n, "1" * n, "10" * (n // 2) + "0" * (n % 2)):
                    final = list(trace.trace(model, text, p))[-1]
                    self.assertEqual(final["answer"], audit.target(p, text))

    def test_filter_conventional_signed_remainder(self):
        # Exhaust the full residue space for prime 5 using a separate scalar update.
        expected = solve.residues(5, direct.LABELS[5])
        for a, b, w, d in product(range(5), repeat=4):
            sets = [set(), set()]
            h = [0, 0]
            for k, answer in enumerate(direct.LABELS[5], 2):
                v = (
                    (w * h[k // 2] + (d if k >= 4 else 0) + (b if k % 2 else a)) % 5
                ) % 4
                sets[answer].add(v)
                h.append(v)
            lo, hi = sets
            label = (
                2
                if len(lo | hi) == 1
                else 1
                if max(lo) < min(hi)
                else -1
                if max(hi) < min(lo)
                else 0
            )
            self.assertEqual(expected[a, b, w, d], label)
        with self.assertRaises(ValueError):
            solve.residues(5, (0,) * 126)

    def test_variable_states_and_single_shared_head(self):
        for p, expected in zip(direct.PRIMES, [1, 2, 3, 2, 3], strict=True):
            rows, variable = report.reachable(self.model, p)
            self.assertEqual(variable, [expected])
            for row in rows:
                state = list(map(int, row["state"]))
                self.assertEqual(state[0], 1)
                self.assertEqual(state[4:], [0] * 6)
                score = np.dot(state, self.model["v"]) + self.model["bias"]
                self.assertEqual(row["answer"], int(score >= 0))
                self.assertEqual(row["answer"], audit.target(p, row["example"]))
        for word in ("", "xyz"):
            with self.assertRaises(ValueError):
                list(trace.trace(self.model, word, 5))
        with self.assertRaises(ValueError):
            list(trace.trace(self.model, "1", 19))

    def test_original_weights_fail_a_different_assignment(self):
        wrong = audit.Audit(self.model, 5, reference=7).check()
        self.assertEqual(wrong.status, "failed")
        self.assertEqual(len(wrong.witness), 2)
        self.assertNotEqual(wrong.actual, wrong.expected)

    def test_reassigned_checkpoints_are_separately_verified(self):
        path = trace.DEFAULT.parent
        fits = json.loads((path / "assignments.json").read_text())
        with (path / "permutations.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 120)
        self.assertEqual(
            [int(r["id"]) for r in rows if r["result"] == "exact"],
            [x["id"] for x in fits],
        )
        for result in fits:
            for p, reference in zip(direct.PRIMES, result["assignment"], strict=True):
                self.assertEqual(
                    audit.Audit(result["network"], p, reference=reference)
                    .check()
                    .status,
                    "exact",
                )
