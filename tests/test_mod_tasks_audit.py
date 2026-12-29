"""Independent checks for the five final-bit classification audits."""

import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prime_neuron import mod_tasks_audit as audit


def blank(p):
    return dict(
        arm="test",
        seed=42,
        moduli=[p],
        W=np.zeros((10, 10), dtype=int),
        E=np.zeros((10, 2), dtype=int),
        v=np.zeros(10, dtype=int),
        bias=-1,
    )


def exact(p):
    # Manually chosen diagnostic weights, unrelated to learned checkpoints.
    r = blank(p)
    w, e0, e1, v, bias = {
        5: (1, 0, 2, 1, -1),
        7: (3, 0, 3, 1, -1),
        11: (2, 0, 1, 1, -2),
        13: (11, 4, 9, 1, -3),
        17: (3, 16, 2, -1, 0),
    }[p]
    r["W"][0, 0] = w
    r["E"][0] = (e0, e1)
    r["v"][0] = v
    r["bias"] = bias
    if p == 7:
        # A constant hidden neuron signals that a first symbol was seen.
        r["W"][0, 1] = 4
        r["E"][1] = (1, 1)
    return r


class BinaryTaskTests(unittest.TestCase):
    def test_whole_string_matches_all_transition_oracles(self):
        for p in audit.TASKS:
            for n in range(1, 10):
                for bits in product((0, 1), repeat=n):
                    state = 0
                    for x in bits:
                        state, value = audit.transition(p, state, x)
                    self.assertEqual(value, audit.target(p, "".join(map(str, bits))))
        self.assertEqual(
            [int(audit.labels(p, 12).sum()) for p in audit.TASKS],
            [2048, 2048, 2048, 3719, 1366],
        )

    def test_five_proofs_include_each_clamp(self):
        for p in audit.TASKS:
            r = exact(p)
            # Residue-zero connection into the output never requires cell 9.
            r["W"][0, 9] = -p
            r["E"][9] = (-128, 127)
            row, clamps = audit.audit(r, p)
            self.assertEqual(row["status"], "exact")
            self.assertEqual(row["correct"], 4096)
            self.assertEqual(row["train_correct"], 126)
            self.assertEqual(row["balanced_accuracy"], 1)
            self.assertEqual(row["essential_cells"], "0 1" if p == 7 else "0")
            self.assertEqual(len(clamps), 10)
            self.assertEqual(clamps[-1]["status"], "exact")
            self.assertEqual(clamps[-1]["states"], row["states"])
            self.assertEqual(row["unknown_clamps"], 0)

    def test_late_failure_and_capped_search(self):
        r = exact(5)
        # The pulse on cell 7 forces output one from step seven onward.
        r["E"][1] = (1, 1)
        for i in range(2, 8):
            r["W"][i, i - 1] = 1
        r["v"][7] = 2
        row, clamps = audit.audit(r, 5)
        self.assertEqual(row["train_correct"], 126)
        self.assertEqual(row["witness"], "0000000")
        self.assertEqual(row["expected"], 0)
        self.assertEqual(row["actual"], 1)
        self.assertFalse(clamps)
        limited = audit.Audit(r, 5, limit=1).check()
        self.assertEqual(limited.status, "unknown")
        self.assertEqual(limited.witness, "")
        self.assertEqual(audit.Audit(r, 5).check(3).status, "exact")

    def test_imbalanced_baseline_and_shortest_witness(self):
        r = blank(13)
        r["bias"] = 0
        row, _ = audit.audit(r, 13)
        self.assertEqual(row["witness"], "0")
        self.assertEqual(row["balanced_accuracy"], 0.5)
        self.assertEqual(row["correct"], 3719)
        r["bias"] = -1
        self.assertEqual(audit.Audit(r, 13).check().witness, "11")

    def test_dense_randomized_cross_check(self):
        rng = np.random.default_rng(881)
        bits = np.array(list(product((0, 1), repeat=12)))
        for p in audit.TASKS:
            r = blank(p)
            for key in ("W", "E", "v"):
                r[key] = rng.integers(-128, 128, size=r[key].shape)
            h = np.zeros((10, len(bits)), dtype=int)
            for x in bits.T:
                h = ((r["W"] @ h + r["E"][:, x]) % p) % 4
            pred = r["v"] @ h + r["bias"] >= 0
            val = audit.validation(r, p)
            self.assertEqual(val["correct"], int((pred == audit.labels(p, 12)).sum()))

    def test_saved_audit_and_no_overwrite(self):
        with TemporaryDirectory() as td:
            rows = audit.run([blank(13), exact(7)], td)
            self.assertEqual([r["status"] for r in rows], ["failed", "exact"])
            with (Path(td) / "clamps.csv").open() as f:
                tests = list(csv.DictReader(f))
            self.assertEqual(len(tests), 10)
            self.assertEqual(tests[0]["modulus"], "7")
            with self.assertRaises(FileExistsError):
                audit.run([exact(7)], td)
