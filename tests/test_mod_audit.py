"""Reference calculations for exact mixed-modulus subnetwork identification."""

import csv
from itertools import combinations, product
from pathlib import Path
import tempfile
import unittest

from prime_neuron.mod_audit import ALPHABET, CELLS, Field, audit, run


def switched():
    # Cell 0 stores a digit. Cells 1 and 2 relay it under mod 5 and mod 7
    # respectively. Cell 9's unrelated recurrence cannot affect the head.
    w = [[0] * 10 for _ in CELLS]
    w[1][0] = 21
    w[2][0] = -20
    w[9][9] = 3
    return dict(
        seed=42,
        arm="shared",
        moduli=[5, 7],
        W=w,
        E=[[0, 1]] + [[0, 0]] * 8 + [[2, 1]],
        v=[-1, 1, 1] + [0] * 7,
        bias=-1,
        codes=[0] * 26 + [1] * 10,
    )


def wrong(row, p, text, keep=CELLS, cut=None):
    # Independent dense replay with no state pruning or transition sharing.
    old = [0] * 10
    count = 0
    for char in text:
        x = row["codes"][ALPHABET.index(char)]
        current = [0] * 10
        for i in keep:
            z = row["E"][i][x] + sum(
                row["W"][i][j] * old[j] for j in CELLS if (j, i) != cut
            )
            current[i] = (z % p) & 3 if p else min(3, max(0, z))
        count += sum(row["v"][i] * current[i] for i in CELLS) + row["bias"] >= 0
        old = current
    return count != sum(x.isdigit() and y.isalpha() for x, y in zip(text, text[1:]))


class ModAuditTests(unittest.TestCase):
    def test_same_weights_shift_the_necessary_relay(self):
        row = switched()
        for p, relay in ((5, 1), (7, 2)):
            summary, lesions, subsets = audit(row, p)
            self.assertEqual(summary["status"], "exact")
            self.assertEqual(summary["states"], 4)
            self.assertEqual(summary["ancestors"], "0 1 2")
            self.assertEqual(summary["effective_edges"], 2)
            self.assertEqual(summary["essential_cells"], f"0 {relay}")
            self.assertEqual(summary["essential_edges"], f"0>{relay}")
            self.assertEqual([m["cells"] for m in subsets], [f"0 {relay}"])
            self.assertEqual(len(lesions), 13)
            self.assertEqual(summary["unknown_lesions"], 0)
            for lesion in lesions:
                if lesion["kind"] == "edge":
                    kwargs = {"cut": tuple(map(int, lesion["id"].split(">")))}
                else:
                    kwargs = {"keep": set(CELLS) - {int(lesion["id"])}}
                if lesion["status"] == "failed":
                    self.assertTrue(wrong(row, p, lesion["witness"], **kwargs))
                else:
                    self.assertEqual(lesion["status"], "exact")
                    for text in product("a0", repeat=4):
                        self.assertFalse(wrong(row, p, text, **kwargs))

    def test_redundancy_and_multiple_minima(self):
        row = switched()
        row["W"][2][0] = row["W"][1][0] = 1
        row["v"][0] = -2
        for p in (0, 5, 7):
            info, _, subsets = audit(row, p)
            self.assertEqual(info["essential_cells"], "0")
            self.assertEqual(info["essential_edges"], "")
            self.assertEqual(info["min_size"], 2)
            self.assertEqual(info["min_sets"], 2)
            self.assertEqual([r["cells"] for r in subsets], ["0 1", "0 2"])

    def test_opaque_codes_and_shortest_failure(self):
        row = switched()
        row["codes"] = [1 - x for x in row["codes"]]
        row["E"] = [e[::-1] for e in row["E"]]
        self.assertEqual(Field(row, 5).check().status, "exact")
        row["codes"][-1] = row["codes"][0]  # one mislabeled digit
        result = Field(row, 5).check()
        self.assertEqual(result.status, "failed")
        self.assertEqual(len(result.witness), 2)
        self.assertIn("9", result.witness)
        self.assertTrue(wrong(row, 5, result.witness))
        for c in ALPHABET:
            self.assertFalse(wrong(row, 5, c))

    def test_state_limit_does_not_certify_a_partial_search(self):
        summary, lesions, subsets = audit(switched(), 7, limit=2)
        self.assertEqual(summary["status"], "unknown")
        self.assertEqual(summary["states"], 2)
        self.assertEqual((lesions, subsets), ([], []))

    def test_comparison_to_direct_enumeration_with_clipping(self):
        row = switched()
        for p in (0, 5, 6, 7):
            field = Field(row, p)
            for size in range(4):
                for keep in combinations([0, 1, 2], size):
                    result = field.check(keep)
                    failures = [
                        text
                        for n in range(1, 5)
                        for text in product("a0", repeat=n)
                        if wrong(row, p, text, keep)
                    ]
                    if failures:
                        self.assertEqual(result.status, "failed")
                        self.assertEqual(len(result.witness), len(failures[0]))
                        self.assertTrue(wrong(row, p, result.witness, keep))
                    else:
                        self.assertEqual(result.status, "exact")

    def test_records_outputs_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as out:
            summaries = run([switched()], out)
            for filename, n in (("audit", 2), ("lesions", 26), ("subsets", 2)):
                with (Path(out) / f"{filename}.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)
            self.assertEqual([r["modulus"] for r in summaries], [5, 7])
            with self.assertRaises(FileExistsError):
                run([switched()], out)
