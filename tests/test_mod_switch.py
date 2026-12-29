"""Exact verification of string-wise and token-wise modulus changes."""

import csv
from itertools import product
from pathlib import Path
import tempfile
import unittest

from prime_neuron import mod_audit, mod_switch


def model():
    # Two cells implementing a field-invariant digit delay and readout.
    w = [[0] * 10 for _ in range(10)]
    w[1][0] = 1
    return dict(
        seed=42,
        arm="shared",
        moduli=[5, 7],
        codes=[1] * 26 + [0] * 10,
        W=w,
        E=[[1, 0]] + [[0, 0] for _ in range(9)],
        v=[-1, 1] + [0] * 8,
        bias=-1,
    )


class ModSwitchTests(unittest.TestCase):
    def test_exact_across_all_schedules(self):
        r = model()
        result = mod_switch.audit(r)
        self.assertEqual(result["status"], "exact")
        self.assertEqual(result["states"], 4)
        self.assertEqual(result["moduli"], "")
        self.assertEqual(mod_switch.audit(r, limit=2)["status"], "unknown")

    def test_path_only_available_across_multiple_moduli(self):
        r = model()
        # Cell 2 stores a constant. Its signal can reach cell 4 only by
        # a mod-5 transmission, then a mod-7 transmission. Pruning using
        # fixed-modulus output ancestors would discard cell 2 incorrectly.
        r["E"][2] = [1, 1]
        r["W"][3][2] = 21
        r["W"][4][3] = -20
        r["v"][4] = 1
        for p in r["moduli"]:
            field = mod_audit.Field(r, p)
            self.assertEqual(field.check().status, "exact")
            self.assertNotIn(2, field.ancestors())
        result = mod_switch.audit(r)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["moduli"].split()[1:], ["5", "7"])
        self.assertEqual(result["witness"], "aaa")
        self.assertEqual((result["expected"], result["actual"]), (0, 1))
        for n in (1, 2):
            for text in product("0a", repeat=n):
                for schedule in product(r["moduli"], repeat=n):
                    expected, actual = mod_switch.replay(r, text, schedule)
                    self.assertEqual(expected, actual)

    def test_fixed_fit_filter_and_witness(self):
        # A digit activates cell 0 in mod 5 and cell 2 in mod 7. The next
        # modulus must match in order to select the right cell.
        r = model()
        r["E"][0] = [21, 0]
        r["E"][2] = [-20, 0]
        r["v"][2] = -1
        r["W"][1][0] = 21
        r["W"][1][2] = -20
        broken = model()
        broken["seed"] = 43
        broken["W"][1][0] = 21
        records = [
            r,
            broken,
            dict(model(), arm="composite", moduli=[6, 9]),
            dict(model(), arm="single", moduli=[5]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mod_audit.run(records, tmp)
            rows = mod_switch.run(records, tmp)
            with (Path(tmp) / "switching.csv").open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            self.assertEqual([r["status"] for r in rows], ["failed", "exact"])
            self.assertEqual(rows[0]["witness"], "0a")
            self.assertEqual(rows[0]["moduli"], "5 7")
            self.assertEqual((rows[0]["expected"], rows[0]["actual"]), (1, 0))
