"""Check saved counters and the public state trace."""

import json
import unittest

from prime_neuron.__main__ import RESULTS, trace
from prime_neuron.four_count import Model, audit


class DemoTests(unittest.TestCase):
    def test_example(self):
        self.assertEqual(
            list(trace("abc7abcdefg")),
            [
                ("small", "31203120312", 3),
                ("large", "13201320132", 3),
                ("neural", "13201320132", 3),
            ],
        )

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            list(trace("abc!"))

    def test_saved_counters(self):
        saved = json.loads((RESULTS / "models.json").read_text())
        for row in saved["models"]:
            arm = row["arm"]
            with self.subTest(arm=arm, seed=row["seed"]):
                model = Model(
                    arm, row["index"], tuple(row["codes"]), tuple(saved["banks"][arm])
                )
                self.assertEqual(audit(model), (4, None))
