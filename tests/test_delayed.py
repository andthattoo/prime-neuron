"""Check the delayed task independently of the search and replay both archives."""

from dataclasses import replace
from itertools import product
import csv
import json
from pathlib import Path
import unittest

from prime_neuron.common import ALPHABET
from prime_neuron import delayed as d
from prime_neuron.delay_fit import model_from
from prime_neuron.delay_trace import trace

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_models(study="delayed-v1"):
    rows = json.loads((RESULTS / study / "models.json").read_text())["models"]
    return {(r["seed"], r["arm"]): model_from(r) for r in rows}


def simulate(m, text, **operation):
    h = (0, 0, 0)
    total = 0
    for c in text:
        h, y = m.step(h, m.codes[ALPHABET.index(c)], **operation)
        total += y
    return h, total


class DelayedTests(unittest.TestCase):
    def test_target_and_necessity(self):
        self.assertEqual(d.target("1abc"), 1)
        self.assertEqual(d.target("123abc"), 3)
        self.assertEqual(d.target("a1bc"), 0)
        futures = set()
        for w in product("a0", repeat=3):
            prefix = "".join(w)
            futures.add(tuple(d.target(prefix + "a" * n) for n in [1, 2, 3]))
        self.assertEqual(len(futures), 8)

    def test_training_totals_and_paired_replay(self):
        for study in ("delayed-v1", "delayed-compact-v1"):
            archive = json.loads((RESULTS / study / "models.json").read_text())
            self.assertEqual(archive["bank"], list(d.BANK))
            self.assertEqual(archive["alphabet"], ALPHABET)
            with (RESULTS / study / "training.csv").open() as f:
                stats = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
            datasets = {seed: d.training(seed) for seed in d.SEEDS}
            self.assertEqual(set(stats), set(product(d.SEEDS, d.ARMS)))
            for row in archive["models"]:
                m = model_from(row)
                data, codes, n, t = datasets[row["seed"]]
                self.assertEqual(codes, m.codes)
                stats_row = stats.pop((row["seed"], m.arm))
                self.assertEqual(n, int(stats_row["raw_strings"]))
                self.assertEqual(t, int(stats_row["raw_tokens"]))
                self.assertLess(m.stored, 1_000_000)
                self.assertEqual(m.stored, int(stats_row["stored"]))
                self.assertEqual(
                    sum(abs(m.predict(w) - y) for w, y in data), row["error"]
                )
                seen, failure = d.audit(m)
                self.assertEqual(str(failure is None), stats_row["certified"])
                if failure is None:
                    self.assertEqual(d.decodes(seen, [0, 1, 2]), ["1", "2", "3"])
                else:
                    self.assertNotEqual(simulate(m, failure)[1], d.target(failure))
            self.assertFalse(stats)

    def test_spike_parity(self):
        hits = []
        for (seed, arm), model in load_models().items():
            if arm != "firing":
                continue
            seen, fail = d.audit(model)
            if fail is None and all(
                (sum(v == 2 for v in h) % 2) == (mask >> 1 & 1) for h, mask in seen
            ):
                hits.append(seed)
                self.assertEqual(d.inspect(model)[0]["parity_lags"], "2")
        self.assertEqual(hits, [43, 44, 47, 48, 49, 50, 53])

    def test_trace(self):
        m = load_models()[45, "weighted"]
        word = "7abz3c8def"
        for i, c, h, msg, nxt, fire, total, reference in trace(m, word):
            self.assertEqual(total, d.target(word[:i]))
            self.assertEqual(total, reference)
        self.assertEqual(list(trace(m, "7abz", mute=2))[-1][-2:], (0, 1))

    def test_firing_xor_and_causality(self):
        m = load_models()[48, "firing"]
        seen, witness = d.audit(m)
        self.assertIsNone(witness)
        self.assertEqual(len(seen), 8)
        for (a, b, c), history in seen:
            newest, middle, oldest = [(history >> i) & 1 for i in range(3)]
            self.assertEqual((a, b, c), (2 * (newest ^ middle), 2 * newest, 3 * oldest))
        self.assertEqual(d.decodes(seen, [0]), [])
        self.assertEqual(d.decodes(seen, [0], (3, 5, 6, 7)), ["12"])
        self.assertIsNone(d.change(m, mute=2))
        for op in [dict(mute=0), dict(mute=1), dict(clamp=2)]:
            word = d.change(m, **op)
            self.assertNotEqual(simulate(m, word, **op)[1], d.target(word))

    def test_weighted_specialization(self):
        m = load_models()[45, "weighted"]
        self.assertEqual([w[5] for w in m.cells], [2, 0, 2])
        self.assertIsNone(d.change(m, mute=1))
        self.assertTrue(d.inspect(m)[0]["distinct_lags"])
        for (a, b, c), mask in d.audit(m)[0]:
            self.assertEqual(a, 3 * (mask & 1))
            self.assertEqual(c, mask & 2)
            self.assertEqual(b, (3 - (mask >> 1 & 1)) * (mask >> 2))
        self.assertEqual(simulate(m, "7abz")[1], 1)

    def test_distributed_and_independent(self):
        models = load_models()
        stats, cells = d.inspect(models[46, "state"])
        self.assertTrue(stats["certified"])
        self.assertTrue(all(not row["lags"] for row in cells))
        self.assertEqual(stats["joint_lags"], "123")
        m = models[50, "independent"]
        self.assertEqual(simulate(m, "0aa")[0], simulate(m, "0a0a")[0])
        self.assertIsNone(d.change(m, mute=0))
        with self.assertRaises(ValueError):
            replace(m, head=(9, 0, 0, 1, 0))


if __name__ == "__main__":
    unittest.main()
