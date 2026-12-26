"""Trace the saved four-state counters on an input string without training."""

import argparse
import json
from pathlib import Path

import numpy as np

from .four_count import Model, step

RESULTS = Path(__file__).resolve().parents[1] / "results" / "four-count-v1"


def trace(text):
    saved = json.loads((RESULTS / "models.json").read_text())
    alphabet = saved["alphabet"]
    if any(c not in alphabet for c in text):
        raise ValueError("Use only lowercase ASCII letters and digits.")
    ids = [alphabet.index(c) for c in text]
    for row in saved["models"]:
        if row["seed"] != 42:
            continue
        arm = row["arm"]
        model = Model(
            arm, row["index"], tuple(row["codes"]), tuple(saved["banks"][arm])
        )
        bank = np.asarray(model.bank) if model.bank else None
        h = 0
        states = []
        for idx in ids:
            h = int(step(h, model.codes[idx], model.params, bank))
            states.append(str(h))
        yield arm, "".join(states), states.count("2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="abc7abcdefg")
    args = parser.parse_args()
    try:
        rows = list(trace(args.text))
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{'input':8}  {args.text}  count")
    for name, states, total in rows:
        print(f"{name:8}  {states}  {total}")


if __name__ == "__main__":
    main()
