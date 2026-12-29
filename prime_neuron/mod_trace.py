"""Replay one trained counter, optionally deleting a recurrent connection."""

import argparse
import json
from pathlib import Path

from .common import ALPHABET
from .mod_fit import target, validate

SAVED = (
    Path(__file__).resolve().parents[1] / "results/modulus-sharing-v1/full/models.json"
)


def trace(record, text, moduli, cut=None):
    validate(record)
    if not moduli or any(p not in record["moduli"] for p in moduli):
        raise ValueError("Select one or more trained fields")
    if cut is not None and (len(cut) != 2 or any(i not in range(10) for i in cut)):
        raise ValueError("Expected zero-based source and destination")
    h = [0] * 10
    total = 0
    for t, c in enumerate(text):
        x = record["codes"][ALPHABET.index(c)]
        p = moduli[t % len(moduli)]
        z = [
            e[x] + sum(w * h[j] for j, w in enumerate(row) if (j, i) != cut)
            for i, (e, row) in enumerate(zip(record["E"], record["W"], strict=True))
        ]
        h = [(s % p) & 3 if p else min(3, max(0, s)) for s in z]
        score = record["bias"] + sum(a * b for a, b in zip(h, record["v"], strict=True))
        total += int(score >= 0)
        yield dict(t=t, token=c, modulus=p, state=h, score=score, count=total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="0a")
    parser.add_argument("--seed", type=int, default=59)
    parser.add_argument("--models", type=Path, default=SAVED)
    parser.add_argument("--cut", type=int, nargs=2, metavar=("SOURCE", "DEST"))
    parser.add_argument(
        "--schedule", type=int, nargs="+", help="Cyclic sequence of prime moduli"
    )
    args = parser.parse_args()
    if any(c not in ALPHABET for c in args.text):
        parser.error("Use lowercase ASCII letters and digits")
    models = json.loads(args.models.read_text())
    model = next(
        (r for r in models if r["arm"] == "shared" and r["seed"] == args.seed), None
    )
    if model is None:
        parser.error("No shared prime checkpoint for this seed")
    print("Seed", args.seed, "expected", target(args.text), "cut", args.cut)
    print("step char modulus cells 0..9  score count")
    schedules = [args.schedule] if args.schedule else [[p] for p in model["moduli"]]
    for schedule in schedules:
        for item in trace(
            model, args.text, schedule, tuple(args.cut) if args.cut else None
        ):
            h = "".join(map(str, item["state"]))
            print(
                f"{item['t']:4} {item['token']:>4} {item['modulus']:7} {h} {item['score']:+5} {item['count']:5}"
            )
