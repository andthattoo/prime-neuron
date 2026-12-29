"""Trace a fixed integer classifier. The only per-task input is a modulus."""

import argparse
import json
from pathlib import Path

from .mod_tasks_direct import PRIMES, storage

DEFAULT = (
    Path(__file__).resolve().parents[1]
    / "results/modulus-tasks-v1/structured/models.json"
)


def step(model, state, bit, p):
    if p not in model["moduli"] or bit not in (0, 1):
        raise ValueError("Unknown modulus or nonbinary input")
    new = tuple(
        ((sum(a * h for a, h in zip(row, state, strict=True)) + e[bit]) % p) & 3
        for row, e in zip(model["W"], model["E"], strict=True)
    )
    score = model["bias"] + sum(v * h for v, h in zip(model["v"], new, strict=True))
    return new, score


def trace(model, word, p):
    storage(model)
    if not word or set(word) - set("01"):
        raise ValueError("Use a nonempty binary input")
    state = (0,) * 10
    for index, x in enumerate(word, 1):
        state, score = step(model, state, int(x), p)
        yield dict(
            modulus=p,
            index=index,
            bit=int(x),
            state="".join(map(str, state)),
            score=score,
            answer=int(score >= 0),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word", nargs="?", default="0110111")
    parser.add_argument("--models", type=Path, default=DEFAULT)
    parser.add_argument("--modulus", type=int, choices=PRIMES)
    parser.add_argument("--steps", action="store_true")
    args = parser.parse_args()
    model = json.loads(args.models.read_text())[0]
    print("mod  step bit  cells 0..9  score  answer")
    for p in [args.modulus] if args.modulus else PRIMES:
        for r in trace(model, args.word, p):
            if args.steps or r["index"] == len(args.word):
                print(
                    f"{p:3} {r['index']:5} {r['bit']:3}  {r['state']} {r['score']:+6} {r['answer']:7}"
                )
