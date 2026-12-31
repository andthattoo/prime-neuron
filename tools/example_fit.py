"""Experiment 3. Generate labels, freeze runs and audit them in separate steps."""

import argparse
from collections import deque
import csv
from pathlib import Path
import random
import subprocess

REPORT = Path(__file__).resolve().parents[1] / "results" / "03-example-fit"
WORDS = tuple(bin(i)[3:] for i in range(2, 256))
RULES = {
    "first": lambda w: w[0] == "1",
    "last": lambda w: w[-1] == "1",
    "parity": lambda w: w.count("1") % 2,
    "penultimate": lambda w: w[-2:-1] == "1",
    "divisible3": lambda w: int(w, 2) % 3 == 0,
    "ones_mod3": lambda w: w.count("1") % 3 == 0,
    "contains01": lambda w: "01" in w,
    "contains11": lambda w: "11" in w,
}
METHODS = ("constraint", "random")


def labels(name):
    return "".join(str(int(RULES[name](w))) for w in WORDS)


def panel():
    with (REPORT / "tasks.csv").open() as f:
        tasks = list(csv.reader(f))
    if len({frozenset(names) for names in tasks}) != 15:
        raise ValueError("Expected 15 distinct sets")
    for seed in range(5):
        rng = random.Random(seed)
        for index, names in enumerate(tasks, 1):
            slots = rng.sample(names, 3)
            key = rng.getrandbits(32)
            for method in METHODS:
                yield seed, index, " ".join(slots), key, method


def train(binary, frozen):
    columns = [
        "seed",
        "set",
        "slots",
        "rng",
        "method",
        "fit",
        "partial_rows",
        "trials",
        "updates",
        "ms",
        "model",
    ]
    with frozen.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(columns)
        for seed, index, slots, key, method in panel():
            data = "\n".join(map(labels, slots.split())) + "\n"
            line = subprocess.check_output(
                [binary.resolve(), method, str(key)], input=data, text=True
            )
            out.writerow([seed, index, slots, key, method, *line.strip().split(",")])


def transition(name, state, x):
    """Reference automata used only after fitting."""
    if name == "first":
        bit = x if state is None else state
        return bit, bit
    if name == "last":
        return x, x
    if name == "penultimate":
        return x, state or 0
    if name == "parity":
        bit = (state or 0) ^ x
        return bit, bit
    if name in {"divisible3", "ones_mod3"}:
        remainder = ((state or 0) * (2 if name == "divisible3" else 1) + x) % 3
        return remainder, int(remainder == 0)
    if name in {"contains01", "contains11"}:
        found = state == 2 or (state == int(name[-2]) and x)
        return (2 if found else x), int(found)
    raise ValueError(name)


def step(w, p, a, b, x):
    return (
        (w[0] * a + w[1] * b + w[2 + x]) % p % 4,
        (w[4] * a + w[5] * b + w[6 + x]) % p % 4,
    )


def counterexample(w, p, name):
    """Shortest disagreement, or the empty string for exact equivalence."""
    q = deque([((0, 0, None), "")])
    seen = {(0, 0, None)}
    while q:
        (a, b, s), word = q.popleft()
        for x in (0, 1):
            u, v = step(w, p, a, b, x)
            t, bit = transition(name, s, x)
            prefix = word + str(x)
            if (u >= 2) != bit:
                return prefix
            if (u, v, t) not in seen:
                seen.add((u, v, t))
                q.append(((u, v, t), prefix))
    return ""


def audit(row):
    if not 0 <= int(row["trials"]) <= 2**17 or not 0 <= int(row["updates"]) <= 2**24:
        raise ValueError("Work cap exceeded")
    if row["fit"] == "0" and row["model"] == "":
        return "unfitted", ""
    values = list(map(int, row["model"].split()))
    w, codes = values[:8], values[8:]
    if row["fit"] != "1" or len(values) != 11 or len(values) > 999999:
        raise ValueError("Invalid model")
    if any(v not in range(-4, 4) for v in w) or any(v not in range(16) for v in codes):
        raise ValueError("Model exceeds 36 bits")
    failures = []
    for name, code in zip(row["slots"].split(), codes, strict=True):
        p = 2 + code
        for word in WORDS:
            a = b = 0
            for x in word:
                a, b = step(w, p, a, b, int(x))
            if (a >= 2) != RULES[name](word):
                raise ValueError("Training fit does not replay")
        word = counterexample(w, p, name)
        if word:
            failures.append(f"{name}={word}")
    return ("inexact", " ".join(failures)) if failures else ("exact", "")


def verify(frozen, scores):
    with frozen.open() as f:
        runs = list(csv.DictReader(f))
    with scores.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["seed", "set", "method", "result", "counterexamples"])
        for row, expected in zip(runs, panel(), strict=True):
            key = tuple(row[k] for k in ("seed", "set", "slots", "rng", "method"))
            if tuple(map(str, expected)) != key:
                raise ValueError("Incomplete or unpaired panel")
            out.writerow([row["seed"], row["set"], row["method"], *audit(row)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "verify"])
    parser.add_argument("source", type=Path, help="Fitter executable or frozen CSV")
    parser.add_argument("out", type=Path, help="New output CSV")
    args = parser.parse_args()
    (train if args.mode == "train" else verify)(args.source, args.out)
