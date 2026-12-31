"""Sample a common corpus per panel, fit from masked labels, then verify separately."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import gzip
from itertools import groupby
from pathlib import Path
import random
import subprocess

from tools import example_fit as dense

REPORT = dense.REPORT.parent / "04-sparse"
STAGES = {
    "screen": (1000, 20),
    "refine": (2000, 30),
    "confirm": (10000, 150),
    "replicate": (20000, 500),
}
CORES = {"core6": 6, "core14": 14, "core30": 30}
COLUMNS = (
    "policy",
    "n",
    "seed",
    "set",
    "fit",
    "partial_rows",
    "trials",
    "updates",
    "model",
)


@lru_cache
def task_sets():
    with (dense.REPORT / "tasks.csv").open() as f:
        return list(csv.reader(f))


@lru_cache(maxsize=512)
def assignments(seed):
    rng = random.Random(f"slots-{seed}")
    return [(rng.sample(row, 3), rng.getrandbits(32)) for row in task_sets()]


@lru_cache(maxsize=1024)
def ordering(policy, seed):
    rng = random.Random(f"words-{seed}")
    order = list(range(254))
    rng.shuffle(order)
    if policy == "short":
        order.sort(key=lambda i: len(dense.WORDS[i]))
    elif policy in CORES:
        order.sort(key=lambda i: i >= CORES[policy])
    elif policy != "uniform":
        raise ValueError(policy)
    return order


def masked(policy, n, seed):
    selected = ordering(policy, seed)[:n]
    result = {}
    for name, rule in dense.RULES.items():
        column = ["?"] * 254
        for i in selected:
            column[i] = str(int(rule(dense.WORDS[i])))
        result[name] = "".join(column)
    return result


def plans(path):
    with path.open() as f:
        configs = list(csv.DictReader(f))
    for config in configs:
        policy, n, stage = config["policy"], int(config["n"]), config["stage"]
        if policy not in ("uniform", "short", *CORES) or not 1 <= n <= 254:
            raise ValueError(config)
        first, count = STAGES[stage]
        if stage == "confirm" and policy in CORES:
            count = 160
        for seed in range(first, first + count):
            yield policy, n, seed


def open_records(path, mode):
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", newline="")
    return path.open(mode, newline="")


def train(binary, plan, frozen, workers):
    def panel(key):
        policy, n, seed = key
        labels = masked(policy, n, seed)
        stdin = "".join(
            f"{k} " + " ".join(labels[name] for name in slots) + "\n"
            for slots, k in assignments(seed)
        )
        lines = subprocess.check_output(
            [binary.resolve(), "batch"], input=stdin, text=True
        ).splitlines()
        if len(lines) != 15:
            raise ValueError("Incomplete panel")
        runs = []
        for i, line in enumerate(lines, 1):
            ok, partial, trials, updates, _, model = line.split(",")
            runs.append([policy, n, seed, i, ok, partial, trials, updates, model])
        return runs

    with open_records(frozen, "x") as f, ThreadPoolExecutor(workers) as pool:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(COLUMNS)
        for panel_rows in pool.map(panel, plans(plan)):
            out.writerows(panel_rows)
            f.flush()


def score(row, slots, selected):
    if not 0 <= int(row["trials"]) <= 2**17 or not 0 <= int(row["updates"]) <= 2**24:
        raise ValueError("Fit over budget")
    if row["fit"] == "0" and not row["model"]:
        if int(row["trials"]) < 2**17 and int(row["updates"]) < 2**24:
            raise ValueError("Unexpected exhaustion")
        return "budget"
    values = list(map(int, row["model"].split()))
    w, codes = values[:8], values[8:]
    if (
        len(values) != 11
        or row["fit"] != "1"
        or any(v not in range(-4, 4) for v in w)
        or any(c not in range(16) for c in codes)
    ):
        raise ValueError("Invalid 36-bit model")
    failures = []
    for name, code in zip(slots, codes, strict=True):
        p = 2 + code
        word = dense.counterexample(w, p, name)
        if word:
            # A wrong function must still agree on every observed word.
            for i in selected:
                a = b = 0
                for x in dense.WORDS[i]:
                    a, b = dense.step(w, p, a, b, int(x))
                if (a >= 2) != dense.RULES[name](dense.WORDS[i]):
                    raise ValueError("Wrong on training labels")
            failures.append(f"{name}={word}")
    return " ".join(failures) or "exact"


def verify(plan, frozen, scores):
    with open_records(frozen, "r") as f, scores.open("x", newline="") as g:
        data = csv.DictReader(f)
        out = csv.writer(g, lineterminator="\n")
        out.writerow(["policy", "n", "seed", "set", "result"])
        for policy, n, seed in plans(plan):
            selected = ordering(policy, seed)[:n]
            for i, (slots, _) in enumerate(assignments(seed), 1):
                row = next(data)
                if (
                    row["policy"],
                    int(row["n"]),
                    int(row["seed"]),
                    int(row["set"]),
                ) != (policy, n, seed, i):
                    raise ValueError("Incomplete or reordered run")
                out.writerow([policy, n, seed, i, score(row, slots, selected)])
        if next(data, None) is not None:
            raise ValueError("Trailing rows")


def summarize(scores):
    with scores.open() as f:
        print("policy,n,panels,all15,exact,budget,wrong")
        for (policy, n), rows in groupby(
            csv.DictReader(f), key=lambda r: (r["policy"], r["n"])
        ):
            outcomes = [r["result"] for r in rows]
            exact = outcomes.count("exact")
            misses = outcomes.count("budget")
            passed = sum(
                outcomes[i : i + 15] == ["exact"] * 15
                for i in range(0, len(outcomes), 15)
            )
            print(
                policy,
                n,
                len(outcomes) // 15,
                passed,
                exact,
                misses,
                len(outcomes) - exact - misses,
                sep=",",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "verify"])
    parser.add_argument("plan", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.mode == "train":
        train(args.source, args.plan, args.out, args.workers)
    else:
        verify(args.plan, args.source, args.out)
        summarize(args.out)
