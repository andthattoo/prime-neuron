"""Compare five counting approaches with a shared model and mean per-modulus loss."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from .common import ALPHABET, write_csv

SOURCE = Path(__file__).resolve().parents[1] / "tools/mod_search.cpp"
PRIMES = (5, 7, 11, 13, 17)
COMPOSITES = (6, 9, 10, 14, 15)
SEEDS = tuple(range(42, 72))
ARMS = ("single", "independent", "shared", "composite", "rnn")
JOBS = (
    ("shared", PRIMES),
    ("composite", COMPOSITES),
    ("rnn", (0,)),
    ("single", (11,)),
    *(("independent", (p,)) for p in PRIMES),
)
CAP = 300_000
RESTART = 1200


def target(text):
    return sum(a.isdigit() and b.isalpha() for a, b in zip(text, text[1:]))


def training(seed):
    """Infer two interchangeable groups of opaque IDs using final counts only."""
    rng = np.random.default_rng([seed, 817])
    symbols = rng.permutation(list(ALPHABET))
    raw = []

    def add(ids):
        label = target("".join(symbols[list(ids)]))
        raw.append((ids, label))
        return label

    for _ in range(64):
        n = int(rng.integers(4, 9))
        w = tuple(rng.integers(36, size=n))
        t = int(rng.integers(n))
        labels = [add(w[:t] + (i,) + w[t + 1 :]) for i in range(36)]
        if len(set(labels)) == 2:
            break
    else:
        raise RuntimeError("No distinguishing substitution found")
    code = np.array([int(y != labels[0]) for y in labels])
    pools = [np.flatnonzero(code == i) for i in (0, 1)]
    # Query new opaque strings sampled by the inferred partition.
    for n, size in [(4, 16), (6, 32), (8, 64)]:
        for bits in rng.choice(2**n, size, replace=False):
            add(tuple(int(rng.choice(pools[int(x)])) for x in format(bits, f"0{n}b")))
    words = {}
    for ids, y in raw:
        word = "".join(str(code[i]) for i in ids)
        if words.setdefault(word, y) != y:
            raise ValueError("The partition did not preserve final counts")
    codes = [int(code[list(symbols).index(c)]) for c in ALPHABET]
    return (
        words,
        codes,
        dict(
            raw_strings=len(raw),
            raw_tokens=sum(len(w) for w, _ in raw),
            patterns=len(words),
            tokens=sum(map(len, words)),
        ),
    )


def storage(arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    copies = 5 if arm == "independent" else 1
    mods = 0 if arm == "rnn" else 1 if arm == "single" else 5
    # Store the 36 input group bits once, even for the independent bundle.
    scalars = 36 + copies * (100 + 20 + 10 + 1) + mods
    bits = 36 + 8 * (scalars - 36)
    if scalars > 999999:
        raise ValueError("Parameter budget exceeded")
    return scalars, bits


def validate(rec):
    if (rec["arm"], tuple(rec["moduli"])) not in JOBS:
        raise ValueError("Unexpected moduli")
    actual = 0
    for key, shape in (("W", (10, 10)), ("v", (10,)), ("E", (10, 2)), ("bias", ())):
        a = np.asarray(rec[key])
        if (
            a.shape != shape
            or a.dtype.kind not in "iu"
            or np.any((a < -128) | (a > 127))
        ):
            raise ValueError("Invalid signed 8-bit tensor")
        actual += a.size
    if len(rec["codes"]) != 36 or set(rec["codes"]) != {0, 1}:
        raise ValueError("Invalid input code map")
    copies = 5 if rec["arm"] == "independent" else 1
    actual = 36 + copies * (actual + sum(p > 0 for p in rec["moduli"]))
    if actual != storage(rec["arm"])[0] or actual > 999999:
        raise ValueError("Parameter accounting mismatch")


def predictions(rec, p, x):
    """NumPy reference on mapped token IDs, one sequence per row."""
    w = np.array(rec["W"], np.int32)
    e = np.array(rec["E"], np.int32)
    v = np.array(rec["v"], np.int32)
    h = np.zeros((len(x), 10), np.int32)
    total = np.zeros(len(x), np.int32)
    for bits in x.T:
        z = h @ w.T + e.T[bits]
        h = (z % p) & 3 if p else np.clip(z, 0, 3)
        total += h @ v + rec["bias"] >= 0
    return total


def losses(rec, words):
    losses = {p: 0 for p in rec["moduli"]}
    for n in sorted(set(map(len, words))):
        items = [w for w in words if len(w) == n]
        x = np.array([list(w) for w in items], np.int32)
        y = np.array([words[w] for w in items])
        for p in losses:
            losses[p] += int(np.abs(predictions(rec, p, x) - y).sum())
    return list(losses.values())


def fit(program, seed, arm, moduli, data, cap, restart):
    words, codes, stats = data
    # 5 concurrent fields or 5 separately optimized networks each pay five passes.
    limit = cap // (5 if arm == "independent" else len(moduli))
    stream = "".join(f"{w} {y}\n" for w, y in words.items())
    lines = subprocess.check_output(
        [
            str(program),
            str(seed),
            str(limit),
            str(limit // 5),
            str(restart),
            *map(str, moduli),
        ],
        input=stream,
        text=True,
    ).splitlines()
    rows = []
    for line in lines:
        t = line.split()
        steps, err, best_at, prefixes = map(int, t[:4])
        moves, improves, conflict, accepted, traded = map(int, t[5:10])
        weights = list(map(int, t[10:]))
        rec = dict(
            arm=arm,
            seed=seed,
            moduli=list(moduli),
            codes=codes,
            W=np.array(weights[:100]).reshape(10, 10).tolist(),
            E=np.array(weights[100:120]).reshape(10, 2).tolist(),
            v=weights[120:-1],
            bias=weights[-1],
        )
        validate(rec)
        terms = losses(rec, words)
        if sum(terms) != err or (steps < limit and steps != limit // 5 and err):
            raise ValueError("Native search and Python replay disagree")
        units = steps * len(moduli)
        info = dict(
            seed=seed,
            arm=arm,
            moduli=" ".join(map(str, moduli)),
            **stats,
            prefixes=prefixes,
            steps=steps,
            best_at=best_at,
            passes=units,
            updates=units * prefixes,
            uncached_tokens=units * stats["tokens"],
            seconds=float(t[4]),
            mae=err / (len(words) * len(moduli)),
            errors=" ".join(map(str, terms)),
            moves=moves,
            improves=improves,
            conflict=conflict,
            accepted=accepted,
            traded=traded,
        )
        rows.append((rec, info))
    if len(rows) == 1 and err:
        raise ValueError("Missing checkpoint")
    return rows[0], rows[-1]


def compile_search(program):
    subprocess.run(
        ["clang++", "-std=c++17", "-O3", str(SOURCE), "-o", str(program)], check=True
    )


def run(out, workers=6, seeds=SEEDS, cap=CAP, restart=RESTART):
    if cap < 25 or cap % 25 or restart < 1:
        raise ValueError("Expected cap divisible by 25 and positive restart")
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(
        json.dumps(
            dict(
                seeds=seeds,
                cap=cap,
                lower_cap=cap // 5,
                restart=restart,
                workers=workers,
                primes=PRIMES,
                composites=COMPOSITES,
            ),
            indent=2,
        )
        + "\n"
    )
    dataset = {s: training(s) for s in seeds}
    jobs = [(s, arm, p) for s in seeds for arm, p in JOBS]
    tic = perf_counter()
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(workers) as pool:
        program = Path(folder) / "mod_search"
        compile_search(program)

        def task(job):
            return fit(program, *job, dataset[job[0]], cap, restart)

        results = []
        for job, pair in zip(jobs, pool.map(task, jobs), strict=True):
            results.append(pair)
            if job[1] == "shared":
                print(job[0], "shared training MAE", pair[1][1]["mae"], flush=True)
    for i, name in enumerate(("early", "full")):
        folder = out / name
        folder.mkdir()
        records, logs = zip(*(r[i] for r in results), strict=True)
        (folder / "models.json").write_text(
            json.dumps(records, separators=(",", ":")) + "\n"
        )
        write_csv(folder / "training.csv", logs)
    print("Fit and replay seconds", round(perf_counter() - tic, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.out, args.workers)
