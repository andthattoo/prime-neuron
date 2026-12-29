"""Train the same signed-byte network on five binary tasks, jointly or separately."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from .common import write_csv
from .mod_fit import PRIMES, RESTART, SEEDS

SOURCE = Path(__file__).resolve().parents[1] / "tools/mod_tasks_direct.cpp"
CANDIDATES = 60_000
JOBS = (("joint", PRIMES), *(("independent", (p,)) for p in PRIMES))
WORDS = tuple(bin(k)[3:] for k in range(2, 128))


def targets(word):
    """Final labels in prime order. Include leading zeroes and the one-bit case."""
    if not word or set(word) - set("01"):
        raise ValueError("Expected nonempty binary word")
    return (
        word.count("1") % 2,
        int(word[0]),
        int(word[-2]) if len(word) > 1 else 0,
        int("11" in word),
        int(int(word, 2) % 3 == 0),
    )


LABELS = dict(zip(PRIMES, zip(*(targets(w) for w in WORDS), strict=True), strict=True))


def storage(rec):
    """Include each fixed modulus, with no hidden token map or task indicator."""
    if (rec["arm"], tuple(rec["moduli"])) not in (*JOBS, ("structured", PRIMES)):
        raise ValueError("Unknown model")
    actual = 0
    for name, shape in (("W", (10, 10)), ("E", (10, 2)), ("v", (10,)), ("bias", ())):
        a = np.asarray(rec[name])
        if (
            a.shape != shape
            or a.dtype.kind not in "iu"
            or np.any((a < -128) | (a > 127))
        ):
            raise ValueError("Expected signed 8-bit coefficients")
        actual += a.size
    copies = len(PRIMES) if rec["arm"] == "independent" else 1
    total = copies * (actual + len(rec["moduli"]))
    if total != copies * 131 + len(PRIMES) or total > 999999:
        raise ValueError("Parameter count mismatch")
    return total


def errors(rec, p):
    """Independent uncompressed forward pass on the training strings."""
    W, E, v = (np.array(rec[name], np.int32) for name in ("W", "E", "v"))
    state = np.zeros((len(WORDS), 10), np.int32)
    for lag in reversed(range(6)):
        bit = np.array([int(w[-1 - lag]) if len(w) > lag else -1 for w in WORDS])
        keep = bit != -1
        state[keep] = ((state[keep] @ W.T + E.T[bit[keep]]) % p) & 3
    return int(np.count_nonzero((state @ v + rec["bias"] >= 0) != LABELS[p]))


def fit(program, seed, arm, moduli, budget=CANDIDATES, restart=RESTART):
    if (arm, moduli) not in JOBS or budget < 1 or restart < 1:
        raise ValueError("Invalid configuration")
    flags = [seed, budget, restart, *moduli]
    data = " ".join(str(y) for p in moduli for y in LABELS[p])
    words = subprocess.check_output(
        [str(program), *map(str, flags)], input=data, text=True
    ).split()
    steps, best_at = map(int, words[:2])
    seconds = float(words[2])
    moves, improves, conflict, accepted, traded = map(int, words[3:8])
    count = len(moduli)
    terms = list(map(int, words[8 : 8 + count]))
    weights = list(map(int, words[8 + count :]))
    rec = dict(
        arm=arm,
        seed=seed,
        moduli=list(moduli),
        W=np.array(weights[:100]).reshape(10, 10).tolist(),
        E=np.array(weights[100:120]).reshape(10, 2).tolist(),
        v=weights[120:-1],
        bias=weights[-1],
    )
    params = storage(rec)
    if terms != [errors(rec, p) for p in moduli] or (steps != budget and sum(terms)):
        raise ValueError("Final training replay failed")
    info = dict(
        seed=seed,
        arm=arm,
        moduli=" ".join(map(str, moduli)),
        errors=" ".join(map(str, terms)),
        train_accuracy=1 - sum(terms) / (count * len(WORDS)),
        steps=steps,
        best_at=best_at,
        passes=steps * count,
        updates=steps * count * len(WORDS),
        seconds=seconds,
        moves=moves,
        improves=improves,
        conflict=conflict,
        accepted=accepted,
        traded=traded,
        bundle_params=params,
    )
    return rec, info


def compile_search(program):
    subprocess.run(
        ["clang++", "-std=c++17", "-O3", str(SOURCE), "-o", str(program)], check=True
    )


def run(out, workers=6):
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        seeds=SEEDS,
        primes=PRIMES,
        candidates_per_network=CANDIDATES,
        restart=RESTART,
        words=len(WORDS),
        max_length=6,
        workers=workers,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    tic = perf_counter()
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(workers) as pool:
        program = Path(folder) / "direct"
        compile_search(program)
        jobs = [(s, arm, p) for s in SEEDS for arm, p in JOBS]

        def fit_one(job):
            return fit(program, *job)

        models, logs = zip(*pool.map(fit_one, jobs), strict=True)
    (out / "models.json").write_text(json.dumps(models, separators=(",", ":")) + "\n")
    write_csv(out / "training.csv", logs)
    print(len(models), "checkpoints in", round(perf_counter() - tic, 3), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.out, args.workers)
