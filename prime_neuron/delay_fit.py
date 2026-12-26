"""Fit and audit the delayed counters. The native learner sees only final totals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from .common import ALPHABET, write_csv
from .delayed import ARMS, BANK, SEEDS, Model, audit, inspect, training

SOURCE = Path(__file__).resolve().parents[1] / "tools/delay_direct.cpp"


def direct(program, arm, seed, data, budget, compact=False):
    stream = (
        " ".join(map(str, BANK)) + "\n" + "".join(f"{word} {y}\n" for word, y in data)
    )
    start = perf_counter()
    out = subprocess.run(
        [str(program), arm, str(seed), str(budget)] + (["compact"] if compact else []),
        input=stream,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout), perf_counter() - start


def model_from(row):
    return Model(
        row["arm"],
        tuple(row["codes"]),
        tuple(map(tuple, row["cells"])),
        tuple(row["head"]),
    )


def fit(program, budget, job, compact):
    seed, arm = job
    data, codes, n, t = training(seed)
    fit, seconds = direct(program, arm, seed, data, budget, compact)
    row = dict(seed=seed, arm=arm, codes=codes, **fit)
    model = model_from(row)
    if sum(abs(model.predict(w) - y) for w, y in data) != row["error"]:
        raise RuntimeError("Trainer and replay disagree")
    stats = dict(
        seed=seed,
        arm=arm,
        stored=model.stored,
        raw_strings=n,
        raw_tokens=t,
        strings=len(data),
        tokens=sum(len(w) for w, _ in data),
        proposals=fit["evals"],
        train_absolute_error=fit["error"],
        seconds=round(seconds, 4),
    )
    return row, stats


def validate(model, batches):
    # Cache evaluated edges across samples, for scoring only.
    nxt = np.zeros((64, 2), np.uint8)
    pulse = np.zeros_like(nxt)
    for packed in range(64):
        state = tuple((packed >> i) & 3 for i in (0, 2, 4))
        for digit, idx in enumerate((0, 26)):
            h, y = model.step(state, model.codes[idx])
            nxt[packed, digit] = sum(v << (2 * i) for i, v in enumerate(h))
            pulse[packed, digit] = y
    for words, labels in batches:
        h = np.zeros(len(labels), np.uint8)
        total = np.zeros(len(labels), np.int64)
        for x in words:
            total += pulse[h, x]
            h = nxt[h, x]
        yield dict(
            length=len(words),
            n=len(labels),
            correct=int((labels == total).sum()),
            mae=float(np.abs(labels - total).mean()),
        )


def validation_batches():
    rng = np.random.default_rng(20261226)
    for length, n in ((16, 2048), (64, 1024), (256, 512), (4096, 256)):
        bits = rng.integers(2, size=(length, n), dtype=np.uint8)
        yield bits, (bits[:-3] * (1 - bits[3:])).sum(axis=0, dtype=np.int64)


def save(out, records):
    batches = list(validation_batches())
    summaries, neurons, validation, states = [], [], [], []
    for row, stats in records:
        model = model_from(row)
        result, units = inspect(model)
        key = dict(seed=row["seed"], arm=row["arm"])
        summaries.append({**stats, **result})
        neurons.extend({**key, **r} for r in units)
        validation.extend({**key, **r} for r in validate(model, batches))
        for (h, mask), prefix in audit(model)[0].items():
            states.append(
                dict(
                    **key,
                    prefix=prefix,
                    history=format(mask, "03b"),
                    A=h[0],
                    B=h[1],
                    C=h[2],
                    field=sum(model.broadcasts(h)) if model.arm in ARMS[1:4] else None,
                    on_letter=model.step(h, model.codes[0])[1],
                    on_digit=model.step(h, model.codes[26])[1],
                )
            )
    for name, rows in [
        ("training", summaries),
        ("neurons", neurons),
        ("validation", validation),
        ("states", states),
    ]:
        write_csv(out / (name + ".csv"), rows)


def experiment(out, budget=2_000_000, workers=4, compact=False):
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(s, a) for s in SEEDS for a in ARMS]
    with (
        tempfile.TemporaryDirectory() as folder,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        program = Path(folder) / "delay_direct"
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", str(SOURCE), "-o", str(program)],
            check=True,
        )
        records = []
        for item in pool.map(lambda job: fit(program, budget, job, compact), jobs):
            records.append(item)
            print(
                item[1]["seed"],
                item[1]["arm"],
                item[1]["train_absolute_error"],
                flush=True,
            )
    models = dict(
        budget=budget, alphabet=ALPHABET, bank=BANK, models=[row for row, _ in records]
    )
    if compact:
        models["compact"] = True
    (out / "models.json").write_text(json.dumps(models, indent=2) + "\n")
    save(out, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/delayed"))
    parser.add_argument("--budget", type=int, default=2_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    experiment(args.out, args.budget, args.workers, args.compact)
