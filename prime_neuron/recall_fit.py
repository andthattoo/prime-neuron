"""Fit associative recall models and audit which events they actually read."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from . import recall as r
from .common import write_csv
from .recall_data import K, F, V, SEEDS, HELD, STEPS, BATCH, training, validation

INTERVENTIONS = ("writer", "event", "payload", "mute", "latest", "oldest")


def certificate(model):
    """Sufficient condition for every length and every record with a present key."""
    records = np.array(
        list(product(range(K), range(V), range(V), range(V))), dtype=np.uint8
    )
    states = r.codebook(model.cells)[np.arange(r.N), records[:, model.cells[:, 0]]]
    for k, f in product(range(K), range(F)):
        j, e, h, decoder = model.routes(k, f)
        requested = records[:, 0] == k
        fires = states[:, j] == e
        reads = decoder[states[requested, h]]
        precise = np.array_equal(fires, requested)
        decodes = np.array_equal(reads, records[requested, f + 1])
        yield dict(
            key=k,
            field=f,
            held=int((k, f) in HELD),
            writer=j,
            event=e,
            payload=h,
            writer_input=model.cells[j, 0],
            payload_input=model.cells[h, 0],
            writer_prime=r.BANK[model.cells[j, 1]],
            payload_prime=r.BANK[model.cells[h, 1]],
            event_exact=int(precise),
            value_exact=int(decodes),
            certified=int(precise and decodes and j != h),
            firing_rows=int(fires.sum()),
            decoder="".join(map(str, decoder)),
        )


def evaluate(model, seed, name, n, valid, changed=False):
    for split, (x, y) in valid.items():
        if n != BATCH * STEPS and split not in ("standard", "held"):
            continue
        interventions = ("normal", *INTERVENTIONS) if changed else ("normal",)
        for intervention in interventions:
            guess = r.predict(model, x, intervention)
            yield dict(
                model=name,
                seed=seed,
                params=model.stored,
                examples=n,
                split=split,
                intervention=intervention,
                n=len(y),
                correct=int((guess == y).sum()),
                accuracy=float((guess == y).mean()),
            )


def job(args):
    seed, out = args
    x, y = training(seed)
    valid = validation(seed)
    r.native()
    primary = []
    routes = []
    fit = []
    evalsec = 0.0
    prefixsec = 0.0

    def check(p, n):
        nonlocal prefixsec, evalsec
        start = perf_counter()
        free, tied, hits = r.fit_both(p, r.counts(x[:n], y[:n], p))
        if n < len(x):
            prefixsec += perf_counter() - start
        fit.append(
            dict(
                seed=seed,
                examples=n,
                key_to_event_correct=hits[0],
                field_to_event_correct=hits[1],
                selected=tied.style,
            )
        )
        t = perf_counter()
        for name, model in [("free", free), ("shared", tied)]:
            if n == len(x):
                filename = out / f"{name}-{seed}.npz"
                model.save(filename)
                model = r.Router.load(filename)
                routes.extend(
                    dict(model=name, seed=seed, **d) for d in certificate(model)
                )
            primary.extend(
                evaluate(model, seed, name, n, valid, n == len(x) and name == "shared")
            )
        evalsec += perf_counter() - t

    start = perf_counter()
    initial, _, trace = r.fit_stream(seed, x, y, check)
    elapsed = perf_counter() - start - prefixsec - evalsec
    _, frozen, _ = r.fit_both(initial, r.counts(x, y, initial))
    frozen.save(out / f"frozen-{seed}.npz")
    routes.extend(dict(model="frozen", seed=seed, **d) for d in certificate(frozen))
    primary.extend(evaluate(frozen, seed, "frozen", len(x), valid))
    cost = dict(
        seed=seed,
        examples=len(x),
        rounds=len(trace),
        replacements=sum(int(row["choice"] > 0) for row in trace),
        histogram_updates=len(x) * 4 * ((r.N + r.CHALLENGERS) ** 2 + r.N**2),
        train_s=elapsed,
    )
    return primary, routes, fit, trace, cost


def run(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        seeds=SEEDS,
        keys=K,
        fields=F,
        values=V,
        examples=BATCH * STEPS,
        cells=r.N,
        held=HELD,
        window=r.WINDOW,
        challengers=r.CHALLENGERS,
        prime_bank=r.BANK,
        shift=r.SHIFT,
        workers=workers,
    )
    (out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(job, [(s, out) for s in SEEDS]))
    for i, name in enumerate(("metrics", "routes", "directions", "edits")):
        write_csv(
            out / (name + ".csv"), [row for result in results for row in result[i]]
        )
    write_csv(out / "cost.csv", [result[-1] for result in results])
    for result in results:
        print(
            result[-1],
            sum(row["certified"] for row in result[1] if row["model"] == "shared"),
            "certified",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.out, args.workers)
