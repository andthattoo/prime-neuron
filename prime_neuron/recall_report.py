"""Consolidate paired recall logs and check the learned routing certificates."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import shutil
import statistics as stats


from . import recall as r
from .common import write_csv
from .recall_data import K, F, SEEDS, SPLITS, N_VALID, BATCH, STEPS, validation
from .recall_fit import certificate


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def audit(folder):
    """Reload all event systems. Compare actual reads, edited reads and algebra."""
    rows = read(folder / "metrics.csv")
    routed = read(folder / "routes.csv")
    for seed in SEEDS:
        valid = validation(seed)
        for label in ("shared", "free", "frozen"):
            model = r.Router.load(folder / f"{label}-{seed}.npz")
            cert = list(certificate(model))
            actual = [
                row
                for row in routed
                if row["model"] == label and int(row["seed"]) == seed
            ]
            if len(actual) != K * F or any(
                str(value) != stored[key]
                for stored, calc in zip(actual, cert, strict=True)
                for key, value in calc.items()
            ):
                raise ValueError("Invalid address certificate")
            for row in rows:
                if (
                    int(row["seed"]) != seed
                    or row["model"] != label
                    or int(row["examples"]) != BATCH * STEPS
                ):
                    continue
                x, y = valid[row["split"]]
                predicted = r.predict(model, x, row["intervention"])
                if (predicted == y).sum() != int(row["correct"]) or int(
                    row["params"]
                ) != model.stored:
                    raise ValueError("Replayed score mismatch")
    return rows


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (
            row["model"],
            int(row["params"]),
            int(row["examples"]),
            row["split"],
            row.get("intervention", "normal"),
        )
        if (
            int(row["n"]) != N_VALID
            or abs(float(row["accuracy"]) - int(row["correct"]) / N_VALID) > 1e-8
        ):
            raise ValueError("Inconsistent rows")
        groups[key].append((int(row["seed"]), float(row["accuracy"])))
    for (model, params, n, split, iv), pairs in groups.items():
        seeds, values = zip(*sorted(pairs))
        if seeds != SEEDS or params >= 1_000_000:
            raise ValueError("Unpaired scores or parameter cap")
        yield dict(
            model=model,
            params=params,
            examples=n,
            split=split,
            intervention=iv,
            mean_accuracy=stats.mean(values),
            sd_accuracy=stats.stdev(values),
            worst_accuracy=min(values),
            correct=sum(round(N_VALID * a) for a in values),
            total=N_VALID * len(values),
        )


def trace(folder):
    """An example from the held-out combination (key=0,field=0)."""
    model = r.Router.load(folder / "shared-42.npz")
    x, y = validation(42)["held"]
    q = x[4, -1, :2]
    j, e, h, decoder = model.routes(*q)
    hiddens = r.emit(x[4:5], model.cells)[0]
    memory = 0
    for t, (record, state) in enumerate(zip(x[4, :-1], hiddens, strict=True)):
        if state[j] == e:
            memory = int(state[h])
        yield dict(
            step=t + 1,
            key=record[0],
            value0=record[1],
            value1=record[2],
            value2=record[3],
            writer=j,
            writer_state=state[j],
            event=e,
            selected_slot_written=int(state[j] == e),
            payload=h,
            current_payload_state=state[h],
            saved_payload_state=memory,
            decoded=decoder[memory],
        )
    if decoder[memory] != r.predict(model, x[4:5])[0] or y[4] != decoder[memory]:
        raise ValueError("Trace mismatch")


def run(events, transformers, controls, out):
    rows = (
        audit(events)
        + read(transformers / "metrics.csv")
        + read(controls / "metrics.csv")
    )
    aggregate = list(summary(rows))
    final = [
        row
        for row in aggregate
        if row["examples"] == BATCH * STEPS and row["intervention"] == "normal"
    ]
    if len(final) != 7 * len(SPLITS):
        raise ValueError("Missing comparisons")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "summary.csv", aggregate)
    write_csv(out / "trace.csv", list(trace(events)))
    for folder, name in (
        (events, "events"),
        (transformers, "transformers"),
        (controls, "controls"),
    ):
        shutil.copytree(folder, out / name)
    print("Validated paired scores and replayed all event checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("events", "transformers", "controls", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.events, args.transformers, args.controls, args.out)
