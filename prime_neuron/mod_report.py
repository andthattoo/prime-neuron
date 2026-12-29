"""Rebuild paired counting summaries, including exact circuit interventions."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import mod_audit, mod_fit, mod_switch, mod_transfer
from .common import transition_targets, write_csv


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate_runs(records, logs, seeds, cap):
    keys = [(s, a, m) for s in seeds for a, m in mod_fit.JOBS]
    if len(keys) != len(logs) or len(records) != len(keys):
        raise ValueError("Unexpected number of checkpoints")
    examples = {s: mod_fit.training(s) for s in seeds}
    for (s, a, fields), rec, log in zip(keys, records, logs, strict=True):
        mod_fit.validate(rec)
        assert (rec["seed"], rec["arm"], tuple(rec["moduli"])) == (s, a, fields)
        assert (
            int(log["seed"]),
            log["arm"],
            tuple(map(int, log["moduli"].split())),
        ) == (s, a, fields)
        words, codes, stats = examples[s]
        assert rec["codes"] == codes
        assert int(log["passes"]) == len(fields) * int(log["steps"])
        assert int(log["passes"]) <= (cap // 5 if a == "independent" else cap)
        assert mod_fit.losses(rec, words) == list(map(int, log["errors"].split()))
        assert all(int(log[k]) == v for k, v in stats.items())
        prefixes = {w[:t] for w in words for t in range(1, len(w) + 1)}
        assert int(log["prefixes"]) == len(prefixes)
        assert int(log["updates"]) == int(log["passes"]) * len(prefixes)


def validation(records, out):
    """Same unseen uniform-alphabet strings in every field, no model selection."""
    rng = np.random.default_rng(19902)
    inputs = rng.integers(36, size=(256, 1024), dtype=np.uint8)
    target = transition_targets(inputs)
    checks = []
    for rec in records:
        x = np.array(rec["codes"])[inputs]
        for p in rec["moduli"]:
            error = np.abs(mod_fit.predictions(rec, p, x) - target)
            checks.append(
                dict(
                    seed=rec["seed"],
                    arm=rec["arm"],
                    modulus=p,
                    n=len(x),
                    length=x.shape[1],
                    correct=int((error == 0).sum()),
                    mae=float(error.mean()),
                )
            )
    write_csv(out / "long.csv", checks)


def dependencies(group, minimum):
    detail = {}
    for kind in ("cells", "edges"):
        sets = [frozenset(r["essential_" + kind].split()) for r in group]
        detail["distinct_" + kind] = len(set(sets))
        detail["reversal_" + kind] = int(
            any(a - b and b - a for a, b in combinations(sets, 2))
        )
    minima = [minimum[r["arm"], r["seed"], r["modulus"]] for r in group]
    if not all(minima):
        raise ValueError("Missing minimum circuit evidence")
    detail["same_minimum_possible"] = int(bool(set.intersection(*minima)))
    return detail


def summarize(folder, cap):
    train = rows(folder / "training.csv")
    audit = rows(folder / "audit.csv")
    transfers = rows(folder / "transfer.csv")
    long = rows(folder / "long.csv")
    switches = {
        (r["arm"], r["seed"]): r["status"] for r in rows(folder / "switching.csv")
    }
    minimum = defaultdict(set)
    for r in rows(folder / "subsets.csv"):
        minimum[r["arm"], r["seed"], r["modulus"]].add(r["cells"])
    assert all(
        r["status"] != "unknown" and not int(r["unknown_lesions"] or "0") for r in audit
    )
    assert "unknown" not in switches.values()

    def lookup(r):
        return r["arm"], r["seed"], r["modulus"]

    fixed = {lookup(r): r for r in transfers if int(r["seen"])}
    longer = {lookup(r): r for r in long}
    results = []
    circuits = []
    permod = []
    for arm in mod_fit.ARMS:
        group = [r for r in audit if r["arm"] == arm]
        logs = [r for r in train if r["arm"] == arm]
        seeds = sorted({r["seed"] for r in group}, key=int)
        for p in sorted({r["modulus"] for r in group}, key=int):
            subset = [r for r in group if r["modulus"] == p]
            permod.append(
                dict(
                    arm=arm,
                    modulus=p,
                    seeds=len(subset),
                    exact=sum(r["status"] == "exact" for r in subset),
                    accuracy12=mean(
                        float(fixed[lookup(r)]["accuracy"]) for r in subset
                    ),
                    accuracy1024=mean(
                        int(longer[lookup(r)]["correct"]) / int(longer[lookup(r)]["n"])
                        for r in subset
                    ),
                )
            )
        for s in seeds:
            a = [r for r in group if r["seed"] == s]
            t = [r for r in logs if r["seed"] == s]
            exact = sum(r["status"] == "exact" for r in a)
            for r in a:
                if r["status"] == "exact":
                    assert (
                        float(fixed[lookup(r)]["step_accuracy"]) == 1
                        and float(longer[lookup(r)]["mae"]) == 0
                    )
            if exact == len(a) and arm in ("shared", "composite"):
                circuits.append(
                    dict(
                        arm=arm,
                        seed=s,
                        **dependencies(a, minimum),
                        switch=switches[arm, s],
                    )
                )

            def total(key):
                return sum(int(r[key]) for r in t)

            assert total("passes") <= cap
            results.append(
                dict(
                    arm=arm,
                    seed=s,
                    fields=len(a),
                    exact=exact,
                    all_exact=int(exact == len(a)),
                    training_fit=int(all(float(r["mae"]) == 0 for r in t)),
                    accuracy12=mean(float(fixed[lookup(r)]["accuracy"]) for r in a),
                    accuracy1024=mean(
                        int(longer[lookup(r)]["correct"]) / int(longer[lookup(r)]["n"])
                        for r in a
                    ),
                    mae1024=mean(float(longer[lookup(r)]["mae"]) for r in a),
                    passes=total("passes"),
                    state_updates=total("updates"),
                    seconds=sum(float(r["seconds"]) for r in t),
                    conflict=total("conflict"),
                    improves=total("improves"),
                    accepted=total("accepted"),
                    traded=total("traded"),
                )
            )
    write_csv(folder / "by_seed.csv", results)
    write_csv(folder / "by_modulus.csv", permod)
    if circuits:
        write_csv(folder / "circuits.csv", circuits)
    report = []
    for arm in mod_fit.ARMS:
        g = [r for r in results if r["arm"] == arm]
        d = [r for r in circuits if r["arm"] == arm]
        params, bits = mod_fit.storage(arm)

        def changed(name):
            return sum(r["distinct_" + name] > 1 for r in d) if d else ""

        report.append(
            dict(
                arm=arm,
                cap=cap,
                params=params,
                bits=bits,
                seeds=len(g),
                fit=sum(r["training_fit"] for r in g),
                all_exact=sum(r["all_exact"] for r in g),
                exact_fields=sum(r["exact"] for r in g),
                fields=sum(r["fields"] for r in g),
                accuracy12=mean(r["accuracy12"] for r in g),
                accuracy1024=mean(r["accuracy1024"] for r in g),
                mae1024=mean(r["mae1024"] for r in g),
                median_passes=median(r["passes"] for r in g),
                median_state_updates=median(r["state_updates"] for r in g),
                different_cells=changed("cells"),
                different_edges=changed("edges"),
                cell_reversal=sum(r["reversal_cells"] for r in d) if d else "",
                edge_reversal=sum(r["reversal_edges"] for r in d) if d else "",
                no_common_minimum=sum(1 - r["same_minimum_possible"] for r in d)
                if d
                else "",
                switch_exact=sum(r["switch"] == "exact" for r in d) if d else "",
            )
        )
    write_csv(folder / "summary.csv", report)
    return report


def run(root):
    config = json.loads((root / "config.json").read_text())
    combined = []
    for name, cap in (("full", config["cap"]), ("early", config["lower_cap"])):
        path = root / name
        records = json.loads((path / "models.json").read_text())
        validate_runs(records, rows(path / "training.csv"), config["seeds"], cap)
        mod_audit.run(records, path)
        mod_switch.run(records, path)
        mod_transfer.run(records, path)
        validation(records, path)
        combined.extend(summarize(path, cap))
    write_csv(root / "summary.csv", combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
