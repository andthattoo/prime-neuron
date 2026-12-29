"""Certify the classifiers, report seed results and inspect the trained state machine."""

import argparse
from collections import deque
from itertools import permutations
from pathlib import Path
import csv
import json
from statistics import mean

from . import mod_tasks_audit as audit
from . import mod_tasks_direct as direct
from .mod_tasks_trace import step
from .common import write_csv

PRIMES = direct.PRIMES


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def summary(checked):
    for arm in ("joint", "independent", "structured"):
        rows = [x for x in checked if x["arm"] == arm]
        expected = (0,) if arm == "structured" else direct.SEEDS
        for p in (*PRIMES, None):
            group = [r for r in rows if p is None or r["modulus"] == p]
            if p is not None:
                assert sorted(r["seed"] for r in group) == list(expected)
            exact = sum(
                all(r["status"] == "exact" for r in group if r["seed"] == s)
                for s in expected
            )
            yield dict(
                arm=arm,
                task=audit.TASKS.get(p, "all"),
                modulus=p,
                networks=len(expected),
                perfect=exact,
                exact_fields=sum(r["status"] == "exact" for r in group),
                train=mean(r["train_correct"] / r["train_n"] for r in group),
                accuracy12=mean(r["accuracy"] for r in group),
                balanced12=mean(r["balanced_accuracy"] for r in group),
            )


def certify_assignments(path):
    """Model weights and the training-only selection were frozen before certification."""
    found = json.loads((path / "assignments.json").read_text())
    primary = json.loads((path / "models.json").read_text())[0]
    inputs = read(path / "search.csv")
    orders = list(permutations(PRIMES))
    assert len(inputs) == len(orders)
    assert found[0]["id"] == 0 and found[0]["network"] == primary
    assert [r["id"] for r in found] == [
        i for i, x in enumerate(inputs) if int(x["solved"])
    ]
    lookup = {r["id"]: r for r in found}
    rows = []
    for i, (row, assignment) in enumerate(zip(inputs, orders, strict=True)):
        assert row["assignment"] == " ".join(map(str, assignment))
        outcome = "no_fit"
        if i in lookup:
            record = lookup[i]
            assert tuple(record["assignment"]) == assignment
            rec = record["network"]
            direct.storage(rec)
            checks = [
                audit.Audit(rec, p, reference=q).check().status
                for p, q in zip(PRIMES, assignment, strict=True)
            ]
            assert "unknown" not in checks
            outcome = "exact" if all(s == "exact" for s in checks) else "failed"
        rows.append(
            dict(
                id=i,
                **{
                    f"mod_{p}": audit.TASKS[t]
                    for p, t in zip(PRIMES, assignment, strict=True)
                },
                result=outcome,
            )
        )
    write_csv(path / "permutations.csv", rows)


def reachable(model, p):
    """Inspect the *full* ten-dimensional state, without pruning or an oracle."""
    zero = (0,) * 10
    todo = deque([zero])
    paths = {zero: ""}
    rows = []
    while todo:
        h = todo.popleft()
        for x in range(2):
            nxt, score = step(model, h, x, p)
            text = paths[h] + str(x)
            if nxt not in paths:
                paths[nxt] = text
                todo.append(nxt)
            rows.append(
                dict(
                    modulus=p,
                    task=audit.TASKS[p],
                    example=text,
                    bit=x,
                    previous="".join(map(str, h)),
                    state="".join(map(str, nxt)),
                    score=score,
                    answer=int(score >= 0),
                )
            )
    cols = list(zip(*(r["state"] for r in rows), strict=True))
    variable = [i for i, col in enumerate(cols) if len(set(col)) > 1]
    return rows, variable


def run(root):
    checks = []
    for arm in ("direct", "structured"):
        path = root / arm
        data = json.loads((path / "models.json").read_text())
        for rec in data:
            direct.storage(rec)
        rows = audit.run(data, path)
        assert all(
            r["status"] != "unknown" and not int(r["unknown_clamps"] or 0) for r in rows
        )
        if arm == "direct":
            logs = read(path / "training.csv")
            for rec, log in zip(data, logs, strict=True):
                assert log["arm"] == rec["arm"] and int(log["seed"]) == rec["seed"]
                assert log["moduli"] == " ".join(map(str, rec["moduli"]))
                assert int(log["bundle_params"]) == direct.storage(rec)
                assert list(map(int, log["errors"].split())) == [
                    direct.errors(rec, p) for p in rec["moduli"]
                ]
        checks.extend(rows)
    write_csv(root / "summary.csv", list(summary(checks)))
    certify_assignments(root / "structured")
    roles = read(root / "structured" / "search.csv")[0]["roles"]
    transitions = []
    for p, cell in zip(PRIMES, map(int, roles.split()), strict=True):
        table, variable = reachable(data[0], p)
        assert variable == [cell]
        transitions.extend(table)
    write_csv(root / "structured" / "states.csv", transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
