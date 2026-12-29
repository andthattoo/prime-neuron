"""Check a fixed-weight model against every token-by-token modulus schedule."""

import csv
from collections import deque
from pathlib import Path

from .mod_audit import ALPHABET, CELLS, LIMIT, Field, ids


def replay(record, text, schedule):
    """Independently replay a counterexample on the full ten-cell network."""
    state = [0] * len(CELLS)
    count = 0
    for char, p in zip(text, schedule, strict=True):
        code = record["codes"][ALPHABET.index(char)]
        z = [
            record["E"][i][code] + sum(record["W"][i][j] * state[j] for j in CELLS)
            for i in CELLS
        ]
        state = [(s % p) & 3 for s in z]
        count += record["bias"] + sum(record["v"][i] * state[i] for i in CELLS) >= 0
    expected = sum(a.isdigit() and b.isalpha() for a, b in zip(text, text[1:]))
    return expected, count


def audit(record, limit=LIMIT):
    """Every transition chooses both a character and a global modulus freely.

    Prune only ancestors computed from *raw* weights. A path may combine
    edges that are never simultaneously active at any single modulus.
    """
    field = Field(record, 0, limit)
    active = field.ancestors()
    moduli = tuple(record["moduli"])
    if not moduli or min(moduli) < 2:
        raise ValueError("Expected positive modular fields")
    incoming = [
        [(k, field.edges[j, i]) for k, j in enumerate(active) if (j, i) in field.edges]
        for i in active
    ]
    initial = ((0,) * len(active), False)
    parent = {initial: None}
    queue = deque([initial])

    def result(status, text="", schedule=()):
        expected = actual = ""
        if text:
            expected, actual = replay(record, text, schedule)
            if expected == actual:
                raise AssertionError("Failed to reproduce switching witness")
        return dict(
            seed=record["seed"],
            arm=record["arm"],
            status=status,
            witness=text,
            moduli=ids(schedule),
            expected=expected,
            actual=actual,
            states=len(parent),
        )

    while queue:
        state = queue.popleft()
        h, was_digit = state
        recurrent = [sum(h[k] * w for k, w in edges) for edges in incoming]
        for (code, digit), char in field.symbols.items():
            z = [value + field.e[i][code] for i, value in zip(active, recurrent)]
            for p in moduli:
                new = tuple((s % p) & 3 for s in z)
                fire = (
                    field.bias + sum(field.v[i] * v for i, v in zip(active, new)) >= 0
                )
                if fire != (was_digit and not digit):
                    text, schedule = [char], [p]
                    previous = state
                    while parent[previous] is not None:
                        previous, letter, modulus = parent[previous]
                        text.append(letter)
                        schedule.append(modulus)
                    return result("failed", "".join(reversed(text)), schedule[::-1])
                target = (new, digit)
                if target not in parent:
                    if len(parent) >= limit:
                        return result("unknown")
                    parent[target] = state, char, p
                    queue.append(target)
    return result("exact")


def run(records, out):
    """Audit only shared models already certified at every fixed modulus."""
    out = Path(out)
    with (out / "audit.csv").open(newline="") as f:
        fixed = {
            (int(r["seed"]), r["arm"], int(r["modulus"])): r["status"]
            for r in csv.DictReader(f)
        }
    rows = []
    for r in records:
        if r["arm"] not in ("shared", "composite"):
            continue
        if all(fixed[r["seed"], r["arm"], p] == "exact" for p in r["moduli"]):
            row = audit(r)
            if row["status"] == "failed" and len(set(row["moduli"].split())) < 2:
                raise AssertionError("Unexpected failure under a single modulus")
            rows.append(row)
    with (out / "switching.csv").open("x", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="seed arm status witness moduli expected actual states".split(),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows
