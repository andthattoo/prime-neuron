"""Exact count, causal lesion and minimum-subnetwork audits after training.

Count equality on *all* finite strings implies equality of every increment:
both a prefix and that prefix plus one token must be correct. A breadth-first
search therefore needs only the recurrent state and the preceding digit flag.
The first wrong increment produces a shortest wrong-count string.
"""

import csv
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import string


ALPHABET = string.ascii_lowercase + string.digits
CELLS = tuple(range(10))
LIMIT = 100_000


@dataclass(frozen=True)
class Result:
    status: str
    states: int
    witness: str = ""


def _search(weights, bias, symbols, modulus, limit):
    """Explore only the retained cells with a path to the readout."""
    initial = ((0,) * len(weights), False)
    queue = deque([initial])
    parent = {initial: None}
    while queue:
        state = queue.popleft()
        old, digit = state
        for (code, next_digit), char in symbols.items():
            current = []
            score = bias
            for inputs, embedding, output in weights:
                z = embedding[code]
                for source, w in inputs:
                    z += old[source] * w
                h = (z % modulus) & 3 if modulus else min(3, max(0, z))
                current.append(h)
                score += h * output
            if (score >= 0) != (digit and not next_digit):
                letters = [char]
                cursor = state
                while parent[cursor] is not None:
                    cursor, edge = parent[cursor]
                    letters.append(edge)
                return Result("failed", len(parent), "".join(reversed(letters)))
            new = (tuple(current), next_digit)
            if new not in parent:
                if len(parent) >= limit:
                    return Result("unknown", len(parent))
                parent[new] = (state, char)
                queue.append(new)
    return Result("exact", len(parent))


class Field:
    """An evaluation-only view of a trained integer network at one modulus."""

    def __init__(self, record, modulus, limit=LIMIT):
        self.modulus = int(modulus)
        self.limit = limit
        if len(record["codes"]) != len(ALPHABET) or limit < 1 or self.modulus < 0:
            raise ValueError("Invalid alphabet, limit or modulus")
        # All symbols with a common (observed code, true class) induce the same
        # joint transition. Keep a real example character for counterexamples.
        self.symbols = {}
        for code, char in zip(record["codes"], ALPHABET, strict=True):
            self.symbols.setdefault((int(code), char.isdigit()), char)
        self.bias = int(record["bias"])
        self.v = tuple(map(int, record["v"]))
        self.e = tuple(tuple(map(int, row)) for row in record["E"])
        w = tuple(tuple(map(int, row)) for row in record["W"])
        if (
            len(w) != 10
            or len(self.v) != 10
            or len(self.e) != 10
            or any(len(row) != 10 for row in w)
            or any(len(row) != 2 for row in self.e)
            or any(code not in (0, 1) for code, _ in self.symbols)
        ):
            raise ValueError("Expected a 10-cell network with binary input codes")
        self.edges = {(j, i): w[i][j] for j in CELLS for i in CELLS if w[i][j]}
        self.effective = {
            (j, i): value
            for (j, i), value in self.edges.items()
            if not modulus or value % modulus
        }
        self.cache = {}

    def ancestors(self, keep=CELLS, cut=None):
        """Zero clamps and zeroed edges can only remove paths to the output."""
        active = {i for i in keep if self.v[i]}
        while True:
            old = len(active)
            for j, i in self.effective:
                if i in active and j in keep and cut != (j, i):
                    active.add(j)
            if len(active) == old:
                return tuple(sorted(active))

    def check(self, keep=CELLS, cut=None):
        """Keep only these cells. Optionally delete edge (source, target)."""
        active = self.ancestors(keep, cut)
        if cut not in self.effective or any(i not in active for i in cut):
            cut = None
        key = active, cut
        if key not in self.cache:
            weights = []
            for i in active:
                inputs = [
                    (k, self.effective[j, i])
                    for k, j in enumerate(active)
                    if (j, i) in self.effective and (j, i) != cut
                ]
                weights.append((inputs, self.e[i], self.v[i]))
            self.cache[key] = _search(
                weights, self.bias, self.symbols, self.modulus, self.limit
            )
        return self.cache[key]

    def minimum(self):
        """Return every smallest exact subset, or None if inconclusive.

        A cell with no output path in the intact network can be removed
        from any sufficient subset, so cannot occur in a smallest one.
        Do not assume that correctness is monotone under adding cells.
        """
        candidates = self.ancestors()
        for size in range(len(candidates) + 1):
            exact = []
            for keep in combinations(candidates, size):
                status = self.check(keep).status
                if status == "unknown":
                    return None
                if status == "exact":
                    exact.append(keep)
            if exact:
                return exact
        return []


def ids(items):
    return " ".join(map(str, items))


def audit(record, p, limit=LIMIT):
    field = Field(record, p, limit)
    key = dict(seed=record["seed"], arm=record["arm"], modulus=p)
    baseline = field.check()
    summary = dict(
        **key,
        **vars(baseline),
        ancestors=ids(field.ancestors()),
        nonzero_edges=len(field.edges),
        effective_edges=len(field.effective),
        essential_cells="",
        essential_edges="",
        unknown_lesions="",
        min_size="",
        min_sets="",
    )
    lesions, subsets = [], []
    if baseline.status == "exact":
        for i in CELLS:
            result = field.check(tuple(j for j in CELLS if i != j))
            lesions.append(dict(**key, kind="cell", id=str(i), **vars(result)))
        for j, i in field.edges:
            result = field.check(cut=(j, i))
            lesions.append(dict(**key, kind="edge", id=f"{j}>{i}", **vars(result)))
        for kind in ("cell", "edge"):
            summary[f"essential_{kind}s"] = ids(
                r["id"]
                for r in lesions
                if r["kind"] == kind and r["status"] == "failed"
            )
        summary["unknown_lesions"] = sum(r["status"] == "unknown" for r in lesions)
        minimum = field.minimum()
        if minimum is not None:
            summary.update(min_size=len(minimum[0]), min_sets=len(minimum))
            for keep in minimum:
                subsets.append(dict(**key, size=len(keep), cells=ids(keep)))
    return summary, lesions, subsets


def run(records, out):
    """Audit all fields independently, including every tied minimum subset."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    summaries, lesions, subsets = [], [], []
    for record in records:
        for p in record["moduli"]:
            summary, interventions, minima = audit(record, p)
            summaries.append(summary)
            lesions.extend(interventions)
            subsets.extend(minima)
    keys = ["seed", "arm", "modulus"]
    for filename, rows, fields in (
        ("audit", summaries, list(summaries[0])),
        ("lesions", lesions, keys + ["kind", "id", "status", "states", "witness"]),
        ("subsets", subsets, keys + ["size", "cells"]),
    ):
        with (out / f"{filename}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return summaries
