"""Independent finite-state proofs and held-out validation for binary tasks.

At each transition the predicted bit must be correct for a string ending there.
Checking edges, including those leading to previously seen states, excludes
only the empty input. There is no accumulator.
"""

import csv
from collections import deque
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

TASKS = {
    5: "parity",
    7: "first",
    11: "penultimate",
    13: "contains_11",
    17: "divisible_3",
}
WIDTH = 10
LIMIT = 100_000
LENGTH = 12


def target(p, text):
    """Whole-string labels, independent of the reference state machines."""
    if p == 5:
        return text.count("1") % 2
    if p == 7:
        return int(text[0])
    if p == 11:
        return int(len(text) >= 2 and text[-2] == "1")
    if p == 13:
        return int("11" in text)
    if p == 17:
        return int(int(text, 2) % 3 == 0)
    raise ValueError("Unknown task")


def transition(p, q, x):
    """Return (next oracle state, expected bit). State zero starts each task."""
    if p == 5:
        return q ^ x, q ^ x
    if p == 7:
        first = q or (1 + x)
        return first, int(first == 2)
    if p == 11:
        return x, q
    if p == 13:
        status = 2 if q == 2 or (q == 1 and x) else x
        return status, int(status == 2)
    if p == 17:
        remainder = (2 * q + x) % 3
        return remainder, int(remainder == 0)
    raise ValueError("Unknown task")


def parameters(record):
    arrays = []
    for name, shape in (
        ("W", (WIDTH, WIDTH)),
        ("E", (WIDTH, 2)),
        ("v", (WIDTH,)),
        ("bias", ()),
    ):
        value = np.asarray(record[name])
        if (
            value.shape != shape
            or value.dtype.kind not in "iu"
            or np.any((value < -128) | (value > 127))
        ):
            raise ValueError(f"Invalid signed byte parameter {name}")
        arrays.append(value.astype(np.int32))
    return arrays


@cache
def labels(p, length):
    return np.array(
        [target(p, format(i, f"0{length}b")) for i in range(1 << length)], dtype=bool
    )


def validation(record, p):
    """Evaluate all nonempty training prefixes and all length-12 binary strings."""
    w, e, v, bias = parameters(record)
    h = np.zeros((1, WIDTH), np.int32)
    train_correct = 0
    for n in range(1, LENGTH + 1):
        s = ((h @ w.T)[:, None, :] + e.T).reshape(-1, WIDTH)
        h = (s % p) & 3
        if n <= 6:
            train_correct += int(np.count_nonzero((h @ v + bias >= 0) == labels(p, n)))
    pred = h @ v + bias >= 0
    y = labels(p, LENGTH)
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    pos = int(y.sum())
    return dict(
        train_correct=train_correct,
        train_n=(2 << 6) - 2,
        correct=tp + tn,
        n=len(y),
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=0.5 * (tp / pos + tn / (len(y) - pos)),
        positives=pos,
        tp=tp,
        tn=tn,
    )


@dataclass(frozen=True)
class Result:
    status: str
    states: int
    witness: str = ""
    expected: int | str = ""
    actual: int | str = ""


def replay(record, p, text, clamp=None):
    """Check a witness using the full dense update, independent of BFS pruning."""
    w, e, v, bias = parameters(record)
    h = np.zeros(WIDTH, dtype=np.int32)
    for bit in text:
        h = ((w @ h + e[:, int(bit)]) % p) & 3
        if clamp is not None:
            h[clamp] = 0
    return int(h @ v + bias >= 0)


class Audit:
    def __init__(self, record, p, limit=LIMIT, *, reference=None):
        if p not in TASKS or limit < 1:
            raise ValueError("Invalid prime or state limit")
        self.record = record
        self.p = p
        self.reference = p if reference is None else reference
        if self.reference not in TASKS:
            raise ValueError("Unknown reference")
        self.limit = limit
        w, e, v, bias = parameters(record)
        # A multiple of p contributes zero before the low-two-bit projection.
        self.w = (w % p).tolist()
        self.e = e.tolist()
        self.v = v.tolist()
        self.bias = int(bias)
        self.cache = {}

    def check(self, clamp=None):
        """Restrict to ancestors of the readout in the remaining network."""
        if clamp is not None and clamp not in range(WIDTH):
            raise ValueError("Invalid neuron")
        active = {j for j, a in enumerate(self.v) if a and j != clamp}
        queue = list(active)
        while queue:
            for j, w in enumerate(self.w[queue.pop()]):
                if w and j != clamp and j not in active:
                    queue.append(j)
                    active.add(j)
        key = tuple(sorted(active))
        if key not in self.cache:
            self.cache[key] = self.search(key)
        result = self.cache[key]
        if result.status == "failed":
            if (
                target(self.reference, result.witness) != result.expected
                or replay(self.record, self.p, result.witness, clamp) != result.actual
            ):
                raise AssertionError("Could not reproduce a failing witness")
        return result

    def search(self, active):
        weights = [
            (
                tuple((k, self.w[i][j]) for k, j in enumerate(active) if self.w[i][j]),
                self.e[i],
                self.v[i],
            )
            for i in active
        ]
        start = ((0,) * len(active), 0)
        queue = deque([start])
        parent = {start: None}
        while queue:
            source = queue.popleft()
            old, q = source
            for x in (0, 1):
                current = []
                score = self.bias
                for inputs, embedding, output in weights:
                    z = embedding[x]
                    for j, w in inputs:
                        z += old[j] * w
                    h = (z % self.p) & 3
                    current.append(h)
                    score += h * output
                nxt, expected = transition(self.reference, q, x)
                actual = int(score >= 0)
                if actual != expected:
                    digits = [str(x)]
                    cursor = source
                    while parent[cursor] is not None:
                        cursor, bit = parent[cursor]
                        digits.append(str(bit))
                    return Result(
                        "failed",
                        len(parent),
                        "".join(reversed(digits)),
                        expected,
                        actual,
                    )
                state = (tuple(current), nxt)
                if state not in parent:
                    if len(parent) >= self.limit:
                        return Result("unknown", len(parent))
                    parent[state] = (source, x)
                    queue.append(state)
        return Result("exact", len(parent))


def audit(record, p, limit=LIMIT):
    field = Audit(record, p, limit)
    key = dict(seed=record["seed"], arm=record["arm"], modulus=p, task=TASKS[p])
    check = field.check()
    row = dict(
        **key,
        **vars(check),
        **validation(record, p),
        essential_cells="",
        unknown_clamps="",
    )
    clamps = []
    if check.status == "exact":
        if row["correct"] != row["n"] or row["train_correct"] != row["train_n"]:
            raise AssertionError("Dense and exhaustive validation disagree")
        for cell in range(WIDTH):
            clamps.append(dict(**key, cell=cell, **vars(field.check(cell))))
        row["essential_cells"] = " ".join(
            str(r["cell"]) for r in clamps if r["status"] == "failed"
        )
        row["unknown_clamps"] = sum(r["status"] == "unknown" for r in clamps)
    elif check.status == "failed":
        if (len(check.witness) <= 6) != (row["train_correct"] != row["train_n"]):
            raise AssertionError("First failed prefix and training replay disagree")
    return row, clamps


def run(records, out):
    """Check all records independently with one fixed modulus at a time."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    clamps = []
    for r in records:
        for p in r["moduli"]:
            row, tests = audit(r, p)
            summaries.append(row)
            clamps.extend(tests)
    for name, data, keys in (
        ("audit", summaries, list(summaries[0])),
        (
            "clamps",
            clamps,
            "seed arm modulus task cell status states witness expected actual".split(),
        ),
    ):
        with (out / f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    return summaries
