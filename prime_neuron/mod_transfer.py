"""Post-fit transfer to other moduli on every length-12 letter/digit pattern.

Visits use a prefix tree. A prefix of length k represents 2**(12-k) equally
weighted complete strings. The symbols 0 and 1 below mean letter and digit.
Lookup through the saved code map preserves the training permutation.
"""

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

PRIMES = (5, 7, 11, 13, 17)
LENGTH = 12
N = 1 << LENGTH
MASK_ONLY = -1  # z & 3, mathematically equivalent to modulus 4
RNN = 0
WIDTH = 10


def _fields(arm):
    if arm == "independent":
        return PRIMES
    if arm == "rnn":
        return (RNN,)
    return (*range(4, 20), MASK_ONLY)


def _trace(record, p):
    """Return metrics and depth-indexed (states, pulses) for matched histories."""
    codes = np.asarray(record["codes"], dtype=np.int32)
    if (
        codes.shape != (36,)
        or set(codes) != {0, 1}
        or np.any(codes[:26] != codes[0])
        or np.any(codes[26:] != codes[26])
    ):
        raise ValueError("Pattern reduction requires separate letter and digit codes")
    w = np.asarray(record["W"], dtype=np.int32)
    e = np.asarray(record["E"], dtype=np.int32)[:, codes[[0, 26]]].T
    v = np.asarray(record["v"], dtype=np.int32)
    if w.shape != (WIDTH, WIDTH) or e.shape != (2, WIDTH) or v.shape != (WIDTH,):
        raise ValueError("Expected ten recurrent neurons and one output")
    state = np.zeros((1, WIDTH), dtype=np.int32)
    error = np.zeros(1, dtype=np.int32)
    wrong = np.zeros(1, dtype=bool)
    misses = wraps = changed = 0
    trace = []
    for depth in range(1, LENGTH + 1):
        # Each old state has two children, letter first then digit.
        z = ((state @ w.T)[:, None, :] + e).reshape(-1, WIDTH)
        copies = N // len(z)
        if p == RNN:
            state = z.clip(0, 3)
        elif p == MASK_ONLY:
            state = z & 3
        else:
            state = (z % p) & 3
            wraps += copies * np.count_nonzero((z < 0) | (z >= p))
            # Local counterfactual, retaining the original previous state.
            changed += copies * np.count_nonzero(state != (z & 3))
        pulse = state @ v + int(record["bias"]) >= 0
        # Parent digit plus current letter gives binary suffix 10.
        expected = (np.arange(len(pulse)) & 3) == 2
        error = error.repeat(2) + pulse - expected
        wrong = wrong.repeat(2) | (pulse != expected)
        misses += copies * np.count_nonzero(pulse != expected)
        trace.append((state, pulse))
    visits = N * LENGTH
    return dict(
        accuracy=float(np.mean(error == 0)),
        step_accuracy=1 - misses / visits,
        trajectory_accuracy=float(np.mean(~wrong)),
        wrap_fraction=wraps / (visits * WIDTH) if p > 0 else "",
        projection_changed=changed / (visits * WIDTH) if p > 0 else "",
    ), trace


def _difference(first, second):
    """Compare two fields of the same model under identical input histories."""
    states = cells = pulses = 0
    different = np.zeros(1, dtype=bool)
    for (h, a), (g, b) in zip(first, second, strict=True):
        copies = N // len(a)
        cells += copies * np.count_nonzero(h != g)
        states += copies * np.count_nonzero(np.any(h != g, axis=1))
        pulses += copies * np.count_nonzero(a != b)
        different = different.repeat(2) | (a != b)
    visits = N * LENGTH
    return dict(
        state_fraction=states / visits,
        cell_fraction=cells / (visits * WIDTH),
        pulse_fraction=pulses / visits,
        pulse_sequences_changed=float(np.mean(different)),
    )


def _save(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(records, out):
    """Write per-network scores, a pooled transfer matrix and trained-field pairs."""
    scores, differences = [], []
    matrix = defaultdict(list)
    for r in records:
        fields = tuple(r["moduli"])
        name = dict(arm=r["arm"], seed=r["seed"])
        traces = {}
        for p in _fields(r["arm"]):
            metrics, trace = _trace(r, p)
            scores.append(
                dict(
                    **name,
                    trained=" ".join(map(str, fields)),
                    modulus=p,
                    seen=int(p in fields),
                    **metrics,
                )
            )
            if p in fields:
                traces[p] = trace
            if r["arm"] == "independent":
                (train_p,) = fields
                matrix[train_p, p].append(metrics)
        for p, q in combinations(fields, 2):
            differences.append(
                dict(**name, p=p, q=q, **_difference(traces[p], traces[q]))
            )
    pooled = [
        dict(
            trained=p,
            modulus=q,
            seeds=len(group),
            accuracy=mean(x["accuracy"] for x in group),
            step_accuracy=mean(x["step_accuracy"] for x in group),
        )
        for (p, q), group in sorted(matrix.items())
    ]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _save(out / "transfer.csv", scores)
    _save(out / "independent_matrix.csv", pooled)
    _save(out / "field_differences.csv", differences)
