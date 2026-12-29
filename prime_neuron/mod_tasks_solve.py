"""Fit a shared signed-byte recurrence from binary whole-string labels.

Cell zero always reads one after the first update. A dynamic cell uses its own
state and cell zero. Its readout must separate the labels in one or more fields
and be constant on the remaining fields. Find disjoint covers with up to three
dynamic cells and one output threshold. Only training labels enter the search.
"""

import argparse
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np

from .common import write_csv
from .mod_tasks_direct import LABELS, PRIMES, WORDS, storage

BYTES = np.arange(-128, 128, dtype=np.int16)
MAGNITUDES = (1, 2, 3)
FULL = (1 << len(PRIMES)) - 1
MAX_DYNAMIC = 3


def trajectories(a, b, w, d, moduli):
    """One array per prefix. Four coefficients can be arrays of candidate rows."""
    h = [None, None, (a % moduli) & 3, (b % moduli) & 3]
    for k in range(4, len(WORDS) + 2):
        z = h[k // 2] * w + d + (b if k % 2 else a)
        h.append((z % moduli) & 3)
    return h[2:]


@lru_cache(maxsize=25)
def residues(p, labels):
    """All local residues, marked increasing (+1), decreasing (-1), flat (2) or unusable (0)."""
    if len(labels) != len(WORDS) or set(labels) != {0, 1}:
        raise ValueError("Expected nonconstant binary training labels")
    a, b, w, d = np.indices((p,) * 4, dtype=np.int16)
    hi = [np.full(a.shape, -1, np.int16) for _ in range(2)]
    lo = [np.full(a.shape, 4, np.int16) for _ in range(2)]
    for y, h in zip(labels, trajectories(a, b, w, d, p), strict=True):
        np.minimum(lo[y], h, out=lo[y])
        np.maximum(hi[y], h, out=hi[y])
    result = np.zeros(a.shape, np.int8)
    result[hi[0] < lo[1]] = 1
    result[hi[1] < lo[0]] = -1
    result[np.minimum(*lo) == np.maximum(*hi)] = 2
    result.flags.writeable = False
    return result


def candidates(tables):
    """Reject partial signed-byte assignments as soon as one field is impossible."""
    a, b = np.indices((256, 256), dtype=np.int16).reshape(2, -1) - 128
    good = np.ones(len(a), bool)
    for p, r in zip(PRIMES, tables, strict=True):
        good &= r.any(axis=(2, 3))[a % p, b % p]
    a, b = a[good], b[good]
    pairs = len(a)
    w = np.tile(BYTES, pairs)
    a, b = np.repeat(a, 256), np.repeat(b, 256)
    valid = np.ones(len(w), bool)
    dynamic = np.zeros(len(w), bool)
    for p, r in zip(PRIMES, tables, strict=True):
        key = a % p, b % p, w % p
        valid &= r.any(axis=3)[key]
        dynamic |= (np.abs(r) == 1).any(axis=3)[key]
    keep = valid & dynamic
    a, b, w = a[keep], b[keep], w[keep]
    chunks = []
    for start in range(0, len(a), 2048):
        sl = slice(start, start + 2048)
        shape = len(a[sl]), len(BYTES)
        pos = np.ones(shape, bool)
        neg = np.ones(shape, bool)
        masks = np.zeros(shape, np.int8)
        for t, (p, r) in enumerate(zip(PRIMES, tables, strict=True)):
            possible = r[a[sl] % p, b[sl] % p, w[sl] % p]
            signs = possible[:, BYTES % p]
            pos &= signs > 0
            neg &= (signs < 0) | (signs == 2)
            masks |= (np.abs(signs) == 1).astype(np.int8) << t
        i, j = np.where((pos | neg) & (masks != 0))
        if len(i):
            chunks.append(
                np.column_stack(
                    (
                        a[sl][i],
                        b[sl][i],
                        w[sl][i],
                        BYTES[j],
                        np.where(pos[i, j], 1, -1),
                        masks[i, j],
                    )
                )
            )
    options = np.vstack(chunks) if chunks else np.empty((0, 6), dtype=int)
    info = dict(input_pairs=pairs, triples=len(w), rows=len(options))
    return options, info


def groups(options, labels):
    """Compute the negative maximum and positive minimum per task for each signed feature."""
    if not len(options):
        return {}
    a, b, w, d, s, masks = options.T
    args = [x[:, None] for x in (a, b, w, d)]
    y = np.array(labels, dtype=bool).T
    low = np.full((len(a), len(PRIMES)), -4, dtype=int)
    high = np.full_like(low, 4)
    for label, h in zip(y, trajectories(*args, np.array(PRIMES)), strict=True):
        contribution = h * s[:, None]
        low[:, ~label] = np.maximum(low[:, ~label], contribution[:, ~label])
        high[:, label] = np.minimum(high[:, label], contribution[:, label])
    buckets = {}
    for mask in sorted(set(map(int, masks))):
        rows = []
        for i in np.flatnonzero(masks == mask):
            for mag in MAGNITUDES:
                coeffs = tuple(map(int, (*options[i, :4], s[i] * mag)))
                rows.append((coeffs, low[i] * mag, high[i] * mag))
        buckets[mask] = rows
    return buckets


def cover(buckets):
    """First feasible common threshold, in increasing order of cell count.

    Within each field only one feature varies, so extrema add exactly.
    The remaining features can still shift the score by a constant.
    """
    checked = 0
    for n in range(1, MAX_DYNAMIC + 1):
        for masks in combinations(sorted(buckets), n):
            if (
                sum(m.bit_count() for m in masks) != len(PRIMES)
                or int(np.bitwise_or.reduce(masks)) != FULL
            ):
                continue
            for group in product(*(buckets[m] for m in masks)):
                checked += 1
                coeffs, low, high = zip(*group, strict=True)
                ceiling = int(sum(low).max())
                floor = int(sum(high).min())
                bias = -ceiling - 1
                if floor > ceiling and -128 <= bias <= 127:
                    return (coeffs, bias, masks), checked
    return None, checked


def build(solution):
    coeffs, bias, masks = solution
    W = np.zeros((10, 10), int)
    E = np.zeros((10, 2), int)
    v = np.zeros(10, int)
    E[0] = 1
    for j, (a, b, w, d, scale) in enumerate(coeffs, 1):
        E[j] = (a, b)
        W[j, j] = w
        W[j, 0] = d
        v[j] = scale
    rec = dict(
        arm="structured",
        seed=0,
        moduli=list(PRIMES),
        W=W.tolist(),
        E=E.tolist(),
        v=v.tolist(),
        bias=bias,
    )
    storage(rec)
    return rec


def solve(labels):
    tables = tuple(residues(p, ys) for p, ys in zip(PRIMES, labels, strict=True))
    options, info = candidates(tables)
    solution, checked = cover(groups(options, labels))
    info.update(heads_tried=checked, solved=int(solution is not None), roles="")
    if solution is None:
        return None, info
    info["roles"] = " ".join(
        str(next(i for i, m in enumerate(solution[2], 1) if m & (1 << t)))
        for t in range(5)
    )
    return build(solution), info


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    attempts, models = [], []
    # Primary assignment comes first. Keep the other 119 fits separate.
    for i, order in enumerate(permutations(PRIMES)):
        model, info = solve(tuple(LABELS[t] for t in order))
        attempts.append(dict(id=i, assignment=" ".join(map(str, order)), **info))
        if model is not None:
            models.append(dict(id=i, assignment=order, network=model))
        if i == 0:
            if model is None:
                raise ValueError("No primary fit in this constrained family")
            (out / "models.json").write_text(json.dumps([model], indent=2) + "\n")
            print("Primary", info, model, flush=True)
    write_csv(out / "search.csv", attempts)
    (out / "assignments.json").write_text(
        json.dumps(models, separators=(",", ":")) + "\n"
    )
    print("Training fits", len(models), "of", len(attempts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
