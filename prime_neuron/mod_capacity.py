"""Exact one-cell, three-mode capacity. See results/01-one-cell-capacity/protocol.md."""

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

BANKS = {"prime": (5, 7, 11), "composite": (6, 9, 10)}
ARMS = (*BANKS, "bias", "independent")
BYTE = np.arange(-128, 128, dtype=np.int32)
NIBBLE = np.arange(-8, 8, dtype=np.int32)
# One shared signed byte triple and three fixed or variable nibbles, or
# three independent triples of signed nibbles. An ID is a search index only.
LAYOUT = {a: (8,) * 3 + (4,) * 3 for a in (*BANKS, "bias")}
LAYOUT["independent"] = (4,) * 9
LIMIT = 999_999
WORDS = tuple(bin(i)[3:] for i in range(2, 256))


def check_model(arm, values, *, bank=None):
    widths = LAYOUT[arm]
    if len(values) != len(widths) or len(values) > LIMIT or sum(widths) != 36:
        raise ValueError("Invalid model size")
    if arm in BANKS and tuple(values[-3:]) != (bank or BANKS[arm]):
        raise ValueError("Invalid fixed bank")
    for i, (v, width) in enumerate(zip(values, widths, strict=True)):
        lo = 0 if arm in BANKS and i >= 3 else -(1 << (width - 1))
        if not isinstance(v, (int, np.integer)) or not lo <= v < lo + (1 << width):
            raise ValueError("Parameter does not fit")
    return len(values)


def catalog():
    """IDs for all 65536 transition tables, including the two constant functions.

    A table stores four two-bit destinations for input 0, then four for 1.
    From either first bit, two four-state machines have <=8 states jointly.
    Refining the output partition at most 6 times distinguishes any unequal
    continuations. Thus equality on lengths 1..7 is exact, including for a
    target with a different empty-word convention.
    """
    codes = np.arange(65536, dtype=np.uint16)
    state = np.zeros((256, len(codes)), dtype=np.uint8)
    for i in range(2, 256):
        shift = (i % 2) * 8 + 2 * state[i // 2]
        state[i] = (codes >> shift) & 3
    signatures = list(map(bytes, np.packbits(state[2:] >= 2, axis=0).T))
    ids = {sig: i for i, sig in enumerate(sorted(set(signatures)))}
    return np.array([ids[s] for s in signatures], np.uint16), ids


def targets(ids, residue=0):
    checks = {
        "parity": lambda w: w.count("1") % 2,
        "first": lambda w: w[0] == "1",
        "last": lambda w: w[-1] == "1",
        "penultimate": lambda w: w[-2:-1] == "1",
        "contains11": lambda w: "11" in w,
        "contains01": lambda w: "01" in w,
        "divisible3": lambda w: int(w, 2) % 3 == 0,
        "ones_mod3": lambda w: w.count("1") % 3 == residue,
        "alternating": lambda w: "00" not in w and "11" not in w,
    }
    # A missing signature is impossible even with unrestricted wiring on the four states.
    return {
        name: ids.get(bytes(np.packbits([f(w) for w in WORDS])))
        for name, f in checks.items()
    }


def column(w, e, modulus=0):
    """Pack all destinations for one symbol. No narrowing before the activation."""
    out = np.zeros(np.broadcast_shapes(w.shape, e.shape), dtype=np.uint16)
    for h in range(4):
        z = w * h + e
        v = (z % modulus) & 3 if modulus else np.clip(z, 0, 3)
        out |= v.astype(np.uint16) << (2 * h)
    return out


def one_slot(lut, values, p=0):
    col = column(values[:, None], values[None, :], p)
    return lut[col[:, :, None] | (col[:, None, :] << 8)]


def pack(a, b, c):
    return (int(a) << 32) | (int(b) << 16) | int(c)


def modular(lut, bank, values=BYTE):
    """One uint64 key for each (w,E0,E1) in signed lexicographic order."""
    keys = np.zeros((len(values),) * 3, dtype=np.uint64)
    for p in bank:
        keys <<= 16
        keys |= one_slot(lut, values, p)
    return keys


def clipped(lut, values=BYTE, biases=NIBBLE):
    """Exhaust all shared triples and 16^3 bias assignments by factoring duplicates.

    With w fixed, two embeddings whose transition columns agree across ALL
    biases are interchangeable. Each resulting embedding pair gives one set
    of functions, any three of which can be selected independently.
    """
    groups = set()
    for w in values:
        rows = column(w, values[:, None] + biases[None, :])
        rows = np.unique(rows, axis=0)
        functions = lut[rows[:, None, :] | (rows[None, :, :] << 8)]
        groups.update(
            frozenset(map(int, f)) for f in functions.reshape(-1, len(biases))
        )
    return groups


def cartesian(groups):
    return np.array(
        sorted({pack(*t) for g in groups for t in product(g, repeat=3)}), np.uint64
    )


def enumerate_arm(arm, lut):
    if arm in BANKS:
        models = modular(lut, BANKS[arm])
        return np.unique(models), models
    if arm == "bias":
        return cartesian(clipped(lut)), None
    if arm == "independent":
        return cartesian([np.unique(one_slot(lut, NIBBLE))]), None
    raise ValueError(arm)


def analyze(keys, nclasses):
    # Lexicographically first and last signatures are all-zero and all-one.
    a, b, c = [(keys >> k).astype(np.uint16) for k in (32, 16, 0)]
    domains = [set(map(int, np.unique(x))) - {0, nclasses - 1} for x in (a, b, c)]
    valid = (a != b) & (b != c) & (c != a)
    for x in (a, b, c):
        valid &= (x > 0) & (x < nclasses - 1)
    return domains, keys[valid]


def unconstrained(domains):
    """Pairwise-distinct triples if each slot can choose weights independently."""
    a, b, c = domains
    return (
        len(a) * len(b) * len(c)
        - len(a & b) * len(c)
        - len(a & c) * len(b)
        - len(b & c) * len(a)
        + 2 * len(a & b & c)
    )


def named_hits(domains, valid, names):
    available = {idx: name for name, idx in names.items() if idx is not None}
    slots = [d & available.keys() for d in domains]
    hits = {}
    for t in product(*slots):
        k = pack(*t)
        i = np.searchsorted(valid, np.uint64(k))
        if i < len(valid) and valid[i] == k:
            hits[tuple(available[x] for x in t)] = k
    return slots, hits


def witness(arm, models, key, lut, *, bank=None):
    """Return an actual legal checkpoint for a named triple."""
    if arm in BANKS:
        index = int(np.argmax(models.ravel() == key))
        if int(models.ravel()[index]) != key:
            raise ValueError("Missing witness")
        return tuple(int(BYTE[i]) for i in np.unravel_index(index, models.shape)) + (
            bank or BANKS[arm]
        )
    goal = [(key >> k) & 65535 for k in (32, 16, 0)]
    if arm == "independent":
        cells = one_slot(lut, NIBBLE)
        if any(not (cells == g).any() for g in goal):
            raise ValueError("Missing witness")
        return tuple(
            int(NIBBLE[i])
            for g in goal
            for i in np.unravel_index(np.argmax(cells == g), cells.shape)
        )
    for w in BYTE:
        col = column(w, BYTE[:, None] + NIBBLE[None, :])
        table = lut[col[:, None, :] | (col[None, :, :] << 8)]
        idx = np.argwhere(
            np.logical_and.reduce([(table == g).any(axis=2) for g in goal])
        )
        if len(idx):
            i, j = idx[0]
            return (int(w), int(BYTE[i]), int(BYTE[j])) + tuple(
                int(NIBBLE[np.argmax(table[i, j] == g)]) for g in goal
            )
    raise ValueError("Missing witness")


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    lut, ids = catalog()
    print(f"{len(ids)} classes including constants")
    summary, membership, variants, witnesses = [], [], [], []
    for arm in ARMS:
        layout = LAYOUT[arm]
        sample = (0, 0, 0) + BANKS[arm] if arm in BANKS else (0,) * len(layout)
        params = check_model(arm, sample)
        keys, models = enumerate_arm(arm, lut)
        domains, valid = analyze(keys, len(ids))
        row = dict(
            arm=arm,
            scalars=params,
            model_bits=sum(layout),
            configurations=2 ** (24 if arm in BANKS else 36),
            all_triples=len(keys),
            slot0=len(domains[0]),
            slot1=len(domains[1]),
            slot2=len(domains[2]),
            union=len(set.union(*domains)),
            distinct_triples=len(valid),
            unshared_ceiling=unconstrained(domains),
            valid_sha256=hashlib.sha256(valid.astype("<u8", copy=False)).hexdigest(),
        )
        summary.append(row)
        for residue in range(3):
            names = targets(ids, residue)
            slots, hits = named_hits(domains, valid, names)
            if residue == 0:
                for name, idx in names.items():
                    membership.append(
                        dict(
                            arm=arm,
                            task=name,
                            possible_any_table=int(idx is not None),
                            slot0=int(idx in slots[0]),
                            slot1=int(idx in slots[1]),
                            slot2=int(idx in slots[2]),
                        )
                    )
            variants.append(
                dict(
                    arm=arm,
                    count_residue=residue,
                    tasks=len(set.union(*slots)),
                    named_triples=len(hits),
                    named_sets=len({frozenset(t) for t in hits}),
                    unshared_ceiling=unconstrained(slots),
                )
            )
            for triple, key in sorted(hits.items()):
                values = witness(arm, models, key, lut)
                check_model(arm, values)
                witnesses.append(
                    dict(
                        arm=arm,
                        count_residue=residue,
                        slot0=triple[0],
                        slot1=triple[1],
                        slot2=triple[2],
                        coefficients=" ".join(map(str, values)),
                    )
                )
        print(arm, row["distinct_triples"], variants[-3], flush=True)
        del models, keys, valid
    for name, rows in (
        ("summary", summary),
        ("tasks", membership),
        ("variants", variants),
        ("witnesses", witnesses),
    ):
        save(folder / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
