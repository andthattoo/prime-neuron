"""Shared alphabet, validation stream and metrics for the four studies."""

import csv
import string

import numpy as np

ALPHABET = string.ascii_lowercase + string.digits
VOCAB = len(ALPHABET)
SEEDS = (42, 43, 44)
SEED = SEEDS[0]
MAX_LENGTH = 8


def transition_targets(ids):
    return ((ids[:, :-1] >= 26) & (ids[:, 1:] < 26)).sum(axis=1)


def validation_batches(seen, *, target_fn):
    rng = np.random.default_rng(SEED + 1)
    for length in (8, 16, 64, 128, 1024, 4096):
        ids = rng.integers(VOCAB, size=(4096, length), dtype=np.uint8)
        if length == MAX_LENGTH:
            ids = ids[[row.tobytes() not in seen for row in ids]]
        yield ids, target_fn(ids)


def score(pred, y):
    finite = np.isfinite(pred)
    error = np.abs(pred - y)
    return dict(
        n=len(y),
        correct=int((np.rint(pred) == y).sum()),
        nonfinite=int((~finite).sum()),
        mae=float(error.mean()) if finite.all() else None,
        max_error=float(error.max()) if finite.all() else None,
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
