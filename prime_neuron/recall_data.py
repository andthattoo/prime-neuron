"""Structured associative recall. Only the last requested value is supervised."""

import numpy as np

K, F, V = 12, 3, 4
BATCH, STEPS = 64, 1500
SEEDS = (42, 43, 44, 45, 46)
N_VALID = 2048
# Every key and field remains in training. Six conjunctions are validation-only.
HELD = tuple((k, (k // 2) % F) for k in range(0, K, 2))
SEEN = tuple((k, f) for k in range(K) for f in range(F) if (k, f) not in HELD)
SPLITS = (
    "standard",
    "held",
    "all_keys",
    "overwrite",
    "first_32",
    "overwrite_32",
    "many_writes",
)


def sample(rng, n, length=8, *, held=False, repeat=0.0, first=False, conflict=False):
    """First occurrence and optional rewrite. Distractors exclude the queried key."""
    if length < 2 or (first and repeat) or not 0 <= repeat <= 1:
        raise ValueError("Invalid recall condition")
    choices = np.asarray(HELD if held else SEEN, dtype=np.uint8)
    q, f = choices[rng.integers(len(choices), size=n)].T
    i = np.arange(n)
    x = rng.integers(V, size=(n, length + 1, 1 + F), dtype=np.uint8)
    x[:, -1] = 0
    x[:, -1, 0] = q
    x[:, -1, 1] = f
    # Uniformly random ordering of the other keys. For long lists fill
    # remaining positions with additional random distractors.
    order = np.argsort(rng.random((n, K - 1)), axis=1)
    if length > K:
        order = np.concatenate(
            (order, rng.integers(K - 1, size=(n, length - K))), axis=1
        )
    order = order[:, : length - 1]
    other = (order + (order >= q[:, None])).astype(np.uint8)
    anchor = np.zeros(n, dtype=int) if first else rng.integers(length, size=n)
    positions = np.arange(length)[None, :]
    x[:, :-1, 0][positions != anchor[:, None]] = other.ravel()
    x[i, anchor, 0] = q
    mask = rng.random(n) < repeat
    j = i[mask]
    alternate = rng.integers(length - 1, size=len(j))
    alternate += alternate >= anchor[j]
    x[j, alternate, 0] = q[j]
    old = np.minimum(anchor[j], alternate)
    last = anchor.copy()
    last[j] = np.maximum(anchor[j], alternate)
    if conflict:
        x[j, old, 1 + f[j]] = (
            x[j, last[j], 1 + f[j]] + rng.integers(1, V, size=len(j))
        ) % V
    y = x[i, last, 1 + f].copy()
    return x, y


def training(seed):
    return sample(np.random.default_rng([seed, 131]), BATCH * STEPS, repeat=0.25)


def many_writes(rng, n):
    choices = np.asarray(SEEN, dtype=np.uint8)
    q, f = choices[rng.integers(len(choices), size=n)].T
    others = np.argsort(rng.random((n, K - 1)), axis=1)[:, :3]
    keys = np.column_stack([q, others + (others >= q[:, None])])
    x = np.zeros((n, 9, 1 + F), dtype=np.uint8)
    first = rng.integers(V, size=(n, 4, F), dtype=np.uint8)
    second = (first + rng.integers(1, V, size=first.shape, dtype=np.uint8)) % V
    x[:, :8, 0] = np.tile(keys, (1, 2))
    x[:, :8, 1:] = np.concatenate([first, second], axis=1)
    x[:, :8] = x[np.arange(n)[:, None], np.argsort(rng.random((n, 8)), axis=1)]
    x[:, -1, 0] = q
    x[:, -1, 1] = f
    last = 7 - (x[:, 7::-1, 0] == q[:, None]).argmax(axis=1)
    return x, x[np.arange(n), last, f + 1].copy()


def validation(seed):
    configs = (
        dict(),
        dict(held=True),
        dict(length=12),
        dict(repeat=1.0, conflict=True),
        dict(length=32, first=True),
        dict(length=32, repeat=1.0, conflict=True),
    )
    data = {
        name: sample(np.random.default_rng([seed, 132, i]), N_VALID, **kwargs)
        for i, (name, kwargs) in enumerate(zip(SPLITS[:-1], configs, strict=True))
    }
    data["many_writes"] = many_writes(np.random.default_rng([seed, 133]), N_VALID)
    return data
