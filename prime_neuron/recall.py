"""Last-event snapshots. Learn a writer, two-bit event and payload neuron."""

import ctypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .delayed import BANK
from .wide_count import SHIFT
from .recall_data import K, F, V, BATCH, STEPS

N = 32
UNIT = K + 2
Q = K * F
CHALLENGERS = 16
WINDOW = 16 * BATCH
BASE = N * UNIT + len(BANK) + 1
# One row per query or a pair of dictionaries plus a direction bit.
MAX_STORED = BASE + Q * 7
if MAX_STORED >= 1_000_000:
    raise ValueError("Exceeded parameter limit")


def random_cells(rng, n=N):
    p = rng.integers(16, size=(n, UNIT), dtype=np.int16)
    p[:, 0] = rng.integers(F + 1, size=n)
    p[:, 1] = rng.integers(len(BANK), size=n)
    return p


def codebook(p):
    """Compute each cell's two-bit output for each possible input symbol."""
    prime = np.asarray(BANK, dtype=np.int64)[p[:, 1], None]
    return ((((p[:, 2:].astype(np.int64) + 1) << SHIFT) % prime) & 3).astype(np.uint8)


def emit(x, p):
    z = x[:, :-1, p[:, 0]]
    return codebook(p)[np.arange(len(p)), z]


@cache
def native():
    src = Path(__file__).resolve().parents[1] / "tools/recall_counts.cpp"
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "recall.so"
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).recall_counts
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 3 + [ctypes.c_void_p]
    fn.restype = None
    return fn


def counts(x, y, p):
    """Count all candidate routes in parallel without using intermediate labels."""
    n = len(p)
    if (
        n > 64
        or x.dtype != np.uint8
        or y.dtype != np.uint8
        or x.ndim != 3
        or x.shape[2] != 4
        or y.shape != (len(x),)
    ):
        raise ValueError("Invalid training inputs")
    if np.any(x[:, -1, 0] >= K) or np.any(x[:, -1, 1] >= F) or np.any(y >= V):
        raise ValueError("Invalid query or label")
    q = x[:, -1, 0] * F + x[:, -1, 1]
    # Grouping by the query makes the count histogram fit in cache.
    perm = q.argsort()
    h = np.ascontiguousarray(emit(x, p)[perm])
    q = np.ascontiguousarray(q[perm])
    labels = np.ascontiguousarray(y[perm])
    out = np.zeros((Q, n * 4, n, V, V), np.int32)
    native()(
        h.ctypes.data, q.ctypes.data, labels.ctypes.data, *h.shape, out.ctypes.data
    )
    return out


def scores(hist):
    # Best 4-way decoder by empirical accuracy. Never use a cell as its
    # own payload source in the independent per-query fits.
    correct = hist.max(-1).sum(-1, dtype=np.int32)
    idx = np.arange(correct.shape[1])
    correct[:, idx, idx // 4] = -1
    return correct


def improve(x, y, p, rng):
    """One local replacement tournament scored by refitting free query routes."""
    i = int(rng.integers(N))
    alt = random_cells(rng, CHALLENGERS)
    # Half of challengers edit a single existing scalar. The other half can
    # replace the role, prime and complete embedding of one cell together.
    n = CHALLENGERS // 2
    cols = rng.integers(UNIT, size=n)
    local = np.broadcast_to(p[i], (n, UNIT)).copy()
    local[np.arange(n), cols] = alt[np.arange(n), cols]
    alt[:n] = local
    pool = np.vstack([p, alt])
    correct = scores(counts(x, y, pool))
    # For each possible replacement, compute the best address that remains.
    # A proposal may be either a writer or a reader, never two alternatives
    # installed simultaneously. Existing routes may retune.
    stay = np.delete(np.arange(N), i)
    candidates = np.r_[i, N : len(pool)]
    existing = correct.reshape(Q, len(pool), 4, len(pool))[:, stay, :, :][
        :, :, :, stay
    ].max((1, 2, 3))
    writer = correct.reshape(Q, len(pool), 4, len(pool))[:, candidates, :, :][
        :, :, :, stay
    ].max((2, 3))
    reader = correct.reshape(Q, len(pool), 4, len(pool))[:, stay, :, :][
        :, :, :, candidates
    ].max((1, 2))
    hits = np.maximum(np.maximum(writer, reader), existing[:, None]).sum(0)
    win = int(hits.argmax())
    if win:
        p[i] = pool[candidates[win]]
    return i, win, int(hits[0]), int(hits[win])


@dataclass
class Router:
    cells: np.ndarray
    address: np.ndarray
    read: np.ndarray
    style: str

    def __post_init__(self):
        shape = {"free": (Q, Q), "shared": (K, F), "reverse": (F, K)}
        a, r = shape[self.style]
        if (
            self.cells.shape != (N, UNIT)
            or self.address.shape != (a, 2)
            or self.read.shape != (r, 5)
        ):
            raise ValueError("Bad model dimensions")
        if self.stored > MAX_STORED or self.stored >= 1_000_000:
            raise ValueError("Bad parameter count")
        if (
            np.any(self.cells < 0)
            or np.any(self.cells[:, 0] > F)
            or np.any(self.cells[:, 1] >= len(BANK))
            or np.any(self.cells[:, 2:] >= 16)
            or np.any(self.address < 0)
            or np.any(self.address[:, 0] >= N)
            or np.any(self.address[:, 1] >= 4)
            or np.any(self.read < 0)
            or np.any(self.read[:, 0] >= N)
            or np.any(self.read[:, 1:] >= V)
        ):
            raise ValueError("Invalid model values")

    @property
    def stored(self):
        return (
            self.cells.size
            + len(BANK)
            + 1
            + self.address.size
            + self.read.size
            + int(self.style != "free")
        )

    def routes(self, key, field):
        if self.style == "free":
            a = r = key * F + field
        elif self.style == "shared":
            a, r = key, field
        else:
            a, r = field, key
        return self.address[a, 0], self.address[a, 1], self.read[r, 0], self.read[r, 1:]

    def save(self, path):
        np.savez_compressed(
            path,
            cells=self.cells,
            address=self.address,
            read=self.read,
            style=self.style,
        )

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z["cells"], z["address"], z["read"], str(z["style"]))


def fit_free(p, hist):
    correct = scores(hist)
    a, r = np.divmod(correct.reshape(Q, -1).argmax(1), N)
    decoder = hist[np.arange(Q), a, r].argmax(-1)
    return Router(
        p.copy(), np.stack(divmod(a, 4), axis=1), np.column_stack([r, decoder]), "free"
    )


def fit_tied(p, hist, reverse=False):
    """Fit either assignment of the two query components to the two lookups."""
    correct = scores(hist).max(-1).reshape(K, F, N * 4)
    if reverse:
        correct = correct.swapaxes(0, 1)
    a = correct.sum(1).argmax(1)
    q = np.arange(Q).reshape(K, F)
    if reverse:
        q = q.T
    pooled = hist[q, a[:, None]].sum(0)
    hits = pooled.max(-1).sum(-1)
    # All combinations, even the held-out ones, must dereference another cell.
    hits[:, np.unique(a // 4)] = -1
    r = hits.argmax(1)
    decoder = pooled[np.arange(len(r)), r].argmax(-1)
    model = Router(
        p.copy(),
        np.stack(divmod(a, 4), axis=1),
        np.column_stack([r, decoder]),
        "reverse" if reverse else "shared",
    )
    return int(hits.max(1).sum()), model


def fit_both(p, hist):
    direct = fit_tied(p, hist)
    reverse = fit_tied(p, hist, True)
    choice = max((direct, reverse), key=lambda item: item[0])
    return fit_free(p, hist), choice[1], (direct[0], reverse[0])


def predict(model, x, intervention="normal"):
    """Read one packed uint64 snapshot and extract a single two-bit cell."""
    p = model.cells
    codes = codebook(p)
    batch = np.arange(len(x))
    j, e, r, decoder = model.routes(x[:, -1, 0], x[:, -1, 1])
    if intervention == "event":
        e = (e + 1) % 4
    elif intervention == "writer":
        j = (j + 1) % N
    elif intervention == "payload":
        r = (r + 1) % N
    elif intervention not in ("normal", "mute", "latest", "oldest"):
        raise ValueError("Unknown intervention")
    history = np.zeros((len(x), N, 4), np.uint64)
    shifts = np.arange(N, dtype=np.uint64) * 2
    times = range(x.shape[1] - 1)
    if intervention == "oldest":
        times = reversed(times)
    for t in times:
        current = codes[np.arange(N), x[:, t, p[:, 0]]]
        packed = (current.astype(np.uint64) << shifts).sum(1, dtype=np.uint64)
        history[batch[:, None], np.arange(N), current] = packed[:, None]
    payload = history[batch, j, e]
    if intervention == "mute":
        payload.fill(0)
    if intervention == "latest":
        payload = packed
    state = (payload >> (2 * r.astype(np.uint64))) & 3
    return decoder[batch, state]


def fit_stream(seed, x, y, callback=None):
    rng = np.random.default_rng([seed, 201])
    p = random_cells(rng)
    initial = p.copy()
    trace = []
    for start in range(0, len(x), WINDOW):
        stop = min(start + WINDOW, len(x))
        i, choice, before, after = improve(x[start:stop], y[start:stop], p, rng)
        trace.append(
            dict(
                seed=seed,
                examples=stop,
                cell=i,
                choice=choice,
                before=before,
                after=after,
            )
        )
        if callback and stop in (
            16 * BATCH,
            64 * BATCH,
            256 * BATCH,
            1024 * BATCH,
            STEPS * BATCH,
        ):
            callback(p, stop)
    return initial, p, trace
