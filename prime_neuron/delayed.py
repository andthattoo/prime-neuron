"""Three synchronous two-bit cells, a shared counter head and post-fit audits."""

from collections import deque
from dataclasses import dataclass
from itertools import count, islice, permutations

import numpy as np

from .common import ALPHABET
from .routed_count import _prime
from .wide_count import SHIFT, update

ARMS = ("independent", "firing", "state", "weighted", "dense")
BANK = tuple(islice(filter(_prime, count(5, 4)), 256))
SEEDS = range(42, 54)


def target(text):
    return sum(x.isdigit() and y.isalpha() for x, y in zip(text, text[3:]))


def training(seed):
    """Opaque character IDs and final totals. No labels on internal positions."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ALPHABET))
    alphabet = np.array(list(ALPHABET))[perm]
    pools = [np.flatnonzero(perm < 26), np.flatnonzero(perm >= 26)]

    def sample(pattern):
        return tuple(int(rng.choice(pools[x])) for x in pattern)

    def label(ids):
        return target("".join(alphabet[list(ids)]))

    # Identify substitutable IDs by changing one character in a whole string.
    # Probe positions and contexts are random. Keep all probes for the fit.
    observations = []
    for _ in range(32):
        n = int(rng.integers(5, 13))
        w = sample(rng.integers(2, size=n))
        pos = int(rng.integers(n))
        probes = [w[:pos] + (i,) + w[pos + 1 :] for i in range(len(perm))]
        labels = [label(ids) for ids in probes]
        observations.extend(zip(probes, labels))
        if len(set(labels)) == 2:
            break
    else:
        raise ValueError("No distinguishing substitution")
    # Group zero is the one containing opaque ID zero.
    groups = tuple(int(y != labels[0]) for y in labels)
    for n in range(5, 13):
        for k in rng.choice(2**n, size=16, replace=False):
            ids = sample(map(int, format(k, f"0{n}b")))
            observations.append((ids, label(ids)))

    data = {}
    for ids, y in observations:
        word = "".join(str(groups[i]) for i in ids)
        if data.setdefault(word, y) != y:
            raise ValueError("Inconsistent grouping")
    # Only evaluation needs the inverse permutation.
    codes = tuple(groups[i] for i in np.argsort(perm))
    return (
        list(data.items()),
        codes,
        len(observations),
        sum(len(w) for w, _ in observations),
    )


def affine(w, h, x):
    return sum(a * v for a, v in zip(w[:3], h)) + w[3] * x + w[4]


@dataclass(frozen=True)
class Model:
    arm: str
    codes: tuple
    cells: tuple
    head: tuple

    @property
    def stored(self):
        # Include even disabled coefficient slots and the frozen constants.
        return (
            len(self.codes)
            + sum(map(len, self.cells))
            + len(self.head)
            + (0 if self.arm == "dense" else len(BANK) + 1)
        )

    def __post_init__(self):
        if self.arm not in ARMS or len(self.cells) != 3 or len(self.codes) != 36:
            raise ValueError("Invalid dimensions")
        if self.stored > 999_999 or self.stored != (56 if self.arm == "dense" else 316):
            raise ValueError("Stored parameter mismatch")
        if (
            set(self.codes) != {0, 1}
            or len(self.head) != 5
            or max(map(abs, self.head)) > 8
        ):
            raise ValueError("Invalid character codes or head")
        for w in self.cells:
            if self.arm == "dense":
                if len(w) != 5 or max(map(abs, w)) > 3:
                    raise ValueError("Invalid dense cell")
            elif len(w) != 6 or not (
                all(0 <= x < 256 for x in w[:3])
                and all(0 <= x < 16 for x in w[3:5])
                and abs(w[5]) <= 3
            ):
                raise ValueError("Invalid modular cell")

    def broadcasts(self, h):
        if self.arm == "weighted":
            return tuple(w[5] * v for v, w in zip(h, self.cells))
        if self.arm == "firing":
            return tuple(int(v == 2) for v in h)
        return h if self.arm == "state" else (0, 0, 0)

    def step(self, h, x, *, mute=None, clamp=None):
        """Mute outgoing connections only. Clamp instead silences a whole unit."""
        msgs = self.broadcasts(h)
        new = []
        for i, w in enumerate(self.cells):
            if i == clamp:
                y = 0
            elif self.arm == "dense":
                local = tuple(0 if j == mute and j != i else v for j, v in enumerate(h))
                y = max(0, min(3, affine(w, local, x)))
            else:
                field = sum(msgs) - (
                    msgs[mute] if mute is not None and mute != i else 0
                )
                route = (w[0] * h[i] + w[1] + w[2] * field) % 256
                y = update(w[3 + x], BANK[route], SHIFT)
            new.append(y)
        return tuple(new), int(affine(self.head, h, x) >= 0)

    def predict(self, word):
        h = (0, 0, 0)
        total = 0
        for bit in word:
            h, fire = self.step(h, int(bit))
            total += fire
        return total


def audit(model):
    """Compare every reachable state with the reference, even after first error."""
    queue = deque([((0, 0, 0), 0, "")])
    seen = {}
    witness = None
    # Symbols with identical code and reference class have identical edges.
    edges = {}
    for symbol, code in zip(ALPHABET, model.codes, strict=True):
        edges.setdefault((code, int(symbol.isdigit())), symbol)
    while queue:
        h, mask, prefix = queue.popleft()
        if (h, mask) in seen:
            continue
        seen[h, mask] = prefix
        for (code, bit), symbol in edges.items():
            nxt, fire = model.step(h, code)
            if witness is None and fire != ((mask >> 2) & (1 - bit)):
                witness = prefix + symbol
            queue.append((nxt, (2 * mask + bit) % 8, prefix + symbol))
    return seen, witness


def decodes(seen, units, subsets=(1, 2, 4)):
    """Return subsets whose XOR is fixed given these cells, across all prefixes."""
    groups = {}
    for h, mask in seen:
        groups.setdefault(tuple(h[i] for i in units), set()).add(mask)
    return [
        "".join(str(k + 1) for k in range(3) if subset & (1 << k))
        for subset in subsets
        if all(
            len({(v & subset).bit_count() % 2 for v in masks}) == 1
            for masks in groups.values()
        )
    ]


def change(model, **intervention):
    """Shortest output change relative to the original, even on imperfect fits."""
    start = (0, 0, 0)
    queue = deque([(start, start, "")])
    visited = set()
    letters = [ALPHABET[model.codes.index(x)] for x in (0, 1)]
    while queue:
        h, g, prefix = queue.popleft()
        if (h, g) in visited:
            continue
        visited.add((h, g))
        for x, symbol in enumerate(letters):
            nxt, fire = model.step(h, x)
            alt, other = model.step(g, x, **intervention)
            if fire != other:
                return prefix + symbol
            queue.append((nxt, alt, prefix + symbol))
    return None


def warm_states(model, seen):
    """All prefixes of length >=3 are arbitrary reachable prefixes plus 3 tokens."""
    states = set(seen)
    inputs = {(x, int(c.isdigit())) for c, x in zip(ALPHABET, model.codes)}
    for _ in range(3):
        states = {
            (model.step(h, x)[0], (2 * mask + bit) % 8)
            for h, mask in states
            for x, bit in inputs
        }
    return states


def inspect(model):
    seen, witness = audit(model)
    warm = warm_states(model, seen)
    rows = []
    for i in range(3):
        rest = [j for j in range(3) if j != i]
        rows.append(
            dict(
                cell=i,
                values="".join(map(str, sorted({h[i] for h, _ in seen}))),
                lags="".join(decodes(seen, [i])),
                warm_lags="".join(decodes(warm, [i])),
                xor="|".join(decodes(seen, [i], (3, 5, 6, 7))),
                lags_without="".join(decodes(seen, rest)),
                mute_change=change(model, mute=i),
                clamp_change=change(model, clamp=i),
            )
        )

    def matching(key):
        return any(
            all(k in row[key] for k, row in zip(order, rows))
            for order in permutations("123")
        )

    field = [((sum(model.broadcasts(h)),), mask) for h, mask in seen]
    parity = [((value[0] % 2,), mask) for value, mask in field]
    return dict(
        states=len({h for h, _ in seen}),
        pairs=len(seen),
        certified=witness is None,
        counterexample=witness,
        distinct_lags=matching("lags"),
        warm_distinct_lags=matching("warm_lags"),
        field_lags="".join(decodes(field, [0])),
        parity_lags="".join(decodes(parity, [0])),
        joint_lags="".join(decodes(seen, range(3))),
    ), rows
