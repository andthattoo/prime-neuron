"""Count the third, seventh, ... letters in each run with two recurrent bits."""

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from itertools import count, islice
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import common as task
from . import routed_count as rc
from . import wide_count as wc
from .common import write_csv

ARMS = ("small", "large", "neural")
BUDGETS = (48, 96, 192, 384, 768)
TRAIN_SEEDS = range(42, 72)
CONFIGS = 1 << 16


def targets(ids):
    """Independent task labels. A digit ends the current letter run."""
    run = np.zeros(len(ids), np.int64)
    total = np.zeros_like(run)
    for token in ids.T:
        run = (run + 1) * (token < 26)
        total += run % 4 == 3
    return total


def banks():
    # Match the low two bits of the moduli in both arms.
    small = tuple(islice(filter(rc._prime, count(5, 4)), wc.K))
    return dict(small=small, large=wc.prime_bank(10**12), neural=())


def weights(index):
    """Eight signed two-bit scalars grouped as two rows of (u,v,x,bias)."""
    return tuple(((index >> shift) & 3) - 2 for shift in range(14, -1, -2))


def step(h, token_code, params, bank):
    if bank is None:
        u, v, x = h >> 1, h & 1, token_code - 8
        a, b, c, d, e, f, g, j = params
        return 2 * (a * u + b * v + c * x + d >= 0) + (e * u + f * v + g * x + j >= 0)
    a, b = params
    return wc.update(token_code, bank[(a * h + b) % wc.K])


@dataclass(frozen=True)
class Model:
    arm: str
    index: int
    codes: tuple[int, ...]
    bank: tuple[int, ...]

    def __post_init__(self):
        if self.arm not in ARMS or not 0 <= self.index < CONFIGS:
            raise ValueError("Invalid arm or configuration")
        if len(self.bank) != (0 if self.arm == "neural" else wc.K):
            raise ValueError("Unexpected fixed storage")
        if len(self.codes) != task.VOCAB or any(c not in range(16) for c in self.codes):
            raise ValueError("Need one four-bit code per symbol")
        if self.stored > 999_999 or self.stored != (
            44 if self.arm == "neural" else 295
        ):
            raise ValueError("Parameter accounting mismatch")

    @property
    def params(self):
        return weights(self.index) if self.arm == "neural" else divmod(self.index, wc.K)

    @property
    def stored(self):
        return (
            len(self.params) + len(self.codes) + len(self.bank) + int(bool(self.bank))
        )

    def predict(self, ids):
        codes = np.asarray(self.codes, np.int64)
        bank = np.asarray(self.bank) if self.bank else None
        params = self.params
        h = np.zeros(len(ids), np.int64)
        total = np.zeros_like(h)
        for token in ids.T:
            h = step(h, codes[token], params, bank)
            total += h == 2
        return total


def signatures(bank):
    """One training-only byte per candidate cell and input code, two bits per h."""
    idx = np.arange(CONFIGS)[:, None]
    params = weights(idx) if not bank else divmod(idx, wc.K)
    moduli = np.asarray(bank) if bank else None
    codes = np.arange(16)
    table = np.zeros((CONFIGS, 16), np.uint8)
    for h in range(4):
        table |= (step(h, codes, params, moduli) << (2 * h)).astype(np.uint8)
    return table


def inventory(table):
    """Multiplicity and first packed (cell,code0,code1) for each response pair."""
    ways = np.zeros(CONFIGS, np.int64)
    first = np.full(CONFIGS, 1 << 24, np.int64)
    # Chunk candidate cells. These are solver work buffers, never model tensors.
    for start in range(0, CONFIGS, 1024):
        t = table[start : start + 1024].astype(np.int64)
        pairs = ((t[:, :, None] << 8) | t[:, None, :]).ravel()
        ways += np.bincount(pairs, minlength=CONFIGS)
        np.minimum.at(first, pairs, (start << 8) + np.arange(len(pairs)))
    return ways, first


def training(seed, n):
    # Same stream as the previous counter. Keep the length mix fixed.
    data, perm = rc.batches(seed, True)
    blind = []
    for ids, _ in data:
        x = ids[: n * len(ids) // 768]
        blind.append((perm[x], targets(x)))
    return blind, perm


def ranking(data):
    """Rank opaque IDs by association with final totals, centering within length."""
    scores = np.zeros(task.VOCAB)
    for ids, y in data:
        scores += np.bincount(
            ids.ravel(),
            weights=np.repeat(y - y.mean(), ids.shape[1]),
            minlength=task.VOCAB,
        )
    return np.argsort(np.argsort(scores, kind="stable"))


@lru_cache(maxsize=272)
def responses(word):
    # Enumerate the observable behavior of two token codes on a single string.
    # Index is (code0 signature << 8) | code1 signature.
    ids = np.arange(CONFIGS, dtype=np.int32)
    h = total = np.zeros(CONFIGS, np.uint8)
    for bit in word:
        sig = (ids >> 8) if bit == 0 else (ids & 255)
        h = ((sig >> (2 * h)) & 3).astype(np.uint8)
        total = total + (h == 2)
    return total


def surviving(data):
    """Intersect whole-string constraints over all cuts of a shared ranking."""
    rank = ranking(data)
    for cut in range(1, task.VOCAB):
        groups = (rank >= cut).astype(np.uint8)
        labels = {}
        consistent = True
        for ids, y in data:
            for word, label in zip(groups[ids], y, strict=True):
                key = word.tobytes()
                if labels.setdefault(key, label) != label:
                    consistent = False
                    break
            if not consistent:
                break
        if consistent:
            legal = np.ones(CONFIGS, bool)
            for word, label in labels.items():
                legal &= responses(word) == label
                if not legal.any():
                    break
            if legal.any():
                yield groups, np.flatnonzero(legal)


def fit(arm, bank, index, partitions):
    ways, first = index
    best, best_codes = None, None
    nfits = 0
    for groups, legal in partitions:
        nfits += int(ways[legal].sum())
        candidate = int(first[legal].min())
        if candidate < (1 << 24) and (best is None or candidate < best):
            best = candidate
            best_codes = tuple(
                np.where(groups, candidate & 15, (candidate >> 4) & 15).tolist()
            )
    if best is None:
        return None, 0
    return Model(arm, best >> 8, best_codes, bank), nfits


def audit(model):
    """Breadth-first equivalence check against the run-length rule after fitting."""
    queue = [(0, 0, "")]
    seen = {(0, 0)}
    bank = np.asarray(model.bank) if model.bank else None
    for h, run, prefix in queue:
        for code, c in zip(model.codes, task.ALPHABET, strict=True):
            nxt = int(step(h, code, model.params, bank))
            ref = (run + 1) % 4 if c.isalpha() else 0
            if (nxt == 2) != (ref == 3):
                return len({s for s, _ in seen}), prefix + c
            if (nxt, ref) not in seen:
                queue.append((nxt, ref, prefix + c))
                seen.add((nxt, ref))
    return len({s for s, _ in seen}), None


@lru_cache(maxsize=1)
def minimal_rules():
    """Keep maps with all states reachable and distinguishable by future pulses."""
    ids = np.arange(CONFIGS)
    states = np.arange(4)
    transitions = (ids[:, None, None] >> (2 * states + np.array([8, 0])[:, None])) & 3
    reach = np.zeros((CONFIGS, 4), bool)
    reach[:, 0] = True
    obs = np.zeros_like(reach, dtype=np.int32)
    # Four states need at most three steps for reachability and three
    # refinements from the indiscrete partition for distinguishability.
    for depth in (0, 2, 6):
        old = reach.copy()
        traces = []
        for side in (0, 1):
            nxt = transitions[:, side, :]
            # Multiple states can share a successor. Use OR across sources.
            for h in states:
                reach[:, h] |= ((nxt == h) & old).any(axis=1)
            traces.append((nxt == 2) + 2 * np.take_along_axis(obs, nxt, axis=1))
        obs = traces[0] + (traces[1] << (depth + 1))
    minimal = reach.all(axis=1) & (np.diff(np.sort(obs, axis=1), axis=1) > 0).all(
        axis=1
    )
    # The start state (0) and pulse state (2) are pinned. The remaining
    # encoding symmetry exchanges states 1 and 3, preserving input order.
    swap = np.array([0, 3, 2, 1])
    alt = swap[transitions[:, :, swap]]
    renumbered = (alt << (2 * states + np.array([8, 0])[:, None])).sum(axis=(1, 2))
    assert np.array_equal(renumbered[renumbered], ids)
    assert np.array_equal(minimal, minimal[renumbered])
    assert not (minimal & (renumbered == ids)).any()
    return minimal, renumbered


def correct_pairs():
    # Only for post-fit analysis. States 0 and 2 are pinned by initialization
    # and the pulse. The other two states can trade places.
    return [
        sum(v << (2 * h) for h, v in enumerate(seq))
        for seq in ((1, 3, 0, 2), (3, 2, 0, 1))
    ]


def capacity(arm, table, ways):
    cycles = correct_pairs()
    exact = (table == 0).any(axis=1) & np.isin(table, cycles).any(axis=1)
    minimal, renumbered = minimal_rules()
    representable = (ways > 0) | (ways[renumbered] > 0)
    return dict(
        arm=arm,
        minimal_rules=int(minimal.sum()) // 2,
        represented_rules=int((minimal & representable).sum()) // 2,
        configs=len(table),
        exact_configs=int(exact.sum()),
        distinct_pairs=int(np.count_nonzero(ways)),
        exact_code_assignments=int(ways[cycles].sum()),
    )


def identification(indexes):
    """Paired two-symbol diagnostic. When must *every* surviving fit generalize?"""
    rows = []
    # Only the correct encodings realizable by a given arm need to survive.
    # Neither correct encoding enters the training constraints.
    truth = {
        arm: {pair for pair in correct_pairs() if ways[pair]}
        for arm, (ways, _) in indexes.items()
    }
    if not all(truth.values()):
        raise ValueError("Unrealizable task")
    initial = {arm: np.flatnonzero(ways) for arm, (ways, _) in indexes.items()}
    for seed in range(1000, 1256):
        words = np.random.default_rng(seed).integers(2, size=(2048, 8), dtype=np.uint8)
        labels = np.empty(len(words), dtype=np.int64)
        for offset, length in enumerate((4, 8)):
            labels[offset::2] = targets(np.where(words[offset::2, :length], 0, 26))
        alive = initial.copy()
        tokens = 0
        for i, word in enumerate(words):
            key = word[: 4 if i % 2 == 0 else 8].tobytes()
            tokens += len(key)
            totals = responses(key)
            for arm in tuple(alive):
                candidates = alive[arm]
                candidates = candidates[totals[candidates] == labels[i]]
                if len(candidates) <= len(truth[arm]):
                    if set(candidates) != truth[arm]:
                        raise RuntimeError("Lost a correct encoding")
                    rows.append(dict(seed=seed, arm=arm, strings=i + 1, tokens=tokens))
                    del alive[arm]
                else:
                    alive[arm] = candidates
            if not alive:
                break
        if alive:
            raise RuntimeError("Identification horizon exceeded")
    return rows


def benchmark(out, selected):
    """Time direct arithmetic on identical single streams in optimized native code."""
    source = Path(__file__).resolve().parents[1] / "tools/four_count_bench.cpp"
    ids = np.random.default_rng(2026).integers(
        task.VOCAB, size=(256, 4096), dtype=np.uint8
    )
    expected = int(targets(ids).sum())
    lines = [str(len(selected))]
    for _, m in selected:
        lines.append(
            " ".join(map(str, (ARMS.index(m.arm), *m.codes, *m.params, *m.bank)))
        )
    lines.extend(["256 4096", " ".join(map(str, ids.ravel().tolist()))])
    with tempfile.TemporaryDirectory() as folder:
        binary = Path(folder) / "four"
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", str(source), "-o", str(binary)], check=True
        )
        result = subprocess.run(
            [str(binary)],
            input="\n".join(lines),
            capture_output=True,
            text=True,
            check=True,
        )
    timings = []
    for row in csv.DictReader(result.stdout.splitlines()):
        info, _ = selected[int(row["model"])]
        if int(row["total"]) != expected:
            raise RuntimeError("Native checksum mismatch")
        timings.append(
            dict(
                **info,
                trial=int(row["trial"]),
                ns_per_token=float(row["ns_per_token"]),
                tokens=ids.size,
                total=expected,
            )
        )
    if len(timings) != len(selected) * 9:
        raise RuntimeError("Missing native timings")
    write_csv(out / "timings.csv", timings)


def experiment(out):
    out.mkdir(parents=True, exist_ok=False)
    bank = banks()
    tables = {kind: signatures(bank[kind]) for kind in ARMS}
    indexes = {kind: inventory(tables[kind]) for kind in ARMS}
    fits, selected, seen = [], [], set()
    for seed in TRAIN_SEEDS:
        for n in BUDGETS:
            data, perm = training(seed, n)
            partitions = list(surviving(data))
            for ids, _ in data:
                if ids.shape[1] == 8:
                    seen.update(
                        row.tobytes() for row in np.argsort(perm)[ids].astype(np.uint8)
                    )
            for arm in ARMS:
                model, nfits = fit(arm, bank[arm], indexes[arm], partitions)
                info = dict(seed=seed, strings=n, arm=arm)
                states, witness = 0, None
                if model is not None:
                    if not all(
                        np.array_equal(model.predict(ids), y) for ids, y in data
                    ):
                        raise RuntimeError("Training replay mismatch")
                    model = Model(
                        arm,
                        model.index,
                        tuple(model.codes[i] for i in perm),
                        model.bank,
                    )
                    states, witness = audit(model)
                    if n == max(BUDGETS) and seed in task.SEEDS:
                        selected.append((info, model))
                fits.append(
                    dict(
                        **info,
                        tokens=sum(x.size for x, _ in data),
                        fitting_assignments=nfits,
                        exact_train=model is not None,
                        states=states,
                        certified=model is not None and witness is None,
                        first_failure=witness,
                    )
                )
    write_csv(out / "training.csv", fits)
    # Capacity-only control: a nonprime bank with the same low-bit restriction.
    composite = tuple(islice((p for p in count(5, 4) if not rc._prime(p)), wc.K))
    control = signatures(composite)
    write_csv(
        out / "capacity.csv",
        [capacity(a, tables[a], indexes[a][0]) for a in ARMS]
        + [capacity("composite", control, inventory(control)[0])],
    )
    write_csv(out / "identification.csv", identification(indexes))
    rows = [
        dict(**info, codes=m.codes, params=m.params, stored=m.stored, index=m.index)
        for info, m in selected
    ]
    (out / "models.json").write_text(
        json.dumps(
            dict(
                alphabet=task.ALPHABET,
                banks=bank,
                composite_control=composite,
                models=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    validation = []
    for ids, y in task.validation_batches(seen, target_fn=targets):
        scores = {}
        for info, m in selected:
            if m not in scores:
                scores[m] = task.score(m.predict(ids), y)
            validation.append(dict(**info, length=ids.shape[1], **scores[m]))
    write_csv(out / "validation.csv", validation)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/four-count"))
    args = parser.parse_args()
    benchmark(args.out, experiment(args.out))
