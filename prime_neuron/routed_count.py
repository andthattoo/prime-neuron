"""Train a scalar prime selector and token embeddings from whole-string totals."""

import argparse
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import count, islice, product
import json
from math import isqrt
from operator import mod
from pathlib import Path

import numpy as np

from . import common as task
from . import prime_count as pc
from .common import write_csv

SIZES = (2, 3, 6, 7, 31, 64, 256)
STATES = range(4)


def _prime(x):
    return x >= 2 and all(x % i for i in range(2, isqrt(x) + 1))


def bank(size, shuffled=False):
    if size < 1 or size + task.VOCAB + 2 > 999_999:
        raise ValueError("Invalid bank size")
    values = tuple(islice(filter(_prime, count(2)), size))
    if shuffled:
        return tuple(np.random.default_rng(0).permutation(values).tolist())
    return values


@dataclass(frozen=True)
class Neuron:
    primes: tuple[int, ...]
    a: int
    b: int
    embeddings: tuple[int, ...]
    bits: int = 4

    @property
    def stored(self):
        return len(self.embeddings) + 2 + len(self.primes)

    def __post_init__(self):
        k = len(self.primes)
        if self.stored > 999_999 or not (0 <= self.a < k and 0 <= self.b < k):
            raise ValueError("Parameter cap or routing coefficient out of bounds")
        if len(set(self.primes)) != k or not all(map(_prime, self.primes)):
            raise ValueError("Expected distinct primes")
        if self.bits not in (4, 8) or any(
            e not in range(1 << self.bits) or any(e % self.route(h) > 3 for h in STATES)
            for e in self.embeddings
        ):
            raise ValueError(
                "Expected four- or eight-bit embeddings and two-bit states"
            )

    def route(self, h):
        return self.primes[(self.a * h + self.b) % len(self.primes)]

    def predict(self, ids):
        # Direct evaluation. No learned state table or per-token routing weights.
        primes = np.asarray(self.primes)
        emb = np.asarray(self.embeddings)
        h = np.zeros(len(ids), dtype=np.int64)
        total = np.zeros_like(h)
        for token in ids.T:
            index = (self.a * h + self.b) % len(primes)
            h = emb[token] % primes[index]
            total += h == 2
        return total


@lru_cache(maxsize=None)
def _groups(primes, bits):
    """Collapse routes that do the same arithmetic on every possible embedding."""
    k = len(primes)
    # Every prime larger than every embedding acts as the identity.
    effective = tuple(min(1 << bits, p) for p in primes)
    groups = {}
    for a, b in product(range(k), repeat=2):
        key = tuple(effective[(a * h + b) % k] for h in STATES)
        groups.setdefault(key, []).append((a, b))
    return groups


def _candidates(key, bits):
    # These are temporary solver variables. An embedding has to work for
    # every state, including those that may turn out to be unreachable.
    values = {}
    # The largest modulus alone rules out all but four residues per period.
    for base in range(0, 1 << bits, max(key)):
        for e in range(base, min(base + 4, 1 << bits, base + max(key))):
            outcomes = tuple(e % p for p in key)
            if max(outcomes) <= 3:
                values.setdefault(outcomes, e)
    return values


class Search:
    """Exact feasibility for every (a,b), keeping one embedding witness per fit."""

    def __init__(self, examples, vocab=task.VOCAB):
        self.examples = sorted(examples, key=lambda item: -item[1])
        if {i for tokens, _ in self.examples for i in tokens} != set(range(vocab)):
            raise ValueError("Need examples covering the vocabulary")
        self.vocab = vocab
        self.cache = {}

    def fit(self, primes, bits=4):
        if self.vocab + len(primes) + 2 > 999_999:
            raise ValueError("Parameter budget exceeded")
        if bits not in (4, 8):
            raise ValueError("Expected four- or eight-bit embeddings")
        fits = []
        groups = [
            (_candidates(key, bits), routes)
            for key, routes in _groups(primes, bits).items()
        ]
        for choices, routes in sorted(groups, key=lambda row: len(row[0])):
            domain = frozenset(choices)
            if domain not in self.cache:
                # If a smaller domain already gave a complete, valid assignment
                # for this training set, reuse it wherever all outcomes exist.
                answer = next(
                    (s for s in self.cache.values() if s and set(s) <= domain), None
                )
                if answer is None:
                    solutions = pc._search(
                        self.examples, [domain] * self.vocab, full_state=True
                    )
                    answer = next(solutions, None)
                self.cache[domain] = answer
            answer = self.cache[domain]
            if answer is not None:
                embeddings = tuple(choices[x] for x in answer)
                fits.extend(Neuron(primes, a, b, embeddings, bits) for a, b in routes)
        return sorted(fits, key=lambda m: (m.a, m.b))


def audit(model, *, update=mod):
    """After fitting, compare every reachable prefix state with the task rule."""
    if len(model.embeddings) != task.VOCAB:
        raise ValueError("Expected the counting alphabet")
    queue = deque([(0, False, "")])
    visited = {(0, False)}
    used = set()
    witness = None
    while queue:
        h, prev_digit, prefix = queue.popleft()
        p = model.route(h)
        used.add(p)
        # Digits first so the first counterexample is easy to read.
        for c in "1234567890" + task.ALPHABET[:26]:
            new = update(model.embeddings[task.ALPHABET.index(c)], p)
            digit = c.isdigit()
            if witness is None and (new == 2) != (prev_digit and not digit):
                witness = prefix + c
            if (new, digit) not in visited:
                visited.add((new, digit))
                queue.append((new, digit, prefix + c))
    return sorted(used), witness


def batches(seed, mixed):
    # The same 4,096 tokens in both runs. For the second half of the mixed
    # stream, join neighboring strings *before* computing their single label.
    ids, _, perm = pc.training_data(seed)
    parts = [ids[:512], ids[512:].reshape(-1, 8)] if mixed else [ids]
    data = [(part, task.transition_targets(part)) for part in parts]
    return data, perm


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    banks = {str(k): bank(k) for k in SIZES}
    banks["256-shuffled"] = bank(256, shuffled=True)
    runs, fits, selected, seen = [], [], [], set()
    for seed, mixed in product(task.SEEDS, (False, True)):
        data, perm = batches(seed, mixed)
        examples = []
        for ids, y in data:
            examples.extend(zip(perm[ids].tolist(), y.tolist(), strict=True))
            if ids.shape[1] == 8:
                seen.update(row.tobytes() for row in ids)
        search = Search(examples)
        trials = [(label, 4) for label in banks]
        if mixed:
            trials.extend([("31", 8), ("256", 8)])
        for label, bits in trials:
            primes = banks[label]
            info = dict(
                seed=seed, lengths="4+8" if mixed else "4", bank=label, bits=bits
            )
            models = search.fit(primes, bits)
            certified = 0
            for i, opaque in enumerate(models):
                m = Neuron(
                    primes,
                    opaque.a,
                    opaque.b,
                    tuple(opaque.embeddings[j] for j in perm),
                    bits,
                )
                if m.stored != task.VOCAB + 2 + len(primes):
                    raise RuntimeError("Parameter accounting mismatch")
                if not all(np.array_equal(m.predict(ids), y) for ids, y in data):
                    raise RuntimeError("Training replay failed")
                # The first (a,b) wins without looking at validation or audit.
                if i == 0:
                    selected.append((info, m))
                fields, witness = audit(m)
                certified += witness is None
                fits.append(
                    dict(
                        **info,
                        a=m.a,
                        b=m.b,
                        embeddings=m.embeddings,
                        selected=i == 0,
                        reachable_primes=fields,
                        shortest_failure=witness,
                    )
                )
            runs.append(
                dict(
                    **info,
                    strings=len(examples),
                    tokens=sum(x.size for x, _ in data),
                    stored=task.VOCAB + 2 + len(primes),
                    candidates=len(primes) ** 2,
                    arithmetic_groups=len(_groups(primes, bits)),
                    fitting=len(models),
                    certified_witnesses=certified,
                )
            )
            print(info, len(models), certified, flush=True)
    validation = []
    for ids, y in task.validation_batches(seen, target_fn=task.transition_targets):
        scores = {}
        for info, model in selected:
            if model not in scores:
                scores[model] = task.score(model.predict(ids), y)
            validation.append(dict(**info, length=ids.shape[1], **scores[model]))
    write_csv(out / "training.csv", runs)
    write_csv(out / "validation.csv", validation)
    (out / "models.json").write_text(
        json.dumps(dict(alphabet=task.ALPHABET, banks=banks, models=fits), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/routed-count"))
    run(parser.parse_args().out)
