"""Fit a two-bit modular neuron to whole-string counts by exact constraints."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from itertools import product
from math import prod
from pathlib import Path

import numpy as np

from . import common as task
from .common import write_csv

MODULI = range(2, 16)
PRIMES = {2, 3, 5, 7, 11, 13}
EMBEDDINGS = range(16)
BUDGETS = (256, 512, 1024)
WIDTH = 4


@dataclass(frozen=True)
class Neuron:
    moduli: tuple[int, int]  # Selected by the previous state's low bit.
    embeddings: tuple[int, ...]
    high_bit: bool = False  # Alternative readout for state 3.

    def __post_init__(self):
        if len(self.moduli) != 2 or self.stored > 999_999:
            raise ValueError("Expected two moduli and fewer than 1M stored parameters")
        if any(p not in MODULI for p in self.moduli) or any(
            e not in EMBEDDINGS for e in self.embeddings
        ):
            raise ValueError("Invalid four-bit modulus or embedding")
        if any(e % p > 3 for e in self.embeddings for p in self.moduli):
            raise ValueError("Residue outside two-bit state space")

    @property
    def stored(self):
        return len(self.embeddings) + len(self.moduli)

    def predict(self, ids):
        """Streaming inference needs h and a separate integer accumulator."""
        emb = np.asarray(self.embeddings, dtype=np.uint8)
        moduli = np.asarray(self.moduli, dtype=np.uint8)
        h = np.zeros(len(ids), dtype=np.uint8)
        total = np.zeros(len(ids), dtype=np.int64)
        for token in ids.T:
            h = emb[token] % moduli[h & 1]
            total += (h >> 1) if self.high_bit else (h == 2)
        return total


def signature(e, moduli, high_bit):
    """Group integers that behave identically under both possible moduli."""
    even, odd = (e % p for p in moduli)
    if max(even, odd) > 3:
        return None
    # With an equality pulse, 1 and 3 have the same parity and both emit 0.
    if not high_bit:
        return (1 if even == 3 else even, 1 if odd == 3 else odd)
    return even, odd


def _prune(examples, domains, *, full_state):
    """Remove embedding choices absent from every path to a labeled total."""
    changed = True
    while changed:
        changed = False
        for tokens, target in examples:
            # The fixed selector needs only parity. Learned selectors can
            # distinguish all four states. Only the total is supervised.
            frontier = {(0, 0)}
            history = []
            for token in tokens:
                edges = []
                for before in frontier:
                    state, count = before
                    for choice in domains[token]:
                        h = choice[state]
                        if full_state:
                            after = (h, count + (h == 2))
                        else:
                            after = (h & 1, count + (h >> 1))
                        if after[1] <= target:
                            edges.append((before, choice, after))
                frontier = {after for _, _, after in edges}
                history.append(edges)
            live = {s for s in frontier if s[1] == target}
            if not live:
                return False
            # Repeated occurrences can initially choose different candidates.
            # Intersect their supports and enforce tying exactly by branching.
            for token, edges in zip(reversed(tokens), reversed(history)):
                earlier, support = set(), set()
                for before, choice, after in edges:
                    if after in live:
                        earlier.add(before)
                        support.add(choice)
                live = earlier
                narrowed = domains[token] & support
                if not narrowed:
                    return False
                if narrowed != domains[token]:
                    domains[token] = narrowed
                    changed = True
    return True


def _search(examples, domains, *, full_state=False):
    if not _prune(examples, domains, full_state=full_state):
        return
    free = [i for i, d in enumerate(domains) if len(d) > 1]
    if not free:
        yield tuple(next(iter(d)) for d in domains)
        return
    i = min(free, key=lambda i: len(domains[i]))
    for choice in sorted(domains[i]):
        child = domains.copy()
        child[i] = {choice}
        yield from _search(examples, child, full_state=full_state)


@dataclass(frozen=True)
class Fit:
    """All raw embeddings in each slot are interchangeable for this fit."""

    model: Neuron
    choices: tuple[tuple[int, ...], ...]
    behavior: tuple[tuple[int, int], ...]


def fit(ids, counts, *, high_bit=False, vocab=task.VOCAB, moduli=MODULI):
    """Enumerate fitting modulus pairs and embeddings using only IDs and totals."""
    if vocab + 2 > 999_999:
        raise ValueError("Parameter limit exceeded")
    if ids.ndim != 2 or counts.shape != (len(ids),):
        raise ValueError("Expected one total per input string")
    if ids.min() < 0 or ids.max() >= vocab or len(np.unique(ids)) != vocab:
        raise ValueError("Every vocabulary ID must appear in training")
    examples = list(zip(ids.tolist(), counts.tolist(), strict=True))
    cache = {}
    fits = []
    for pair in product(moduli, repeat=2):
        choices = {}
        for e in EMBEDDINGS:
            key = signature(e, pair, high_bit)
            if key is not None:
                choices.setdefault(key, []).append(e)
        # Moduli giving the same candidate behaviors share one constraint search.
        domain = frozenset(choices)
        if domain not in cache:
            cache[domain] = list(_search(examples, [domain] * vocab))
        for solution in cache[domain]:
            options = tuple(tuple(choices[key]) for key in solution)
            model = Neuron(pair, tuple(x[0] for x in options), high_bit)
            fits.append(Fit(model, options, solution))
    return fits


def certified(model):
    """Post-training induction check on alphabet IDs, never used for selection."""
    if len(model.embeddings) != task.VOCAB:
        return False
    for i, e in enumerate(model.embeddings):
        for previous_digit, p in enumerate(model.moduli):
            h = e % p
            pulse = h >> 1 if model.high_bit else int(h == 2)
            if (h & 1) != (i >= 26) or pulse != (previous_digit and i < 26):
                return False
    return True


def training_data(seed):
    # Separate stream from validation, even when the numeric seed is 43.
    rng = np.random.default_rng([seed, WIDTH])
    ids = rng.integers(task.VOCAB, size=(max(BUDGETS), WIDTH), dtype=np.uint8)
    return ids, task.transition_targets(ids), rng.permutation(task.VOCAB)


def _summarize(fits, permutation):
    primes = [f for f in fits if set(f.model.moduli) <= PRIMES]
    pairs = {f.model.moduli for f in fits}
    return dict(
        prime_pairs=len({f.model.moduli for f in primes}),
        prime_behaviors=len({f.behavior for f in primes}),
        prime_assignments=sum(prod(map(len, f.choices)) for f in primes),
        same_modulus_pairs=sum(a == b for a, b in pairs),
        composite_pairs=sum(not PRIMES.intersection(pair) for pair in pairs),
        all_pairs=len(pairs),
        all_behaviors=len({f.behavior for f in fits}),
        all_certified_behaviors=len(
            {f.behavior for f in fits if certified(_restore(f.model, permutation))}
        ),
    )


def _restore(model, permutation):
    return Neuron(
        model.moduli, tuple(model.embeddings[i] for i in permutation), model.high_bit
    )


def _diagnose(model, ids):
    if model.stored != task.VOCAB + 2:
        raise RuntimeError("Parameter accounting mismatch")
    pairs = np.indices((task.VOCAB, task.VOCAB)).reshape(2, -1).T
    seen = set(zip(ids[:, :-1].ravel(), ids[:, 1:].ravel()))
    unseen = np.array([tuple(pair) not in seen for pair in pairs])
    matched = model.predict(pairs) == task.transition_targets(pairs)
    return dict(
        **asdict(model),
        stored=model.stored,
        certified=certified(model),
        pairs_correct=int(matched.sum()),
        unseen_pairs=int(unseen.sum()),
        unseen_correct=int(matched[unseen].sum()),
    )


def _options(fit, permutation):
    groups = {}
    for char, i in zip(task.ALPHABET, permutation, strict=True):
        groups.setdefault(fit.choices[i], []).append(char)
    return " ".join(
        "".join(chars) + "=" + "/".join(map(str, values))
        for values, chars in groups.items()
    )


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    runs, solutions, models, validation = [], [], [], []
    for seed in task.SEEDS:
        ids, counts, permutation = training_data(seed)
        opaque = permutation[ids]
        for high_bit in (False, True):
            for n in BUDGETS:
                info = dict(
                    seed=seed,
                    readout="high_bit" if high_bit else "equals_two",
                    strings=n,
                )
                start = time.perf_counter()
                fits = fit(opaque[:n], counts[:n], high_bit=high_bit)
                seconds = time.perf_counter() - start
                # Tie-break using parameters alone, before diagnostics or validation.
                winner = min(
                    (f.model for f in fits if set(f.model.moduli) <= PRIMES),
                    key=lambda m: (m.moduli, m.embeddings),
                )
                summary = _summarize(fits, permutation)
                runs.append(dict(**info, tokens=n * WIDTH, **summary, seconds=seconds))
                print(
                    info, summary["prime_pairs"], summary["prime_behaviors"], flush=True
                )
                models.append(
                    dict(**info, **_diagnose(_restore(winner, permutation), ids[:n]))
                )
                # Check every fitted family using the actual modulo recurrence.
                for f in fits:
                    m = _restore(f.model, permutation)
                    if not np.array_equal(m.predict(ids[:n]), counts[:n]):
                        raise RuntimeError("Constraint solution failed replay")
                    if n == max(BUDGETS):
                        a, b = m.moduli
                        solutions.append(
                            dict(
                                **info,
                                even=a,
                                odd=b,
                                primes=int(a in PRIMES) + int(b in PRIMES),
                                certified=certified(m),
                                assignments=prod(map(len, f.choices)),
                                embedding_options=_options(f, permutation),
                            )
                        )
    # No complete validation string can occur in training (length >= 8 vs 4).
    for ids, y in task.validation_batches(set(), target_fn=task.transition_targets):
        scores = {}
        for row in models:
            m = Neuron(row["moduli"], row["embeddings"], row["high_bit"])
            if m not in scores:
                scores[m] = task.score(m.predict(ids), y)
            validation.append(
                dict(
                    seed=row["seed"],
                    readout=row["readout"],
                    strings=row["strings"],
                    length=ids.shape[1],
                    **scores[m],
                )
            )
    write_csv(out / "training.csv", runs)
    write_csv(out / "solutions.csv", solutions)
    write_csv(out / "validation.csv", validation)
    (out / "models.json").write_text(
        json.dumps(dict(alphabet=task.ALPHABET, models=models), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/prime-count"))
    run(parser.parse_args().out)
