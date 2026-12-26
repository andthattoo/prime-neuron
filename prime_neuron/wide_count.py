"""Learn large-modulus counters with packed two-bit recurrent states."""

import argparse
from dataclasses import asdict, dataclass, replace
from itertools import permutations, product
import json
from math import isqrt
from pathlib import Path

import numpy as np

from . import common as task
from . import prime_count as pc
from . import routed_count as rc
from .common import write_csv

SCALES = (10**9, 10**12)
K = 256
SHIFT = 48
OFFSETS = np.array([0, 2, 4, 6], dtype=np.uint8)


def prime_bank(start):
    """Spread K primes across [start, 2*start), all congruent to 1 mod 4."""
    limit = isqrt(2 * start)
    sieve = np.ones(limit + 1, dtype=bool)
    for q in range(2, isqrt(limit) + 1):
        if sieve[q]:
            sieve[q * q :: q] = False
    divisors = np.flatnonzero(sieve)[2:].tolist()

    def prime(x):
        for q in divisors:
            if q * q > x:
                return True
            if x % q == 0:
                return False
        return True

    bank = []
    for i in range(K):
        p = start + start * i // K
        p += (1 - p) % 4
        while p < 2 * start and not prime(p):
            p += 4
        if p >= start + start * (i + 1) // K:
            raise ValueError("No prime in bin")
        bank.append(p)
    return tuple(bank)


def composites(bank):
    # Same low two bits and at most 16 away. Each new modulus is divisible by 5.
    return tuple(p + 4 * (p % 5) for p in bank)


def update(e, p, shift=SHIFT):
    return (((e + 1) << shift) % p) & 3


def _step(packed, values, bank, a, b, shift, total):
    # The only data carried to the next step are packed and the external count.
    # Unsigned byte lanes must widen before the affine index and expansion.
    h = ((packed[:, None] >> OFFSETS) & 3).reshape(-1)[: len(values)]
    p = bank[(a * h.astype(np.int64) + b) % len(bank)]
    new = update(values, p, shift)
    total += new == 2
    lanes = np.zeros(4 * len(packed), dtype=np.uint8)
    lanes[: len(new)] = new
    packed[:] = np.bitwise_or.reduce(lanes.reshape(-1, 4) << OFFSETS, axis=1)


@dataclass(frozen=True)
class Neuron:
    bank: tuple[int, ...]
    a: int
    b: int
    embeddings: tuple[int, ...]
    shift: int = SHIFT

    @property
    def stored(self):
        return len(self.bank) + len(self.embeddings) + 3  # a, b and fixed shift

    def __post_init__(self):
        if self.stored > 999_999 or not (
            0 <= self.a < len(self.bank) and 0 <= self.b < len(self.bank)
        ):
            raise ValueError("Parameter cap or router bounds exceeded")
        if (
            any(x not in pc.EMBEDDINGS for x in self.embeddings)
            or not 0 <= self.shift <= SHIFT
        ):
            raise ValueError("Expansion outside supported range")
        if any(p < 2 or p >= 2**63 for p in self.bank):
            raise ValueError("Invalid modulus")

    def route(self, h):
        return self.bank[(self.a * h + self.b) % len(self.bank)]

    def audit(self):
        return rc.audit(self, update=lambda e, p: update(e, p, self.shift))

    def predict(self, ids):
        bank = np.asarray(self.bank, dtype=np.int64)
        emb = np.asarray(self.embeddings, dtype=np.int64)
        packed = np.zeros((len(ids) + 3) // 4, dtype=np.uint8)
        total = np.zeros(len(ids), dtype=np.int64)
        for token in ids.T:
            _step(packed, emb[token], bank, self.a, self.b, self.shift, total)
        return total


def fit(data, bank, *, shift=SHIFT, vocab=task.VOCAB):
    """First exact fit in coefficient order. Training sees only IDs and totals."""
    if vocab + len(bank) + 3 > 999_999:
        raise ValueError("Parameter limit exceeded")
    examples = [
        (row.tolist(), int(y))
        for ids, labels in data
        for row, y in zip(ids, labels, strict=True)
    ]
    if {i for row, _ in examples for i in row} != set(range(vocab)):
        raise ValueError("Need full vocabulary coverage")
    examples.sort(key=lambda item: -item[1])
    # Only used for training. A row is the projected residue for each possible
    # embedding at one modulus. Inference evaluates the arithmetic directly.
    residues = update(
        np.arange(16, dtype=np.int64), np.asarray(bank, dtype=np.int64)[:, None], shift
    )
    if np.all(residues == residues[0]):
        # No possible embedding can distinguish these moduli.
        routes = [(0, 0)]
    else:
        routes = product(range(len(bank)), repeat=2)
    failed = set()
    for a, b in routes:
        choices = {}
        for e, states in enumerate(
            residues[(a * np.arange(4) + b) % len(bank)].T.tolist()
        ):
            choices.setdefault(tuple(states), e)
        domain = frozenset(choices)
        if domain in failed:
            continue
        answer = next(pc._search(examples, [domain] * vocab, full_state=True), None)
        if answer is not None:
            return Neuron(bank, a, b, tuple(choices[x] for x in answer), shift)
        failed.add(domain)
    return None


def exact(model, data):
    return all(np.array_equal(model.predict(ids), y) for ids, y in data)


def compact(model, data):
    """Greedily tie values when all given totals stay exact. No class labels."""
    while True:
        for old, new in permutations(sorted(set(model.embeddings)), 2):
            candidate = replace(
                model,
                embeddings=tuple(new if e == old else e for e in model.embeddings),
            )
            if exact(candidate, data):
                model = candidate
                break
        else:
            return model


def interventions(model):
    """Replace one active modulus at a time, holding every weight fixed."""
    used, _ = model.audit()
    for p in used:
        failures = []
        for alt in model.bank:
            if alt == p:
                continue
            altered = replace(
                model, bank=tuple(alt if x == p else x for x in model.bank)
            )
            _, failure = altered.audit()
            if failure is not None:
                failures.append((alt, failure))
        yield dict(
            prime=p,
            replacements=len(model.bank) - 1,
            broken=len(failures),
            example_modulus=failures[0][0] if failures else None,
            example_failure=failures[0][1] if failures else None,
        )


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    banks = {str(scale): prime_bank(scale) for scale in SCALES}
    records, saved, swaps, validation = [], [], [], []
    seen = set()
    checks = []
    for label, bank in banks.items():
        control = composites(bank)
        checks.append(
            dict(
                bank=label,
                entries=K * 16,
                different=sum(
                    update(e, p) != update(e, c)
                    for p, c in zip(bank, control)
                    for e in pc.EMBEDDINGS
                ),
            )
        )
        for seed in task.SEEDS:
            data, perm = rc.batches(seed, True)
            blind = [(perm[ids], y) for ids, y in data]
            seen.update(
                row.tobytes() for ids, _ in data if ids.shape[1] == 8 for row in ids
            )
            if fit(blind, bank, shift=0) is not None:
                raise RuntimeError("Unexpected exact fit without expansion")
            raw = fit(blind, bank)
            refit = fit(blind, control)
            if raw is None or refit is None:
                raise RuntimeError("No training fit")
            simple = compact(raw, blind)
            models = {
                "first": raw,
                "merged": simple,
                "composite_refit": compact(refit, blind),
                "composite_swap": replace(simple, bank=control),
                "constant": replace(simple, a=0),
                "no_expansion": replace(simple, shift=0),
            }
            for kind, opaque in models.items():
                info = dict(bank=label, seed=seed, kind=kind)
                m = replace(
                    opaque, embeddings=tuple(opaque.embeddings[i] for i in perm)
                )
                if m.stored != task.VOCAB + K + 3:
                    raise RuntimeError("Incorrect parameter count")
                fits = exact(m, data)
                if kind in ("first", "merged", "composite_refit") and not fits:
                    raise RuntimeError("Training replay failed")
                used, failure = m.audit()
                records.append(
                    dict(
                        **info,
                        a=m.a,
                        b=m.b,
                        codes=len(set(m.embeddings)),
                        stored=m.stored,
                        training_exact=fits,
                        reachable=len(used),
                        certified=failure is None,
                        shortest_failure=failure,
                    )
                )
                saved.append((info, m))
                if kind == "merged":
                    swaps.extend(dict(**info, **entry) for entry in interventions(m))
            print(
                label,
                seed,
                raw.a,
                raw.b,
                sorted(set(raw.embeddings)),
                sorted(set(simple.embeddings)),
                flush=True,
            )
    for ids, y in task.validation_batches(seen, target_fn=task.transition_targets):
        scores = {}
        for info, m in saved:
            if m not in scores:
                scores[m] = task.score(m.predict(ids), y)
            validation.append(dict(**info, length=ids.shape[1], **scores[m]))
    write_csv(out / "training.csv", records)
    write_csv(out / "validation.csv", validation)
    write_csv(out / "interventions.csv", swaps)
    write_csv(out / "composites.csv", checks)
    models = []
    for info, m in saved:
        params = asdict(m)
        del params["bank"]
        models.append(dict(**info, **params))
    (out / "models.json").write_text(
        json.dumps(
            dict(
                alphabet=task.ALPHABET,
                banks=banks,
                composites={k: composites(v) for k, v in banks.items()},
                models=models,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/wide-count"))
    run(parser.parse_args().out)
