"""Exploratory sensitivity after the four-arm comparison, with the same 4-bit selectors."""

import argparse
from itertools import combinations
from math import lcm
from pathlib import Path

import numpy as np

from .mod_capacity import (
    BYTE,
    analyze,
    catalog,
    check_model,
    witness,
    modular,
    named_hits,
    save,
    targets,
    unconstrained,
)

# Exclude 0 and 1. Order does not affect the total number of ordered triples.
SELECTORS = {"prime": (2, 3, 5, 7, 11, 13), "composite": (4, 6, 8, 9, 10, 12, 14, 15)}


def run(path):
    lut, ids = catalog()
    names = targets(ids)
    rows, examples = [], []
    for arm, selectors in SELECTORS.items():
        for bank in combinations(selectors, 3):
            check_model(arm, (0, 0, 0) + bank, bank=bank)
            period = lcm(*bank)
            # A consecutive run of LCM values represents every joint residue.
            domain = BYTE[:period]
            models = modular(lut, bank, domain)
            keys = np.unique(models)
            domains, valid = analyze(keys, len(ids))
            slots, hits = named_hits(domains, valid, names)
            row = dict(
                arm=arm,
                bank=" ".join(map(str, bank)),
                period=period,
                union=len(set.union(*domains)),
                distinct_triples=len(valid),
                unshared_ceiling=unconstrained(domains),
                tasks=len(set.union(*slots)),
                named_triples=len(hits),
                named_sets=len({frozenset(t) for t in hits}),
                assignments=" | ".join(" ".join(t) for t in sorted(hits)),
            )
            rows.append(row)
            for triple, key in sorted(hits.items()):
                values = witness(arm, models, key, lut, bank=bank)
                check_model(arm, values, bank=bank)
                examples.append(
                    dict(
                        arm=arm,
                        count_residue=0,
                        slot0=triple[0],
                        slot1=triple[1],
                        slot2=triple[2],
                        coefficients=" ".join(map(str, values)),
                    )
                )
            del models, keys, valid
    save(path, rows)
    save(path.with_name(path.stem + "_witnesses.csv"), examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
