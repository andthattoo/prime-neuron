"""Replay any saved delayed counter, including single-cell interventions."""

import argparse
import json
from pathlib import Path

from .common import ALPHABET
from .delay_fit import model_from
from .delayed import ARMS, BANK, SEEDS, inspect, target


def trace(model, text, *, mute=None, clamp=None):
    h = (0, 0, 0)
    total = reference = 0
    for i, c in enumerate(text):
        x = model.codes[ALPHABET.index(c)]
        nxt, fire = model.step(h, x, mute=mute, clamp=clamp)
        total += fire
        reference += target(text[max(0, i - 3) : i + 1])
        yield (
            i + 1,
            c,
            h,
            model.broadcasts(h),
            nxt,
            fire,
            total,
            reference,
        )
        h = nxt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="7abz3c8def")
    parser.add_argument("--arm", choices=ARMS, default="firing")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=48)
    parser.add_argument("--compact", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clamp", choices=list("ABC"))
    group.add_argument("--mute", choices=list("ABC"))
    args = parser.parse_args()
    if any(c not in ALPHABET for c in args.text):
        parser.error("Use lowercase ASCII letters or digits")
    folder = "delayed-compact-v1" if args.compact else "delayed-v1"
    path = Path(__file__).resolve().parents[1] / "results" / folder / "models.json"
    saved = json.loads(path.read_text())
    if saved["bank"] != list(BANK) or saved["alphabet"] != ALPHABET:
        raise ValueError("Model metadata mismatch")
    model = next(
        model_from(r)
        for r in saved["models"]
        if r["arm"] == args.arm and r["seed"] == args.seed
    )
    stats, units = inspect(model)
    print(f"{args.arm}, seed {args.seed}, {folder}")
    print(
        "Baseline exact"
        if stats["certified"]
        else "Baseline fails on " + stats["counterexample"]
    )
    for name, unit in zip("ABC", units, strict=True):
        print(
            name,
            " exact lags",
            unit["lags"] or "-",
            "  after warm-up",
            unit["warm_lags"] or "-",
            "  XOR",
            unit["xor"] or "-",
        )
    changes = {}
    for key in ("mute", "clamp"):
        name = getattr(args, key)
        if name:
            changes[key] = "ABC".index(name)
            print(
                key,
                name,
                "  first changed output",
                units[changes[key]][key + "_change"] or "none",
            )
    print(" Pos  In     Old ABC   Broadcasts*      New ABC  Add  Count  Target")
    for pos, c, h, msg, nxt, fire, total, ref in trace(model, args.text, **changes):
        field = str(msg) if args.arm in ("state", "weighted", "firing") else "-"
        print(
            f"{pos:4}   {c}   {str(h):>9}  {field:>12}    {str(nxt):>9}  {fire:3}  {total:5}  {ref:6}"
        )
    print(
        "* Before any outgoing mute. No scalar broadcast in the independent or dense model."
    )


if __name__ == "__main__":
    main()
