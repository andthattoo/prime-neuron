# Experiment 2 follow-up — Let each model choose its moduli

**At 36 stored bits, mixed moduli clear both capacity hurdles.** Literal four-bit moduli cover 6.54× as many distinct ordered triples as three independent clipped networks. They also cover 15 sets of named tasks versus one. Constraining the four-bit values to primes loses on raw count. These are exhaustive representational results. We have yet to test whether a learner can find the solutions from examples.

[Counts](summary.csv) · [One example per named set](witnesses.csv) · [Search](../../tools/selectable_moduli.cpp) · [Tests](../../tests/test_selectable_moduli.py) · [Fixed-bank comparison](../02-two-cell-capacity/README.md)

## What the bits pay for

The original protocol serialized three fixed four-bit moduli in every model. A common hardwired bank can instead live in the inference code, leaving a 24-bit checkpoint. Charging it separately in that case understates capacity per checkpoint bit. This follow-up keeps the same eight signed three-bit coefficients and searches three more four-bit codes, one per task. All 36 bits can now vary. The caller supplies the task slot once per sequence. Both neurons use its modulus on every update.

The literal encoding follows the original scale and admits moduli 2–15. The offset encoding uses **p = 2 + code**, giving every one of the 16 codes a legal value. The prime-index variant decodes each code to the corresponding prime among the first 16, charging the index and treating the common decoding rule as architecture. A separate stored prime table would incur extra storage. The two-bit states, simultaneous updates, readout, nine tasks and scoring follow the [original two-cell protocol](../02-two-cell-capacity/protocol.md).

## Results across all weight and selector choices

| Family | Ordered triples | Relative to independent | Named / 504 | Named sets / 84 | Successful shared weights |
|---|---:|---:|---:|---:|---:|
| Independent clipped, 36 bits | 1,589,323,296 | 1.00× | 6 | 1 | — |
| Literal primes | 745,938,018 | 0.47× | 18 | 3 | 14 |
| Literal composites | 1,306,114,836 | 0.82× | 30 | 5 | 103 |
| Literal, any 2–15 | 10,396,568,946 | 6.54× | 90 | 15 | 417 |
| Prime index | 2,587,340,046 | 1.63× | 24 | 4 | 39 |
| Offset, any 2–17 | 12,562,643,736 | 7.90× | 90 | 15 | 449 |

A successful weight assignment can realize at least three distinct named tasks for some choice of moduli. Only **417 of 16,777,216** shared weight assignments do this under the literal encoding. The total coverage describes the whole family. One model still answers just three questions. The 90 assignments come from 15 sets with six slot permutations apiece.

The comparisons change the allowed number of selector choices and arithmetic behaviors together. They support flexible modular sharing for these tasks. They give no evidence that primality itself helps. The original fixed-bank result stands for its own encoding. No training, generalization or inference-speed conclusion follows.

## Why exact enumeration still works

1. There are 2²⁴ weight assignments. Compute each single-modulus function once per assignment using [exact automaton minimization](../../tools/two_cell.h). Compare full canonical keys on hash collisions. Identical functions get the same ID across all moduli.
2. The preactivation lies in −28…21. For primes above 28 the output is z mod 4 for nonnegative z and (z + p) mod 4 otherwise. Every such prime gives exactly the behavior of 29 or 31. Modulus 2 always rejects. Multiples of 4 all behave like 4. Across the five encodings just 16 different useful update rules remain. Thus 2²⁴ × 16 = 268,435,456 single-modulus evaluations suffice, even for the 2³⁶ valid offset encodings.
3. For each weight assignment and family, remove constants and duplicate functions. Any three distinct functions in the same row can coexist because each slot independently selects its modulus. Count the union of those triples over rows, without adding duplicate triples from different banks. Assign each triple to its highest ranked function and deduplicate pairs of smaller functions there. Multiply by six because all permutations are selectable.
4. The tests compare with direct set enumeration on all 3⁸ shared assignments with coefficients in −1…1 and verify the saved examples over all nonempty binary words. A separate direct sort reproduced the full literal-prime total. An independent reachable-state search reproduced the named sets and successful-weight counts for all five encodings.

## Reproduce

Run from the repository root. The full search uses several GB of working memory. All scratch storage belongs to the enumerator.

```sh
mkdir -p runs
out=$(mktemp -d runs/moduli.XXXXXXXX)
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/selectable_moduli.cpp -o "$out/search"
"$out/search" --self-test
"$out/search" "$out/witnesses.csv" > "$out/summary.csv"
cmp results/02-selectable-moduli/summary.csv "$out/summary.csv"
cmp results/02-selectable-moduli/witnesses.csv "$out/witnesses.csv"
uv run --frozen python -m unittest discover -s tests -v
```
