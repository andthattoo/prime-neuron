# Experiment 2 — Does the capacity advantage survive two cells?

**No at 36 stored bits.** Three independent clipped networks cover 120.01 times as many distinct triples as the original prime bank. The prime bank can express each of our nine tasks individually. No single shared weight assignment realizes three different ones.

[Protocol](protocol.md) · [Exact counts and named assignments](summary.csv) · [Enumerator](../../tools/two_cell_capacity.cpp) · [Independent checks](../../tests/test_two_cell_capacity.py)

## Results

Each pass uses two coupled two-bit cells. A triple counts once if its three slots compute distinct nonconstant functions on nonempty binary words. The last column ignores slot order.

| Family | Stored bits | Functions across slots | Ordered triples | Named / 504 | Named sets / 84 |
|---|---:|---:|---:|---:|---:|
| Shared 5, 7, 11 | 36 | 16,124,104 | 13,242,768 | 0 | 0 |
| Shared 6, 9, 10 | 36 | 19,610,171 | 12,885,374 | 3 | 3 |
| Independent clip | 36 | 1,168 | 1,589,323,296 | 6 | 1 |
| Independent binary clip, diagnostic | 24 | 88 | 658,416 | 0 | 0 |

**Why so many triples from 1,168 functions?** Each independent network has four sign weights and four two-bit input offsets. Any three of its 1,168 functions can be combined, giving 1,168 × 1,167 × 1,166 triples. The fixed modular banks each spend 12 bits on selectors and have only 2²⁴ possible weight assignments. Each assignment gives at most one triple. The prime bank already converts 78.93% of this ceiling into distinct valid triples. Better training cannot close the gap.

Even allowing the three 4-bit primes to vary cannot recover the raw lead with this encoding. Modulus 2 always rejects. Repeated moduli repeat a function. The remaining primes 3, 5, 7, 11 and 13 permit at most 5 × 4 × 3 ordered banks. Across all of them the upper bound is 60 × 2²⁴ = 1,006,632,960 triples. This bound requires no additional bank search.

**What changes if the fixed selectors are free?** At 24 adjustable bits the prime bank covers 20.11 times as many triples as the binary clipped control. Both get zero named triples. This comparison changes the clipped input alphabet to ±1. It gives no bound on the best possible 24-bit baseline. The main comparison follows [Experiment 1's storage rule](../01-one-cell-capacity/protocol.md).

## What the functions do

- With separate weights, modulus 5 covers seven named tasks. Moduli 7 and 11 each cover all nine. That permits 7 × 8 × 7 = 392 ordered combinations before sharing. **Zero survive sharing.**
- Independent clipping can compute first bit, last bit and penultimate bit. Its six assignments are permutations of that one set.
- The composite bank covers three different sets. Modulus 6 computes the last bit, 10 computes parity, and 9 can compute the penultimate bit, divisibility by three or a ones count divisible by three, depending on the shared weights.

Each row below is one complete shared network. A neuron stores (weight on cell 0, weight on cell 1, offset for 0, offset for 1). The [tests](../../tests/test_two_cell_capacity.py) verify all three assignments over every nonempty string.

| Task under 9 | Cell 0 | Cell 1 |
|---|---|---|
| Penultimate bit | (3, 3, 0, −4) | (−3, −3, −2, −4) |
| Binary value divisible by three | (−3, −2, −2, −4) | (0, −1, 0, −3) |
| Ones count divisible by three | (−3, 2, −2, −4) | (0, 1, 0, −2) |

**Decision.** Stop scaling this design on the strength of its raw capacity. Both fixed banks fail the 2× and ordered named-task hurdles. The composite bank's broader coverage by task set is a separate result. The change from Experiment 1 also changes weight precision and the independent baseline, so we cannot attribute the reversal to adding a neuron alone. This experiment measures neither training nor inference speed.

## Exact enumeration

Each model is a deterministic finite automaton with at most 16 states. Visit reachable states in breadth-first order with 0 before 1. Detect constants from the outputs on all reachable edges, including any return to reset. All machines use the same rejecting start, so the empty word cannot split two otherwise identical functions.

Refine accepting and rejecting classes by the two successor classes until stable. Number the classes by their first access in breadth-first order. The resulting two destinations per class and acceptance mask fit in 18 bytes. Sorting the full keys gives exact function IDs across slots. Discard constants and repeated functions, then sort and deduplicate triples. Search keys and temporary transition tables belong to the enumerator. They are absent from the model, which stores 11 scalars with fixed selectors or 24 independent scalars.

Each fixed bank covers 16,777,216 weight assignments. Independent choices factor into a single exhaustive slot search of 4,096 networks (256 for binary) and an exact ordered product. A separate product-state search reproduced the full named coverage of both modular banks. The included tests compare against product-state equivalence on both independent spaces and all 3⁸ assignments per bank using coefficients −1, 0, 1.

## Reproduce

Run from the repository root with C++17. Allow about 1.5 GB for the full search. The tests also use the project's Python environment.

```sh
mkdir -p runs
out=$(mktemp -d runs/experiment-02.XXXXXXXX)
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/two_cell_capacity.cpp -o "$out/capacity"
"$out/capacity" > "$out/summary.csv"
cmp results/02-two-cell-capacity/summary.csv "$out/summary.csv"
uv run --frozen python -m unittest discover -s tests -v
```
