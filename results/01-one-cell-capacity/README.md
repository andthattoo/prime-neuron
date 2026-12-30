# Experiment 1 — Can three moduli represent more functions in 36 bits?

**Yes for raw capacity. The evidence for requiring primes is weak.** With one two-bit cell, the fixed prime bank can express 16.18 times as many ordered triples as the strongest clipped baseline. It covers just one set of three tasks from our nine named targets. Direct arithmetic took 1.59 times as long per input bit as independent clipping. A follow-up across all eligible banks found a composite bank covering eight named sets, while every prime bank covered at most one.

[Four-arm protocol and decision rule](protocol.md) · [Exact counts](summary.csv) · [Target membership](tasks.csv) · [Weights](witnesses.csv) · [Timing trials](latency.csv)

## Four models at equal storage

Each model answers one question per pass. An ordered triple lists the functions in slots 0, 1 and 2. The three functions must all be different and nonconstant. Two settings with identical behavior on every nonempty binary string count once. The union column counts individual functions across all slots. Named triples draw from the original nine tasks.

| One-cell family | Per-slot functions | Union | Distinct triples | Named / 504 | Named sets / 84 | Direct ns/bit |
|---|---:|---:|---:|---:|---:|---:|
| Prime 5, 7, 11 | 71, 205, 542 | 572 | 3,322,367 | 2 | 1 | 3.50 |
| Composite 6, 9, 10 | 71, 328, 269 | 529 | 109,372 | 1 | 1 | 3.26 |
| Shared clip with task biases | 66, 66, 66 | 66 | 1,032 | 0 | 0 | 2.20 |
| Independent four-bit clip | 60, 60, 60 | 60 | 205,320 | 0 | 0 | 2.21 |

The prime family cleared the proposed 2× count threshold and beat clipping on ordered named triples. Its extra assignment versus composites swaps parity and the last bit. All three modular successes in the primary comparison use **parity, last bit and penultimate bit**. The clipped families individually express only last bit and contains 11. A zero in their named-triple column follows from having fewer than three named functions. Clipping a scalar affine state forces both symbol updates to share the same direction of monotonicity. These are narrow baselines.

**Example.** Set (w, E[0], E[1]) to (−119, −55, −43). Begin at h = 0 and apply `h = ((w*h + E[bit]) % p) & 3` with a nonnegative remainder. Read out `h >= 2`. These same bytes compute odd parity under 5, the last bit under 7 and the penultimate bit under 11. For `1011` the answers are 1, 1 and 1. For `110` they are 0, 0 and 1. Each retrieved triple in the CSV has its own coefficient tuple.

### Effect of sharing

For each family, take the Cartesian product of its three individual function sets and remove repeated-function triples. This gives a ceiling if slots could choose completely separate weights. For the three shared families, those extra weights would exceed the 36-bit budget. The ratio isolates how much of that family's potential remains under the sharing restriction.

| Family | Independent-choice ceiling | Fraction realizable |
|---|---:|---:|
| Prime | 7,849,930 | 42.32% |
| Composite | 6,229,681 | 1.76% |
| Shared clip | 274,560 | 0.38% |
| Independent clip | 205,320 | 100% |

### Readout limits and ambiguity

Two targets are impossible for **any** transition table with this reset and readout. Binary divisibility by three and a ones count divisible by three both require two different rejecting remainder states and a third rejecting start state. The start must behave like remainder zero on future bits, and it already rejects because h starts at zero. Only states 0 and 1 reject. Even ignoring the empty string, neither other rejecting state can be that start because a continuation distinguishes it. Seven individually feasible targets leave 210 ordered triples before restricting the neural update. We keep 504 as the original denominator.

A Boolean readout cannot return an entire count modulo three. With residues 0, 1 and 2 as the chosen positive class, respectively, the prime bank supports 2, 12 and 8 named assignments. The composite bank supports 1, 2 and 2. Both clipped arms remain at zero. [All variants](variants.csv)

## Follow-up after the primary results

The least common multiple of 5, 7 and 11 is 385. All 256 choices of one signed byte have different joint residues. For 6, 9 and 10 the period is 90. Just 90³ = 729,000 joint residue configurations remain before collapsing equivalent functions. The original comparison confounds primality, common factors, modulus size and the interaction with the final two-bit projection.

We [checked all 20 all-prime and 56 all-composite banks](banks.csv) of three distinct selectors in 2–15. We count each sorted bank once because permuting the bank only relabels the slots. Mixed banks are outside this check. The maximum raw count and maximum ordered target count within each family happened to coincide at the following banks.

| Bank | Distinct triples | Individual named tasks | Named assignments | Named sets |
|---|---:|---:|---:|---:|
| 7, 11, 13 | 5,144,955 | 3 | 4 | 1 |
| 9, 14, 15 | 4,128,077 | 6 | 18 | 8 |

In the second bank, modulus 14 adds first bit, contains 01 and contains 11 to the three standard skills. The figures are coverage across models. Each individual model still provides exactly three slots. [Weights for every named assignment in the sweep](banks_witnesses.csv)

This exploratory sweep changes the case for choosing primes. Its best raw counts differ by 1.25×, far less than the original 30.38× gap. Larger counts alone say little about learning, compression of a real workload or language modeling. We would keep modular sharing as a small research hypothesis and drop a prime-only restriction. No training or test data were involved.

## How exact enumeration works

- **Equivalent functions.** Each of 65,536 possible transition tables has eight two-bit entries. After either first symbol, two candidate machines together have at most eight states. Starting with the accepting and rejecting partition, each strict refinement adds at least one class. At most six refinements separate all distinguishable states. Thus outputs on the 254 strings of lengths 1–7 completely characterize the functions, including the named rules which each admit at most four abstract states. There are 13,294 classes including both constants. The [tests](../../tests/test_mod_capacity.py) independently minimize every table and check that the partitions agree.
- **Modular families.** Enumerate all 16,777,216 byte triples per fixed bank. Derive the three function IDs and deduplicate their ordered tuples. Each bank uses six stored scalars including the fixed 4-bit selectors. The exploratory sweep can stop after one full joint residue period per coefficient if shorter than a byte.
- **Clipped families.** Each has 2³⁶ = 68,719,476,736 legal configurations. For the shared arm, merge input embeddings with identical transitions at every bias for a fixed w. For each remaining (w, E[0], E[1]), collect the set over the 16 biases. The exact ordered product of that set with itself three times represents all independent bias choices for this same triple. Union the products. For the independent arm, enumerate all 4,096 single-slot models and take the threefold product of the resulting functions. These factorizations cover every legal model without iterating all 68.7 billion bundles. Storage is six or nine scalars respectively.
- **Verification.** A separate one-off C++ enumeration reproduced the main nonconstant counts and the two leading banks. The included C++ program measures latency only. The retained tests also explore reachable pairs of each saved model and its target automaton, checking every continuation. SHA-256 in the summary covers the sorted valid triples packed as little-endian uint64 values with slot IDs at shifts 32, 16 and 0. The IDs are assigned by lexicographic order of big-bit-order packed output signatures in length then binary order. Hashes are for reproducibility only. Equality uses the full signatures.

## Latency

Apple silicon M1 Max, Apple clang 21, C++17 at -O3. One warmup followed by 21 trials. Each trial uses 1,024 models on 1,024-bit random inputs, three separate slot passes per model, and randomized arm and kernel order. All families share the input words. Byte arms share the byte draws. Direct inference specializes fixed moduli and folds biases into the two embeddings before timing. It times slot dispatch, the scalar loop, the final decision and a checksum. Median times are in the main table. The median paired prime / independent ratio was 1.59. No speed threshold was fixed in advance.

All four can also compile their updates into identical eight-entry lookup kernels. Median times were 1.85, 1.82, 1.82 and 1.82 ns/bit in table order. The implementation adds **24 bytes of cache per model** using one byte per destination. Both kernels use unpacked parameters. Initialization and cache construction are excluded. Checksums agree between direct and cached passes. The 36 bits describe a logical model encoding. Equal latency with a cache does not establish equal execution cost at that storage limit. Only the original four arms were timed.

## Reproduce locally

Run from the prime-neuron root with Python 3.11, NumPy 2.4.6 and clang++. Use a fresh output path. [Enumerator](../../prime_neuron/mod_capacity.py) · [Bank sweep](../../prime_neuron/mod_capacity_banks.py) · [CPU benchmark](../../tools/cell_latency.cpp)

```sh
mkdir -p runs
out=$(mktemp -d runs/experiment-01.XXXXXXXX)/results
uv run --frozen python -m prime_neuron.mod_capacity --out "$out"
uv run --frozen python -m prime_neuron.mod_capacity_banks --out "$out/banks.csv"
for name in summary tasks variants witnesses banks banks_witnesses
do
  cmp "results/01-one-cell-capacity/$name.csv" "$out/$name.csv" || exit 1
done
clang++ -O3 -std=c++17 -Wall -Wextra -pedantic tools/cell_latency.cpp -o "$out/latency"
"$out/latency" --self-test
"$out/latency" > "$out/latency.csv"
uv run --frozen python -m unittest discover -s tests -p 'test_mod_capacity.py'
```
