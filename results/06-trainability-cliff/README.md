# Experiment 6 — General trainability beyond exhaustive pruning

**Four-cell modular weight sharing contains exact 88-bit four-task solutions, yet general optimizers recovered zero of 126 sets (`0 / 1,134` runs). Spending the same 88 bits on four unshared 22-bit modular networks solved 17 sets (`39 / 378` runs) in under half the compute.**

Experiments 3 and 4 relied on a two-cell constraint solver that observed cell 0 directly and enumerated all four states of cell 1. To test whether shared-modulus networks remain learnable once exhaustive pruning is impossible, we scaled to **four coupled cells (`88` stored bits, `2⁷²` shared weight matrices)** on **`K = 4` simultaneous tasks**—where two-cell models had `0 / 126` representational coverage—and pitted three general optimizers (`random`, `anneal`, `grad_ste`) across shared modular, conventional shared and unshared architectures under an identical `2²⁵ = 33,554,432` scalar-update cap.

[Protocol](protocol.md) · [Summary](summary.csv) · [Constructive 4-task witnesses](existence_witnesses.csv) · [Frozen runs](frozen.csv.gz) · [Solver and verifier](../../tools/trainability_cliff.cpp) · [Tests](../../tests/test_trainability_cliff.py)

## Constructive existence versus learnability

Before running stochastic search, a structured block-coupling check extended Experiment 5's two-cell `dense_mod` witnesses with a third coupled cell (`w02` in `{-4, 3}`). Because `-4 * h[2] ≡ 0 (mod 4)` and `3 * h[2] ≡ 0 (mod 3)`, those cross-weights act as modulus-selective gates that stay silent on `p = 4` or `p = 3` while activating cell 2 under other moduli.

This constructively produced exact 88-bit `dense_mod_4c` witnesses verified over **all nonempty binary strings** ([existence_witnesses.csv](existence_witnesses.csv)), including `{parity, first, last, penultimate}` (`p = 10, 14, 5, 4`) and `{parity, first, last, divisible3}` (`p = 6, 10, 9, 3`). **Four-task solutions exist in `dense_mod_4c`; failure to recover them is strictly an optimization failure.**

## Results across all 126 four-task sets (3 seeds, 378 panels per row)

Each run saw only four anonymous `254`-bit columns (all nonempty strings of lengths `1–7`, `1,016` labels) and stopped early on zero training error. Every zero-error training fit (`109 / 109` across all arms) generalized without counterexample to all nonempty binary strings.

| Arm (88 stored bits) | Optimizer | Exact 4/4 panels (/ 378) | Distinct sets (/ 126) | Exact slots (/ 1,512) | Mean bit error (/ 1,016) | Median updates |
|---|---|---:|---:|---:|---:|---:|
| `dense_mod_4c` (shared 4-cell) | `random` | 0 | 0 | 224 | 236.62 | 33,554,416 |
| `dense_mod_4c` (shared 4-cell) | `anneal` | **0** | **0** | 247 | 199.76 | 33,554,416 |
| `dense_mod_4c` (shared 4-cell) | `grad_ste` | 0 | 0 | 155 | 272.99 | 33,552,384 |
| `clip_bias_4c` (shared 4-cell) | `random` | 0 | 0 | 250 | 188.03 | 33,554,416 |
| `clip_bias_4c` (shared 4-cell) | `anneal` | 0 | 0 | 469 | 129.94 | 33,554,416 |
| `clip_bias_4c` (shared 4-cell) | `grad_ste` | 0 | 0 | 293 | 164.45 | 33,552,384 |
| `clip_head_4c` (shared 4-cell) | `random` | 0 | 0 | 306 | 181.72 | 33,554,416 |
| `clip_head_4c` (shared 4-cell) | `anneal` | 0 | 0 | **548** | **120.63** | 33,554,416 |
| `clip_head_4c` (shared 4-cell) | `grad_ste` | 0 | 0 | 464 | 153.01 | 33,554,416 |
| `independent_clip_22b` (4 × 2-cell) | `random` | 2 | 1 | 681 | 109.02 | 19,656,552 |
| `independent_clip_22b` (4 × 2-cell) | `anneal` | **15** | **5** | 840 | 93.03 | 17,132,808 |
| `independent_clip_22b` (4 × 2-cell) | `grad_ste` | 9 | 5 | 732 | 114.78 | 17,950,688 |
| `independent_mod_22b` (4 × 2-cell) | `random` | 28 | 14 | 872 | 42.84 | 17,260,316 |
| `independent_mod_22b` (4 × 2-cell) | `anneal` | **39** | **17** | **977** | **31.14** | **13,797,280** |
| `independent_mod_22b` (4 × 2-cell) | `grad_ste` | 16 | 7 | 834 | 56.15 | 17,689,068 |

## What the optimization cliff reveals

1. **Shared modular weights lack a climbable multi-task landscape.** On conventional shared saturating trunks (`clip_head_4c`, `clip_bias_4c`), both simulated annealing (`+79%` and `+88%` exact slots over `random`) and BPTT with straight-through quantization (`+52%` and `+17%`) climbed informative loss gradients. On `dense_mod_4c`, simulated annealing barely edged out uniform random sampling (`247` vs `224` slots, `0` four-task panels), while BPTT using exact Gaussian-smoothed periodic Fourier derivatives of `((z mod p) & 3)` performed **worse than random guessing** (`155` slots, `272.99` mean error). Because `±1` weight steps shift `(z mod p) & 3` across wrap boundaries differently under four concurrent moduli, multi-task gradients interfere destructively.
2. **Modular cells shine when unshared; saturating cells cover the complementary tasks.** Splitting the exact same 88 bits into four independent 22-bit two-cell modules eliminated cross-task interference and cut per-bit inference width in half. Under `anneal`, `independent_mod_22b` solved `100.0%` of `parity`, `last`, `penultimate` and `divisible3` slots, `99.4%` of `ones_mod3` and `80.4%` of `first` (`17` four-task sets), missing `contains01` and `contains11`. Conversely, `independent_clip_22b` solved `100.0%` of the five latch/shift tasks (`first`, `last`, `penultimate`, `contains11`, `contains01` — all `5` of their four-task subsets) and `0.0%` of the three counting tasks.
3. **Decision.** Per the [protocol](protocol.md#decision-rule), discrete shared-weight modulus switching fails the scalable trainability hurdle beyond two cells. Keep the two-cell 36-bit model in [LATEST_DESIGN.md](../../LATEST_DESIGN.md) as the boundary where pruned discrete synthesis works, and stop scaling discrete `(z mod p) & 3` weight sharing to wider networks.

## Reproduce

Run from the repository root with a C++17 compiler and the project's Python 3.11 environment.

```sh
mkdir -p runs
out=$(mktemp -d runs/experiment-06.XXXXXXXX)
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/trainability_cliff.cpp -o "$out/cliff"
"$out/cliff" --self-test
"$out/cliff" existence results/05-matched-controls/witnesses.csv "$out/existence.csv"
cmp results/06-trainability-cliff/existence_witnesses.csv "$out/existence.csv"
"$out/cliff" run "$out/frozen.csv" "$out/summary.csv" 8
cmp results/06-trainability-cliff/summary.csv "$out/summary.csv"
gzip -dc results/06-trainability-cliff/frozen.csv.gz | cmp - "$out/frozen.csv"
uv run --frozen python -m unittest discover -s tests -v
```
