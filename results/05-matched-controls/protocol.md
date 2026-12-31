# Experiment 5 — Matched 36-bit controls, task scaling and two-cell latency

Does changing the modulus still increase useful computational capacity when conventional baselines receive the same multi-task sharing structure, non-monotone wraparound or task-specific readout heads, and when two-cell runtime division is timed directly?

Retain the [two-cell state budget, nine named targets and exact equivalence rules](../02-two-cell-capacity/protocol.md). Every model has two coupled two-bit cells (`4` active state bits), resets to `(0, 0)` before reading a nonempty binary word, updates both cells simultaneously from the previous state and uses at most **36 stored model bits**. Evaluate equivalence over **all nonempty binary words**, including leading zeros, by exact deterministic finite automaton minimization. Verify all saved witnesses independently by reachable product-state search.

## Twelve models at at most 36 stored bits

Let `z[i] = W[i,0] * h[0] + W[i,1] * h[1] + E[i,x]` for cell `i` in `{0, 1}` and input bit `x` in `{0, 1}`. Shared-trunk arms with 24-bit trunks store eight signed three-bit integers in `-4…3` and three four-bit task codes `c` in `0…15` (`24 + 3 × 4 = 36` bits). Under bitwise `& 3` (`mod 4`), weights differing by `4` produce identical transitions, collapsing the 24-bit trunk to `16` effective bits (`28` effective bits total). We therefore also test a 32-bit `& 3` sharing layout (`mod4_task_input`) that spends `8` shared bits on `W` in `0…3` and `8` bits per slot on task-specific input offsets `E` in `0…3`.

| Arm | Stored bits (effective) | Shared parameters | Per-slot parameters | Recurrence `h'[i]` | Readout |
|---|---:|---|---|---|---|
| `offset_mod` | 36 (36) | 8 signed 3-bit `W, E` | 4-bit `c`, `p = 2 + c` (`2…17`) | `(z[i] mod p) mod 4` | `h[0] >= 2` |
| `dense_mod` | 36 (36) | 8 signed 3-bit `W, E` | 4-bit `c`, `p = 4` if `c = 0` else `c + 2 + (c + 1) // 3` | `(z[i] mod p) mod 4` | `h[0] >= 2` |
| `clip_bias` | 36 (36) | 8 signed 3-bit `W, E` | `b0 = (c & 3) - 2`, `b1 = (c >> 2) - 2` | `clip(z[i] + b[i], 0, 3)` | `h[0] >= 2` |
| `clip_quad_head` | 36 (36) | 8 signed 3-bit `W, E` | 4-bit truth table `c` on `q = (h[0]>=2) + 2*(h[1]>=2)` | `clip(z[i], 0, 3)` | `(c >> q) & 1` |
| `clip_linear_head` | 36 (36) | 8 signed 3-bit `W, E` | `u0 = (c & 3) - 2`, `u1 = (c >> 2) - 2` | `clip(z[i], 0, 3)` | `u0*(2*h[0]-3) + u1*(2*h[1]-3) >= 0` |
| `mod4_bias` | 36 (28) | 8 2-bit `W, E` (`mod 4`) | `b0 = c & 3`, `b1 = (c >> 2) & 3` | `(z[i] + b[i]) & 3` | `h[0] >= 2` |
| `mod4_quad_head` | 36 (28) | 8 2-bit `W, E` (`mod 4`) | 4-bit truth table `c` on `q = (h[0]>=2) + 2*(h[1]>=2)` | `z[i] & 3` | `(c >> q) & 1` |
| `mod4_linear_head` | 36 (28) | 8 2-bit `W, E` (`mod 4`) | `u0 = c & 3`, `u1 = (c >> 2) & 3` | `z[i] & 3` | `((u0*h[0] + u1*h[1]) & 3) >= 2` |
| `mod4_task_input` | 32 (32) | 4 2-bit `W` (`0…3`) | 4 2-bit `E[slot]` (`0…3`, 8 bits/slot) | `(W[i]*h + E[slot,i,x]) & 3` | `h[0] >= 2` |
| `independent_clip` | 36 (36) | None | Per slot: 4 signs `W` (`±1`), 4 2-bit `E` (`0…3`) | `clip(z[i], 0, 3)` | `h[0] >= 2` |
| `independent_mod4_sign` | 36 (36) | None | Per slot: 4 signs `W` (`±1`), 4 2-bit `E` (`0…3`) | `z[i] & 3` | `h[0] >= 2` |
| `independent_mod4_mask` | 36 (36) | None | Per slot: 4 bits `W` (`0, 1`), 4 2-bit `E` (`0…3`) | `z[i] & 3` | `h[0] >= 2` |

Remainders are nonnegative. In readout-head arms, the post-input state `(0, 0)` may accept if the head maps `(0, 0)` to `1`; canonical minimization uses a dedicated pre-input start state so empty-string polarity never splits functions that agree on every nonempty binary word.

## Endpoints

1. **Three-task capacity (`summary.csv`, `witnesses.csv`).** Count distinct unordered sets and ordered triples of pairwise different nonconstant functions across the family, distinct unordered sets (out of 84) and ordered triples (out of 504) from the nine named tasks, and the number and fraction of shared trunks supporting at least three distinct named tasks. Save one witness per realized named set.
2. **Multi-task scaling (`scaling.csv`).** For each shared-trunk family and each task count `K` in `1…9`, count how many of the `C(9, K)` named task sets are simultaneously realizable on a single shared trunk (`trunk_bits + selector_bits × K` total bits) and how many shared trunks achieve at least `K` distinct named tasks. Compare against independent 12-bit networks (`12 × K` bits).
3. **Two-cell direct inference cost (`latency.csv`).** Time 21 paired trials (after one warmup) of 1,024 random models on 1,024-bit random words, running three slot queries per model in randomized arm order without uncounted transition caches. For selectable moduli, measure both true runtime variable division (`z % p`) and a 16-way `switch(p)` compile-time specialized dispatch. For readout-head models, measure both three separate single-slot passes and a single shared recurrent pass answering all three slots together.

## Decision rule

Selectable moduli retain a clean capacity-per-bit case at two cells only if `offset_mod` or `dense_mod` strictly exceeds every non-modular ≤36-bit control on named three-task sets and maintains at least a 2× lead in raw ordered triples, while keeping runtime execution overhead explicit. If a division-free `& 3` or conventional bias/head baseline matches or exceeds modular named-task coverage at ≤36 bits and runs faster per bit, attribute the gain to periodic wraparound or task conditioning rather than changing the modulus.
