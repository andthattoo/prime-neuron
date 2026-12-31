# Experiment 5 — Matched 36-bit controls, task scaling and two-cell latency

**Changing the modulus beats every matched ≤36-bit non-modular control on capacity and named tasks, pays a 1.57×–2.23× per-bit runtime division penalty, and hits a hard zero-coverage ceiling at four tasks.**

Earlier two-cell comparisons paired selectable moduli against independent saturating networks only. That left open whether the capacity gain actually required changing the modulus, or whether conventional multi-task sharing—additive task biases, task-specific readout heads or division-free `mod 4` (`& 3`) wraparound—could do the same work faster.

[Protocol](protocol.md) · [Exact counts](summary.csv) · [Witnesses](witnesses.csv) · [K-task scaling](scaling.csv) · [Latency trials](latency.csv) · [Enumerator](../../tools/matched_controls.cpp) · [Latency benchmark](../../tools/two_cell_latency.cpp)

## Twelve models at at most 36 stored bits

Every model uses two coupled two-bit cells (`4` active state bits), resets to `(0, 0)` and is evaluated over all nonempty binary words by exact DFA minimization. Under `& 3`, weights differing by `4` are equivalent, leaving `28` effective bits (`16` trunk + `12` task); `mod4_task_input` spends `8` shared bits on `W` and `8` bits per task on `E` (`32` active bits). Readout-head arms use a dedicated pre-input start node during minimization so an accepting `(0, 0)` post-input state never splits equivalent nonempty-word functions.

| Arm | Bits (eff.) | Distinct functions | Ordered triples | vs `independent_clip` | Individual named / 9 | Named sets / 84 | Successful trunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_mod` | 36 (36) | 72,423,857 | 19,139,455,800 | 12.04× | 9 | 15 | 515 / 2²⁴ |
| `offset_mod` (`LATEST_DESIGN`) | 36 (36) | 64,466,484 | 12,562,643,736 | 7.90× | 9 | 15 | 449 / 2²⁴ |
| `independent_clip` | 36 (36) | 1,168 | 1,589,323,296 | 1.00× | 3 | 1 | — |
| `independent_mod4_mask` | 36 (36) | 905 | 738,762,360 | 0.46× | 3 | 1 | — |
| `clip_bias` | 36 (36) | 578,658 | 433,610,058 | 0.27× | 5 | 1 | 6 / 2²⁴ |
| `clip_quad_head` | 36 (36) | 1,510,056 | 287,812,536 | 0.18× | 9 | 0 | 0 / 2²⁴ |
| `clip_linear_head` | 36 (36) | 1,270,789 | 177,059,082 | 0.11× | 9 | 0 | 0 / 2²⁴ |
| `mod4_task_input` | 32 (32) | 2,549 | 165,814,842 | 0.10× | 3 | 1 | 24 / 256 |
| `independent_mod4_sign` | 36 (36) | 478 | 108,530,856 | 0.07× | 2 | 0 | — |
| `mod4_quad_head` | 36 (28) | 79,184 | 20,898,792 | 0.01× | 3 | 0 | 0 / 2¹⁶ |
| `mod4_linear_head` | 36 (28) | 2,549 | 783,366 | 0.0005× | 3 | 1 | 576 / 2¹⁶ |
| `mod4_bias` | 36 (28) | 2,549 | 586,014 | 0.0004× | 3 | 0 | 0 / 2¹⁶ |

### Why conventional sharing and `& 3` wraparound fall short

- **Pure `mod 4` (`& 3`) recurrences are affine over $\mathbb{Z}_4^2$.** Every `& 3` recurrence with fixed `h[0] >= 2` readout (`mod4_bias`, `mod4_task_input`, `independent_mod4_mask`) produces at most `2,549` distinct functions and covers only three named tasks (`parity`, `last`, `penultimate`). Because the same matrix `W` multiplies the state on both `0` and `1` without saturation or non-multiple-of-4 threshold jumps, no choice of `W` and `E` over $\mathbb{Z}_4$ can implement absorbing latches (`first`, `contains01`, `contains11`) or input-conditional 3-cycles (`divisible3`, `ones_mod3`). When `p` is not a multiple of `4`, `(z mod p) mod 4` injects piecewise threshold offsets `−⌊z / p⌋ (p mod 4) (mod 4)` that break $\mathbb{Z}_4$-linearity and unlock all nine tasks.
- **Task readout heads cannot reconfigure a 16-state transition graph.** Adding a four-bit readout head to a shared `clamp` trunk (`clip_quad_head`, `clip_linear_head`) raises single-task coverage from `3` to all `9` named tasks, yet **zero** three-task named sets survive sharing (and at most `5` two-task pairs). One fixed 16-state `clamp` transition graph cannot simultaneously maintain three incompatible state equivalence relations in four state bits. Changing `p` rewrites the transition graph per task.
- **Removing redundant selector codes adds 52.35% raw capacity, not new named sets.** Replacing `p = 2 + c` (`offset_mod`, which spends five codes on constant `p = 2` and `p = 8, 12, 16` duplicates of `p = 4`) with the arithmetic decoder `p = 4` for `c = 0` else `c + 2 + ⌊(c + 1) / 3⌋` (`dense_mod`) lifts ordered triples to `19,139,455,800` (`12.04×` independent clip) and successful trunks from `449` to `515`, while realizing the exact same `15` named three-task sets.

## Hard ceiling at four named tasks

To test whether shared 24-bit weights amortize further as more four-bit task selectors are added (`24 + 4K` bits vs `12K` independent bits), [scaling.csv](scaling.csv) records exact named-set survival for `K = 1…9`:

| Arm | `K = 1` (/ 9) | `K = 2` (/ 36) | `K = 3` (/ 84) | `K = 4` (/ 126) | Trunks with `K >= 4` |
|---|---:|---:|---:|---:|---:|
| `offset_mod` | 9 | 23 | 15 | **0** | 0 / 16,777,216 |
| `dense_mod` | 9 | 23 | 15 | **0** | 0 / 16,777,216 |
| `clip_bias` | 5 | 6 | 1 | **0** | 0 / 16,777,216 |
| `clip_quad_head` / `clip_linear_head` | 9 | 5 | 0 | **0** | 0 / 16,777,216 |
| `mod4_linear_head` / `mod4_task_input` | 3 | 3 | 1 | **0** | 0 |

Although `dense_mod` can generate up to `16` distinct nonconstant functions from one 24-bit weight matrix, **not one of the 16,777,216 weight matrices supports four distinct named tasks simultaneously**. At two cells, useful multi-task amortization peaks at `K = 3` and drops to zero at `K = 4`.

## Two-cell runtime inference cost

Measured on Apple Silicon (`arm64`, Apple clang 17 at `-O3`), 21 trials after warmup, `1,024` random models × `1,024`-bit words × `3` slots per model, with no uncounted transition caches ([latency.csv](latency.csv)):

| Arm | Kernel | Median ns / slot-bit | Median µs / 3-task word | Paired vs `independent_clip` |
|---|---|---:|---:|---:|
| `mod4_linear_head` | `single_pass` (shared trunk run once) | 0.85 | 2.61 | 0.23× |
| `clip_linear_head` | `single_pass` (shared trunk run once) | 1.22 | 3.73 | 0.33× |
| `mod4_bias` | `direct` (`& 3`, 3 passes) | 2.55 | 7.84 | 0.70× |
| `mod4_task_input` | `direct` (`& 3`, 3 passes) | 2.55 | 7.85 | 0.70× |
| `independent_mod4_sign` | `direct` (`& 3`, 3 passes) | 2.58 | 7.91 | 0.71× |
| `clip_bias` | `direct` (`clamp`, 3 passes) | 3.64 | 11.17 | 1.00× |
| `independent_clip` | `direct` (`clamp`, 3 passes) | 3.65 | 11.20 | 1.00× |
| `offset_mod` | `switch_div` (16-way specialized `% P`) | 4.26 | 13.08 | 1.17× |
| `dense_mod` | `switch_div` (16-way specialized `% P`) | 4.99 | 15.32 | 1.37× |
| `offset_mod` | `runtime_div` (variable `z % p`) | 5.70 | 17.50 | 1.57× |
| `dense_mod` | `runtime_div` (variable `z % p`) | 5.74 | 17.63 | 1.57× |

True runtime division (`z % p`) costs **1.57×** as much per bit as `independent_clip`, **2.23×** as much as division-free `& 3` (`mod4_bias`), and **6.70×** as much per three-task query as a single-pass `& 3` readout head. Dispatching to compile-time specialized loops (`switch_div`) trims the penalty against `independent_clip` to **1.17×** (`offset_mod`) and **1.37×** (`dense_mod`), because the compiler replaces variable integer division with reciprocal multiply-shifts. Because mutating `p` alters the state trajectory, selectable-modulus models must still execute one full recurrent pass per queried task.

## Reproduce

Run from the repository root with a C++17 compiler and the project's Python 3.11 environment.

```sh
mkdir -p runs
out=$(mktemp -d runs/experiment-05.XXXXXXXX)
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/matched_controls.cpp -o "$out/controls"
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/two_cell_latency.cpp -o "$out/latency"
"$out/controls" --self-test
"$out/latency" --self-test
"$out/controls" "$out/witnesses.csv" "$out/scaling.csv" > "$out/summary.csv"
cmp results/05-matched-controls/summary.csv "$out/summary.csv"
cmp results/05-matched-controls/witnesses.csv "$out/witnesses.csv"
cmp results/05-matched-controls/scaling.csv "$out/scaling.csv"
"$out/latency" > "$out/latency.csv"
uv run --frozen python -m unittest discover -s tests -v
```
