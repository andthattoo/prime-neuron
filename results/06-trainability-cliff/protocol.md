# Experiment 6 — General trainability beyond exhaustive pruning

Experiments 3 and 4 fit two-cell modular models using a bespoke constraint solver that relied on cell 0 being directly observed and cell 1 having only four states. Experiment 5 showed that two-cell models hit an absolute zero-coverage wall at `K = 4` named tasks across all `2²⁴` shared weight matrices.

This final decision experiment increases network width to **four coupled cells (`88` stored bits)** on **`K = 4` simultaneous tasks**, where exhaustive search (`2⁷² ≈ 4.72 × 10²¹` shared weight matrices) and single-cell backward state-subset pruning (`2⁶⁴` hidden subsets) are infeasible. It pits general-purpose discrete and gradient-based optimizers—with **no architecture-specific backward pruning**—across shared modular networks, matched conventional shared networks, and matched unshared two-cell networks at equal storage and equal scalar-update budgets.

## Five 88-bit architectures on four tasks

Every model stores **88 logical bits** (`22` bits per task), resets active cell states to zero before each nonempty binary word, and updates coupled two-bit cells simultaneously from the previous state.

| Arm | Stored bits | Shared trunk | Per-task parameters (`K = 4`) | Recurrence `h'[i]` | Readout |
|---|---:|---|---|---|---|
| `dense_mod_4c` | 88 | 4 cells: 24 signed 3-bit `W, E` in `-4…3` (`72b`) | 4-bit `c`, `p = 4` if `c = 0` else `c + 2 + (c + 1) // 3` (`16b`) | `(z[i] mod p) mod 4` | `h[0] >= 2` |
| `clip_bias_4c` | 88 | 4 cells: 24 signed 3-bit `W, E` in `-4…3` (`72b`) | 4-bit `c`, `b[i] = +2` if `(c >> i) & 1` else `-2` (`16b`) | `clip(z[i] + b[i], 0, 3)` | `h[0] >= 2` |
| `clip_head_4c` | 88 | 4 cells: 24 signed 3-bit `W, E` in `-4…3` (`72b`) | 4-bit routing mask `c`, `u[i] = (c >> i) & 1` (`16b`) | `clip(z[i], 0, 3)` | `sum_i u[i]*(2*h[i]-3) >= 0` (`0` if `c = 0`) |
| `independent_clip_22b` | 88 | None (`4` separate 2-cell nets, `22b` each) | `w00,w01,e00,e01,w10,w11` in `-4…3` (`18b`), `e10,e11` in `-2…1` (`4b`) | `clip(z[i], 0, 3)` | `h[0] >= 2` |
| `independent_mod_22b` | 88 | None (`4` separate 2-cell nets, `22b` each) | `W` in `-2…1` (`8b`), `e0` in `-4…3` (`6b`), `e1` in `-2…1` (`4b`), 4-bit `dense_mod` `c` (`4b`) | `(z[i] mod p) mod 4` | `h[0] >= 2` |

## Constructive existence check before optimization

Before testing general optimizers, verify mathematically whether `dense_mod_4c` actually contains exact 88-bit solutions for `K = 4` named tasks (breaking Experiment 5's two-cell `0 / 126` ceiling), by checking block-coupled embeddings and recording at least one verified witness if one exists. Existence without general learnability isolates an optimization cliff from a representational impossibility.

## Three general optimizers at equal scalar-update budget

Each training run receives only the four anonymous `254`-bit label columns for all nonempty binary words of lengths `1–7` (`1,016` binary labels total) and a random seed. No task names, reference automata, or backward hidden-state viability tables are used. Every four-task fit is capped at **`2²⁵ = 33,554,432` scalar cell updates** (`8,388,608` four-cell step equivalents, matching Experiment 3's step budget scaled from 2 to 4 cells; independent four-slot arms receive `2²³ = 8,388,608` scalar cell updates per slot). Any run reaching `0 / 1,016` training bit errors stops immediately. Otherwise it freezes the lowest-error 88-bit model encountered.

1. **`random` (Zero-landscape baseline).** Propose uniform random quantized trunk weights, pick the minimum-error 4-bit selector per task across the 254-word tree, and retain the best model.
2. **`anneal` (General discrete local search).** Simulated annealing with 1- and 2-weight `±1` / row mutations, geometric cooling and stagnant-chain restarts, minimizing total Hamming disagreements across the `1,016` labels while updating optimal task selectors.
3. **`grad_ste` (Gradient-based BPTT + Straight-Through Estimator).** Full-tree Backpropagation Through Time with Adam (`lr = 0.15`) over continuous latent weights quantized on the forward pass, using leaky-clip derivatives for `clamp` and exact Gaussian-smoothed periodic Fourier derivatives of `((z mod p) & 3)` and `1[((z mod p) & 3) >= 2]` on `R / pZ` for modular arms, with periodic selector refresh and stagnant restarts.

## Benchmark panel and exact infinite-horizon verification

Test **all `C(9, 4) = 126` unordered four-task combinations** from the nine named tasks across **three paired seeds** (`378` four-task panels per arm-optimizer pair, `5,670` total fits). Freeze all fitted 88-bit models before verification.

Verify every frozen slot function over **all nonempty binary strings** by reachable product-state search against the minimal reference automaton (`<= 256 × 5` product states for 4-cell arms, `<= 16 × 5` for 2-cell arms). Report:
- **Exact 4-of-4 panel solves** (all four assigned tasks exact on every nonempty binary word) and **distinct solved sets out of 126**.
- **Exact individual task fits** (out of `378 × 4 = 1,512` task slots).
- **Mean training bit error** (out of `1,016` labels) and **median scalar updates**.

## Decision rule

`dense_mod_4c` passes the scalable trainability test only if `anneal` or `grad_ste` substantially outperforms `random` on `dense_mod_4c` **and** solves strictly more of the `126` four-task sets than every matched 88-bit conventional control (`clip_head_4c`, `clip_bias_4c`, `independent_clip_22b`) and unshared modular control (`independent_mod_22b`). If `dense_mod_4c` has valid four-task solutions in weight space yet general optimizers recover fewer sets than equal-bit conventional or unshared baselines, conclude that discrete modular weight sharing hits an optimization/interference cliff beyond two cells and stop scaling the discrete design.
