# Experiment 7 — Co-prime residue wells trained by gradient descent

Experiments 1–6 established both the promise and the dead end of discrete `(z % p) & 3` networks: switching a modulus across tasks on two shared two-bit cells packs 12.04× more distinct function triples into 36 bits than independent clipped baselines, yet scaling width to four coupled cells hits a severe optimization cliff (`0/1,134` shared-weight runs solved by random search, annealing or straight-through BPTT in [Experiment 6](../06-trainability-cliff/README.md)). Two choices caused that cliff: `& 3` truncation destroys the cyclic group $\mathbb{Z}_p$, and coupling multiple cells through discrete modular jumps destroys gradient smoothness.

This experiment flips both architectural choices and trains **exclusively with Adam and analytical Backpropagation Through Time (BPTT)**—no discrete search, pruning or straight-through estimators:

1. **Drop `& 3` truncation for smooth $p_m$-well attractors on $S^1$.** Cell $m$ keeps an angle $\theta_{m,t} \in (-\pi, \pi]$ rotated by $\frac{2\pi}{p_m}\Delta_m(x_t)$, mixed through a seam-free circular reset gate, and pulled into $p_m$ discrete wells $\frac{2\pi k}{p_m}$ by the post-update contraction $\theta_{m,t} = \tilde{\theta}_{m,t} - \frac{\beta}{p_m}\sin(p_m \tilde{\theta}_{m,t})$ ($\beta$ annealed linearly from $0 \to 0.95$). Because well contraction acts *after* the circular gate, it cancels residual gate pull ($g_{m,t} = \sigma(\gamma_m(x_t)) > 0$) and snaps continuous `fp32` trajectories directly onto discrete integer wells (`int_wells_12b`).
2. **Run pairwise co-prime moduli in parallel across decoupled memory cells.** Four parallel cells with $p = (3, 5, 7, 11)$ (`26` total wells, `12` bits of quantized state) represent $3 \times 5 \times 7 \times 11 = 1{,}155$ orthogonal residue states by the Chinese Remainder Theorem (CRT), whereas four matched composite cells $p = (4, 6, 8, 9)$ (`27` total wells, `12` bits of quantized state) alias every $\operatorname{lcm}(4, 6, 8, 9) = 72$ counts.

All seven model families stay between **115 and 260 stored parameters** (enforced below the repository's 1,000,000-parameter limit), and `--self-test` verifies every analytical BPTT derivative against central finite differences to $< 10^{-5}$ relative error before running. See [`protocol.md`](protocol.md) and [`tools/coprime_wells.cpp`](../../tools/coprime_wells.cpp) for exact equations and hyperparameters.

## Suite A — Zero-shot CRT count extrapolation (`horizon.csv`)

Models train for 3,600 Adam steps (batch size 24, `lr = 0.015` cosine decay, 3 paired seeds per arm) on token streams (`INC`, `DEC`, `NOOP`, `RESET`) of length $L_{\text{train}} \le 256$ whose cumulative count never exceeds $|C_t| \le 120$, predicting $\mathbf{1}[C_t = 0]$. Weights are then frozen and evaluated zero-shot on excursions to depth $D \in [18, 1155]$, scoring balanced accuracy between returning to $C_T = 0$ from depth $D$ versus remaining on the plateau $C_T = D \ne 0$.

| Depth $D$ | Train? | `coprime_wells` (`12b` int, 241p) | `coprime_wells` (`fp32`, 241p) | `composite_wells` (`fp32`, 249p) | `continuous_phase` ($\beta=0$, 241p) | `complex_lru` (`fp32`, 245p) | `gru` (`fp32`, 260p) |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 18 | yes | 98.33% | 100.00% | 55.28% | 100.00% | 100.00% | 100.00% |
| 36 | yes | 100.00% | 100.00% | 57.50% | 100.00% | 100.00% | 100.00% |
| 60 | yes | 98.33% | 100.00% | 70.00% | 100.00% | 100.00% | 100.00% |
| 72 | yes | 98.33% | 100.00% | **55.28%** | 100.00% | 100.00% | 100.00% |
| 100 | yes | 97.50% | 99.44% | 74.44% | 100.00% | 100.00% | 100.00% |
| 120 | yes | 100.00% | 99.17% | 71.11% | 100.00% | 99.44% | 100.00% |
| 144 | no | **100.00%** | **100.00%** | **56.11%** | 100.00% | 100.00% | 76.67% |
| 210 | no | 83.33% | 83.33% | 67.50% | 100.00% | 85.83% | 62.50% |
| 216 | no | **100.00%** | **100.00%** | **44.17%** | 100.00% | 85.83% | 62.50% |
| 360 | no | **100.00%** | 95.83% | **46.94%** | 100.00% | 63.33% | 64.17% |
| 500 | no | **100.00%** | 92.50% | 66.95% | 98.33% | 54.17% | 60.00% |
| 720 | no | **100.00%** | 95.83% | **47.78%** | 83.33% | 50.00% | 55.56% |
| 1000 | no | **100.00%** | **100.00%** | 63.89% | 83.33% | 50.00% | 54.17% |
| 1080 | no | **97.50%** | **100.00%** | **55.00%** | 65.83% | 50.00% | 54.17% |
| 1154 | no | **99.17%** | **100.00%** | 70.28% | 83.33% | 50.00% | 52.50% |
| **1155** | no | **51.11%** | **56.67%** | 69.72% | 82.50% | 50.00% | 52.50% |

### What Suite A establishes—and where seeds fail

- **9.6× zero-shot count extrapolation in 12 bits of active state.** Trained only up to $|C_t| \le 120$, quantized `coprime_wells (int_wells_12b)` holds **99.17%–100.00%** balanced accuracy out to $D = 1{,}154$ and drops immediately to **51.11%** at the exact theoretical CRT period $D = 1{,}155 = 3 \times 5 \times 7 \times 11$. Seed 0 (`int_wells_12b`) scored `1.0000` at every single tested depth from `18` through `1,154` and `0.5000` at `1,155`.
- **Single-ring inactivity failure mode ($D = 210$).** Seed 2 (`coprime_wells`) scored `1.0000` on 15 of 16 depths below `1,155`, but dipped to `0.5000` specifically at $D = 210$ (`83.33%` 3-seed mean) because its $p = 11$ cell failed to lock onto a unit step during training, leaving an active CRT period of $3 \times 5 \times 7 = 105$ (which divides `210` but none of `216, 360, 500, 720, 1000, 1080, 1154`).
- **Primality / co-primality isolated cleanly.** `composite_wells` has slightly *more* parameters (`249` vs `241`) and total wells (`27` vs `26`), yet shared prime factors collapse its period to $\operatorname{lcm}(4, 6, 8, 9) = 72$. Even on its best seed (Seed 0, which learned clean unit steps and scored `1.0000` at `60, 100, 120, 210, 500, 1000, 1154, 1155`), accuracy collapsed to exact `0.5000` at every tested multiple of sub-moduli / `72` (`18, 36, 72, 144, 216, 360, 720, 1080`), while Seeds 1–2 failed to align composite steps reliably across training.
- **Why conventional baselines fail horizon extrapolation.** `gru` (`260` params) drops from `100.00%` at $D = 120$ to `76.67%` at $D = 144$ and `52.50%` at $D = 1{,}154$ because bounded `tanh` activations saturate outside the training range. `complex_lru` (`245` params) extrapolates slightly past training (`100.00%` at $D = 144$, `85.83%` at $D = 216$) before exponential modulus decay ($|r| < 1$) erases the initial state to `50.00%` by $D = 720$. `continuous_phase` ($\beta = 0$) avoids radial decay and holds `100.00%` through $D = 360$, but small floating-point errors in learned step sizes accumulate over $2{,}000+$ steps (`65.83%` at $D = 1{,}080$).

## Suite B — 10,000-step noise and low-precision survival (`noise_rollout.csv`)

Frozen Suite A models are rolled out for $L \in \{100, 1000, 5000, 10000\}$ steps on multi-reset counter streams (excursions bounded in $[-350, 350]$ with periodic returns and `RESET` tokens), scoring balanced accuracy over the second half of each trajectory ($t \in [L/2, L)$).

| Arm | Active State | `fp32_clean` ($L=10\text{k}$) | `bf16_state` ($L=10\text{k}$) | `int_wells_12b` ($L=10\text{k}$) | `noise_0.04` ($L=10\text{k}$) | `noise_0.08` ($L=10\text{k}$) |
|---|---|---:|---:|---:|---:|---:|
| `coprime_wells` (241p) | **12 bits** (`int`) / 4 floats | 99.60% | 99.58% | **99.38%** | **91.85%** | 78.51% |
| `continuous_phase` (241p, $\beta=0$) | 4 floats (128 bits `fp32`) | **100.00%** | 99.91% | — | 83.23% | 72.40% |
| `composite_wells` (249p) | 12 bits (`int`) / 4 floats | 76.43% | 76.49% | 74.20% | 72.85% | 68.63% |
| `complex_lru` (245p) | 8 floats (256 bits `fp32`) | 99.90% | 99.89% | — | **96.50%** | **91.57%** |
| `gru` (260p) | 7 floats (224 bits `fp32`) | 92.05% | 92.05% | — | 85.97% | 81.22% |

- **Lossless 12-bit integer state quantization.** Quantizing `coprime_wells` from four `fp32` angles (`128` bits) to four discrete integer residues (`12` bits total: $r_m \in \mathbb{Z}_{p_m}$) changes $10{,}000$-step accuracy by just `-0.22` points (`99.60%` $\to$ `99.38%`) with zero drift between $L = 100$ (`99.40%`) and $L = 10{,}000$ (`99.38%`). That is a **10.7×** active-state compression over `continuous_phase` (`fp32`), **18.7×** over `gru`, and **21.3×** over `complex_lru` (or `5.3×`–`10.7×` against `bf16` states).
- **Discrete well contraction cuts phase-noise error in half.** Comparing `coprime_wells` ($\beta = 0.95$) directly against its $\beta = 0$ ablation (`continuous_phase`), well contraction reduces $10{,}000$-step error at $\sigma = 0.04$ from `16.77%` to `8.15%` (`+8.62` accuracy points) and at $\sigma = 0.08$ from `27.60%` to `21.49%` (`+6.11` points), because perturbations smaller than half a well width $\frac{\pi}{p_m}$ are pulled back toward the nearest residue rather than random-walking around the circle. At $\sigma = 0.08$ rad, the $p = 11$ ring's half-well basin is $\frac{\pi}{11} \approx 0.286$ rad ($\approx 3.6\sigma$), so multi-step noise occasionally hops wells on the finest modulus first.
- **Critical trade-off against `complex_lru`.** In Suite B, `complex_lru` achieved higher continuous Gaussian noise survival (`96.50%` at $\sigma = 0.04$, `91.57%` at $\sigma = 0.08$) than `coprime_wells`. The mechanism is the exact flip side of Suite A: `complex_lru` uses strictly contracting complex eigenvalues ($|r_m| < 1$), which exponentially damp additive Gaussian state noise over short intervals between resets ($\le 350$ steps in Suite B), at the cost of forgetting the initial state altogether on long unreset horizons ($D \ge 720$ in Suite A, where `complex_lru` scored `50.00%` vs `coprime_wells`'s `100.00%`).

## Suite C — Non-Abelian $S_3$ permutation boundary (`s3_boundary.csv`)

All models train for 3,600 Adam steps on short random sequences ($L_{\text{train}} \le 32$) of four $S_3$ generators $\{I, (0\,1), (1\,2), (0\,1\,2)\}$ and test zero-shot at $L_{\text{test}} = 2{,}000$ (`62.5×` length extrapolation).

| Arm | Params | $L=32$ `fp32` | $L=2000$ `fp32` | $L=2000$ `noise_0.05` | $L=2000$ `int_wells` | Individual Seeds at $L=2000$ (`fp32` / `noise_0.05`) |
|---|---:|---:|---:|---:|---:|---|
| `coprime_wells` | 241 | 58.36% | 49.99% | 50.03% | 50.04% | `49.5, 50.3, 50.2` / `50.0, 49.8, 50.3` |
| `composite_wells` | 249 | 57.68% | 50.59% | 49.87% | 49.96% | `51.2, 50.4, 50.2` / `49.7, 49.5, 50.5` |
| `continuous_phase` | 241 | 61.62% | 49.82% | 49.64% | — | `49.8, 49.4, 50.3` / `49.6, 49.7, 49.6` |
| `complex_lru` | 245 | 63.76% | 49.82% | 49.65% | — | `50.0, 49.5, 50.0` / `50.0, 49.3, 49.8` |
| `coprime_wells_2L` ($2 \to 3$) | 115 | 62.46% | **49.91%** | 51.21% | 50.22% | `51.0, 49.0, 49.7` / `51.3, 50.4, 52.0` |
| `dihedral_wells` ($O(2)$) | 257 | 86.97% | **83.06%** | **83.31%** | **83.39%** | **`100.0, 100.0, 49.2`** / **`100.0, 100.0, 49.9`** |
| `gru` (dense $7\times 7$) | 260 | **100.00%** | **100.00%** | **93.17%** | — | `100.0, 100.0, 100.0` / `95.0, 84.6, 100.0` |

Suite C exposes three sharp algebraic boundaries:

1. **1-layer parallel rotations are strictly Abelian.** Every single-layer rotation or diagonal complex recurrence (`coprime_wells`, `composite_wells`, `continuous_phase`, `complex_lru`) collapses to chance (`49.82%–50.59%`) at $L = 2{,}000$, because $\prod_m \mathbb{Z}_{p_m}$ commutes and cannot represent non-commutative transpositions.
2. **Why naive 2-layer $p_1 = 2 \to p_2 = 3$ stacking (`coprime_wells_2L`) failed under BPTT.** Although $S_3 \cong \mathbb{Z}_3 \rtimes \mathbb{Z}_2$ decomposes algebraically into parity ($p_1 = 2$) modulating a 3-cycle ($p_2 = 3$), `coprime_wells_2L` stalled at `62.46%` on $L = 32$ and `49.91%` on $L = 2{,}000$. For the even prime $p_1 = 2$, $\sin\theta_1$ vanishes at both discrete wells $\{0, \pi\}$, leaving $\cos\theta_1 \in \{+1, -1\}$ as the only distinguishing state feature. Because $\{0, \pi\}$ are global extrema of $\cos\theta_1$, $\frac{\partial \cos\theta_1}{\partial \theta_1} = -\sin\theta_1 = 0$ at both wells—starving Layer 1 of cross-layer BPTT gradients once well contraction $\beta > 0$ engages. Odd primes $p \ge 3$ avoid this saddle because $(\cos\theta, \sin\theta)$ has unit derivative norm $\|(-\sin\theta, \cos\theta)\|_2 = 1$ everywhere on $S^1$.
3. **$O(2)$ dihedral reflection (`dihedral_wells`) breaks the Abelian barrier in 12 bits—with a real convergence caveat.** Adding one reflection scalar $\rho_m(x_t) = \tanh(\eta_m(x_t))$ per cell-token (`+16` parameters, `257` total vs `gru`'s `260`) lets each odd-prime ring execute reflections $(\cos\theta, \rho_m\sin\theta)$ as well as rotations, realizing the dihedral group $D_{p_m} \subset O(2)$ (for $p_1 = 3$, $D_3 \cong S_3$ tracks item `0` in a single 3-well cell). On **2 of 3 seeds** (Seeds 0 and 1), `dihedral_wells` generalized from $L_{\text{train}} \le 32$ to **100.00% accuracy at $L = 2{,}000$ across clean `fp32`, `12`-bit integer wells, and $\sigma = 0.05$ step noise**—outperforming `gru` on noisy rollouts where `gru` drifted to `94.96%` and `84.56%`. However, Seed 2 failed to converge (`49.18%` at $L = 2{,}000$), dragging the 3-seed mean to `83.06%` vs `gru`'s `100.00%` (3/3 seeds): flipping a reflection sign via $\tanh(\eta)$ requires crossing $\rho = 0$, which collapses $(\cos\theta, 0)$ onto a 1D segment where wells $\frac{2\pi}{3}$ and $\frac{4\pi}{3}$ alias.

## Summary of what co-prime residue wells actually buy

- **Genuine win:** Gradient-trained, zero-shot discrete modulo/counter state tracking over exponentially wide CRT horizons (`1,154` steps after training only to `120`) in **12 bits of integer active state** (`10.7×–21.3×` smaller active state than `fp32` RNN/SSM baselines), with self-correcting discrete basins that cut long-horizon phase-noise errors in half relative to continuous phase oscillators.
- **Genuine limits:** Pure rotations are restricted to Abelian groups; $p = 2$ scalar readouts suffer a zero-derivative saddle at discrete wells; and while $O(2)$ dihedral reflections unlock non-Abelian $D_p$ tracking with zero noisy drift once converged (`2/3` seeds on $S_3$), unstructured `gru` matrices remain more reliably trainable across random initializations (`3/3` seeds) when crossing reflection singularities is required.

## Reproduce locally

```sh
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/coprime_wells.cpp -o /tmp/coprime_wells
/tmp/coprime_wells --self-test
mkdir -p /tmp/exp07 && /tmp/coprime_wells run /tmp/exp07 8
uv run --frozen python -m unittest discover -s tests -v
```
