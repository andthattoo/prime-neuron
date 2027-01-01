# Experiment 7 — Co-prime residue wells trained by gradient descent

Experiments 1–6 showed that switching a single modulus across tasks on a shared two-bit (`& 3`) weight matrix compresses up to three tasks into 36 bits, yet hits a severe optimization cliff at four cells because `& 3` destroys the prime group $\mathbb{Z}_p$ and concurrent moduli create conflicting gradient jumps.

This experiment flips both choices. Drop `& 3` truncation so cell $m$ retains all $p_m$ discrete attractor wells on a smooth circle, and run **pairwise co-prime moduli in parallel across decoupled memory cells** inside one working memory. Every model is trained end-to-end exclusively with **Adam and Backpropagation Through Time (BPTT)**—with no discrete search or pruning—and evaluated out-of-distribution on unseen count horizons, $10,000$-step noisy/quantized rollouts, and non-Abelian $S_3$ permutation tracking.

## Smooth co-prime well dynamics

For cell $m \in \{1, \dots, M\}$ with fixed integer modulus $p_m \ge 2$, represent the continuous state as an angle $\theta_{m, t} \in (-\pi, \pi]$ with $p_m$ attractor wells at $\frac{2\pi k}{p_m}$ ($k \in \{0, \dots, p_m - 1\}$), initialized at $\theta_{m, 0} = 0$:

1. **Input rotation (or $O(2)$ dihedral reflection-rotation) and seam-free circular reset gate:**
   $$\theta^{\text{rot}}_{m, t} = \theta_{m, t-1} + \frac{2\pi}{p_m}\Delta_m(x_t), \qquad \tilde{\theta}_{m, t} = \operatorname{atan2}\!\Bigl((1 - g_{m, t})\sin\theta^{\text{rot}}_{m, t} + g_{m, t}\sin\alpha_m(x_t),\; (1 - g_{m, t})\cos\theta^{\text{rot}}_{m, t} + g_{m, t}\cos\alpha_m(x_t)\Bigr)$$
   where $g_{m, t} = \sigma(\gamma_m(x_t)) \in (0, 1)$ (initialized near $\gamma = -4.0$ so phase integrates cleanly before gates specialize). In the non-Abelian dihedral variant (`dihedral_wells`), each cell applies an input-dependent circle reflection $(\cos\theta_{m, t-1},\; \tanh(\eta_m(x_t))\sin\theta_{m, t-1})$ before rotating by $\frac{2\pi}{p_m}\Delta_m(x_t)$, extending the cyclic action $\mathbb{Z}_{p_m} \subset SO(2)$ to the dihedral group $D_{p_m} \subset O(2)$.
2. **Post-update error-correcting well contraction ($\beta \in [0, 1]$):**
   $$\theta_{m, t} = \tilde{\theta}_{m, t} - \frac{\beta}{p_m} \sin(p_m \tilde{\theta}_{m, t})$$
   Its Jacobian $1 - \beta \cos(p_m \tilde{\theta}) \ge 0$ is smooth and non-negative everywhere, fixes every discrete well $\frac{2\pi k}{p_m}$, and contracts both residual gate pull and state perturbations at rate $1 - \beta$. Anneal $\beta$ linearly from $0$ (first 35% of Adam steps) to $0.95$ (final 65%). At quantized discrete inference (`int_wells`), each cell stores an integer residue $r_{m, t} \in \{0, \dots, p_m - 1\}$ (`12` bits total for $p = (3, 5, 7, 11)$).
3. **Periodic Fourier readout:** Project all non-DC harmonics $\bigl[\cos(h \theta_{m, t}), \sin(h \theta_{m, t})\bigr]_{h=1}^{\lfloor p_m / 2 \rfloor}$ (omitting $\sin(\pi s) \equiv 0$ at even Nyquist $h = p_m / 2$) through a two-layer `tanh` MLP to the binary output logit.

## Matched architectures (~241–260 parameters)

| Arm | Parameters | Recurrent State | Well / Period Structure | What It Isolates |
|---|---:|---|---|---|
| `coprime_wells` | 241 | 4 cells (`12b` quantized / `4` floats) | $p = (3, 5, 7, 11)$ (`26` wells, CRT period **`1,155`**), $\beta \to 0.95$ | Co-prime CRT range + discrete error contraction |
| `composite_wells` | 249 | 4 cells (`12b` quantized / `4` floats) | $p = (4, 6, 8, 9)$ (`27` wells, $\operatorname{lcm} =$ **`72`**), $\beta \to 0.95$ | **Primality / co-primality** at equal cells and $\ge$ wells |
| `continuous_phase` | 241 | 4 floats ($\beta = 0$) | Same $(3, 5, 7, 11)$ scaling, **no well contraction** ($\beta = 0$) | **Discrete well error correction** vs drifting phase |
| `complex_lru` | 245 | 4 complex floats (`8` real floats) | Gated diagonal complex linear recurrence $r_m(x_t) e^{i\omega_m(x_t)} z + b_m(x_t)$ | Modern complex linear SSM baseline |
| `gru` | 260 | 7 real floats | Standard nonlinear `GRU` ($D = 7$) + linear readout | Standard contracting gated RNN baseline |
| `coprime_wells_2L` | 115 | 2 cells (`3b` quantized: $p_1 = 2 \to p_2 = 3$) | Two-layer cascade: Layer 1 $\cos\theta_1$ conditions Layer 2 $\mathbb{Z}_3$ step | Tests stacked 2-layer semidirect product $\mathbb{Z}_3 \rtimes \mathbb{Z}_2$ |
| `dihedral_wells` | 257 | 4 cells (`12b` quantized / `4` floats) | $p = (3, 5, 7, 11)$ + $O(2)$ reflection gate $\tanh(\eta_m(x_t))$ before rotation | Extends cyclic $\mathbb{Z}_{p_m} \subset SO(2)$ to non-Abelian dihedral $D_{p_m} \subset O(2)$ |

Verify all analytical BPTT gradients against central finite differences in `--self-test` before training.

## Training and three out-of-distribution evaluation suites

Use three paired random seeds per arm, pure Adam (`lr = 0.015` with cosine decay), and balanced binary cross-entropy:

1. **Suite A — Zero-shot CRT count extrapolation (`horizon.csv`).**
   Train on `INC (+1)`, `DEC (-1)`, `NOOP (0)`, `RESET (→ 0)` sequences of length $L_{\text{train}} \le 256$ whose cumulative counter satisfies $|C_t| \le 120$, predicting $\mathbf{1}[C_t = 0]$. Freeze weights and test balanced accuracy on unseen excursion depths $D \in [18, 1155]$ (comparing $C_T = 0$ after returning from depth $D$ against staying at plateau $C_T = D \ne 0$). Tests whether `coprime_wells` extrapolates nearly $10\times$ past max training count `120` up to `1,154` (aliasing only at `1,155`), while `composite_wells` aliases at multiples of `72`.
2. **Suite B — $10,000$-step noise and low-precision survival (`noise_rollout.csv`).**
   Roll out the frozen Suite A models on multi-reset counter streams of length $L \in \{100, 1000, 5000, 10000\}$ under clean `fp32`, `bf16` recurrent state truncation, per-step Gaussian state perturbations $\sigma \in \{0.04, 0.08\}$, and `12`-bit integer well execution (`int_wells_12b`).
3. **Suite C — Non-Abelian $S_3$ permutation boundary (`s3_boundary.csv`).**
   Train all five 1-layer rotation/baseline arms plus `coprime_wells_2L` and `dihedral_wells` on $S_3$ generator streams ($\{I, (0\,1), (1\,2), (0\,1\,2)\}$) of length $L_{\text{train}} \le 32$, predicting whether item `0` occupies slot `0`. Evaluate zero-shot at $L_{\text{test}} = 2,000$ (clean, $\sigma = 0.05$ step noise, and integer discrete wells). Because pure rotations commute, 1-layer `coprime_wells` should fail $S_3$, isolating whether 2-layer stacking (`coprime_wells_2L`) or $O(2)$ dihedral reflection (`dihedral_wells`, $D_3 \cong S_3$) breaks the Abelian barrier under pure gradient descent.
