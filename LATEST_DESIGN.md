# Co-prime residue wells

Instead of truncating modular arithmetic to two bits (`(z % p) & 3`) across coupled discrete weights, the current design runs **pairwise co-prime rings in parallel** on smooth unit circles with $p_m$-well attractors and trains end-to-end with **Adam and Backpropagation Through Time (BPTT)**.

Four decoupled memory cells use moduli $p = (3, 5, 7, 11)$. At training time, each cell stores a continuous angle $\theta_{m, t} \in (-\pi, \pi]$ initialized at $0$. At quantized inference (`int_wells_12b`), the entire recurrent state is four small integers $r_{m, t} \in \{0, \dots, p_m - 1\}$—**12 bits of active working memory** addressing $3 \times 5 \times 7 \times 11 = 1{,}155$ distinct states by the Chinese Remainder Theorem (CRT). Total model storage is **241 parameters** (`257` with dihedral reflections), well below the 1,000,000-parameter repository cap.

## How it writes and reads memory

On each input token $x_t$, cell $m$ updates independently and a shared periodic readout decodes the joint residue vector:

1. **Write (rotation, circular reset gate and well contraction):**
   - Rotate by a learned fraction of one well spacing: $\theta^{\text{rot}}_{m, t} = \theta_{m, t-1} + \frac{2\pi}{p_m}\Delta_m(x_t)$ (the non-Abelian `dihedral_wells` variant first reflects $\sin\theta_{m, t-1} \mapsto \tanh(\eta_m(x_t))\sin\theta_{m, t-1}$ on $O(2)$).
   - Mix on the unit circle toward a learned reset angle $\alpha_m(x_t)$ with gate $g_{m, t} = \sigma(\gamma_m(x_t))$ via `atan2`, avoiding $\pm\pi$ wraparound discontinuities.
   - Pull the resulting angle $\tilde{\theta}_{m, t}$ into the nearest discrete well $\frac{2\pi k}{p_m}$ via $\theta_{m, t} = \tilde{\theta}_{m, t} - \frac{\beta}{p_m}\sin(p_m \tilde{\theta}_{m, t})$. Because contraction runs *after* the gate, it cancels residual gate leak and damps per-step phase noise by $1 - \beta$.
2. **Read (exact Fourier harmonics):**
   - Emit the periodic harmonics $\bigl[\cos(h \theta_{m, t}), \sin(h \theta_{m, t})\bigr]_{h=1}^{(p_m - 1)/2}$ (`22` features across $p = (3, 5, 7, 11)$) into a small `22 → 8 → 1` `tanh` MLP.

**What the architecture supplies:** the co-prime moduli $(3, 5, 7, 11)$, circular `atan2` gating, the annealed well-contraction schedule ($\beta: 0 \to 0.95$), zero initialization, and the harmonic basis. **What gradient descent learns:** per-token step sizes $\Delta_m(x_t)$, reset logits $\gamma_m(x_t)$, reset target angles $\alpha_m(x_t)$ (plus optional reflection logits $\eta_m(x_t)$), and the `tanh` readout weights.

## Concrete example

In discrete 12-bit execution after training on counter sequences bounded by $|C_t| \le 120$ (`INC`, `DEC`, `NOOP`, `RESET`), each converged cell snaps to unit residue steps mod $p_m$:

```python
MODULI = (3, 5, 7, 11)  # 2 + 3 + 3 + 4 = 12 bits of active state


def step_wells(state, token):
    if token == "RESET":
        return (0, 0, 0, 0)
    delta = {"INC": 1, "DEC": -1, "NOOP": 0}[token]
    return tuple((r + delta) % p for r, p in zip(state, MODULI))
```

Compare a matched composite bank $p = (4, 6, 8, 9)$ (`27` wells, $\operatorname{lcm} = 72$) against co-prime $p = (3, 5, 7, 11)$ (`26` wells, CRT period `1,155`) on unseen count excursions far outside the $|C_t| \le 120$ training window:

| Count $C_t$ | Composite $(4, 6, 8, 9)$ residues | Co-prime $(3, 5, 7, 11)$ residues | True $C_t = 0$? | Composite aliases $0$? | Co-prime `12b` prediction |
|---:|---|---|:---:|:---:|:---:|
| `0` | `(0, 0, 0, 0)` | `(0, 0, 0, 0)` | Yes | — | Yes |
| `72` | `(0, 0, 0, 0)` | `(0, 2, 2, 6)` | No | **Yes (collision)** | No |
| `500` | `(0, 2, 4, 5)` | `(2, 0, 3, 5)` | No | No | No |
| `720` | `(0, 0, 0, 0)` | `(0, 0, 6, 5)` | No | **Yes (collision)** | No |
| `1154` | `(2, 2, 2, 2)` | `(2, 4, 6, 10)` | No | No | No |
| `1155` | `(3, 3, 3, 3)` | `(0, 0, 0, 0)` | No | No | **Aliases at CRT period** |

## Measured scope and limits

Trained strictly on $|C_t| \le 120$ ($L_{\text{train}} \le 256$), `coprime_wells` (`int_wells_12b`, `241` params) generalized zero-shot to **100.00%** 3-seed mean balanced accuracy at $D = 144, 216, 360, 500, 720, 1{,}000$ and **99.17%** at $D = 1{,}154$ before dropping to **51.11%** at the exact CRT boundary $D = 1{,}155$, while `gru` (`260` params) and `complex_lru` (`245` params) decayed to `52.50%` and `50.00%` by $D \ge 720$. Across $10{,}000$-step rollouts, 12-bit integer wells retained **99.38%** accuracy (`99.60%` in `fp32`), and well contraction cut $\sigma = 0.04$ phase-noise error from `16.77%` ($\beta = 0$) to `8.15%`—though `complex_lru`'s contracting eigenvalues survived additive Gaussian noise better on short $\le 350$-step intervals (`96.50%`). Pure rotations remain Abelian (`49.99%` on $S_3$ at $L = 2{,}000$); adding $O(2)$ dihedral reflections (`dihedral_wells`, `257` params) solved $S_3$ to `100.00%` (clean, noisy and 12-bit integer) on 2 of 3 seeds (`83.06%` mean vs `gru`'s `100.00%` clean / `93.17%` noisy across 3/3 seeds).

[Experiment 7 implementation](tools/coprime_wells.cpp) · [Experiment 7 report](results/07-coprime-wells/README.md) · [Protocol](results/07-coprime-wells/protocol.md) · [Earlier discrete designs (Experiments 1–6)](results/06-trainability-cliff/README.md)
