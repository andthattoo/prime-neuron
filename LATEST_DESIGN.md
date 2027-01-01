# Co-prime residue well sidecar for Transformers

The current design pairs **local causal self-attention** with a **multi-bank co-prime residue well sidecar** that trains end-to-end by **Adam and Backpropagation Through Time (BPTT)** on smooth unit circles and compiles losslessly at inference into a **parallel associative integer scan**.

A local sliding-window Transformer block ($W = 8$, 4 causal RoPE heads) resolves short-range token order and entity binding in the residual stream before handing hidden states $h^{(1)}_t$ to $B = 4$ parallel memory banks, each holding four decoupled co-prime rings $p = (3, 5, 7, 11)$. At training time, each ring stores a continuous angle $\theta_{b, m, t} \in (-\pi, \pi]$ initialized at $0$. At quantized parallel inference (`assoc_scan_48b`), each bank stores four small integers $r_{b, m, t} \in \{0, \dots, p_m - 1\}$ (`12` bits addressing $3 \times 5 \times 7 \times 11 = 1{,}155$ states per bank by the Chinese Remainder Theorem, or **48 bits / 6 bytes** across all four banks). Total model storage in the Experiment 8 testbed is **5,441 parameters**, well below the 1,000,000-parameter repository cap.

## How it writes and reads memory

Between two Pre-RMSNorm Transformer blocks, each memory bank $b \in \{1, \dots, B\}$ updates from the normalized residual vector $\tilde{h}_t = \operatorname{RMSNorm}(h^{(1)}_t)$ and writes decoded residue harmonics back into the residual stream:

1. **Write (bank-shared 4-action circular router and well contraction):**
   - One linear router per bank scores four discrete ring generators $\{+1, -1, \text{NOOP}, \text{CLR}\}$ simultaneously across all four primes in bank $b$:
     $$p_{b, t} = \operatorname{softmax}\!\bigl((W_{\text{ctrl}, b}\tilde{h}_t + b_{\text{ctrl}, b}) / \tau\bigr)$$
     Sharing one 4-action gate across $(3, 5, 7, 11)$ keeps the bank's CRT residues bound to the same entity, pools low-frequency gradients from $p = 3, 5$ with $p = 7, 11$, and prevents sub-well fractional steps ($|\Delta| < 0.5$) that would round to zero when quantized.
   - Each ring $m$ mixes the rotated unit vectors $R_{\pm 2\pi / p_m} z_{b, m, t-1}$, keep vector $z_{b, m, t-1}$, and reset origin $(1, 0)$ under $p_{b, t}$, reads the angle via `atan2`, and applies post-update well contraction $\theta_{b, m, t} = \tilde{\theta}_{b, m, t} - \frac{\beta}{p_m}\sin(p_m \tilde{\theta}_{b, m, t})$ to snap out continuous distractor drift.
   - At quantized inference, $a_{b, t} = \arg\max p_{b, t}$ maps directly to an affine transform on $\mathbb{Z}_{p_m}$, $f_t(s) = (m_t s + k_t) \bmod p_m$ with $m_t \in \{0, 1\}$ and $k_t \in \{-1, 0, +1\}$, whose composition is strictly associative and runs in **$O(\log L)$ parallel prefix depth**.
2. **Read (Fourier harmonics into the residual stream):**
   - Each bank emits exact periodic harmonics $\bigl[\cos(h \theta_{b, m, t}), \sin(h \theta_{b, m, t})\bigr]_{h=1}^{(p_m - 1)/2}$ (`22` features per bank) through a small `tanh` MLP back into the residual stream ($h^{(\text{mem})}_t = h^{(1)}_t + W_{\text{mem}} \psi_t$), where the upper Transformer block matches the queried entity against active banks.

**What the architecture supplies:** local causal RoPE self-attention ahead of the sidecar, the co-prime moduli $(3, 5, 7, 11)$, bank-shared 4-action circular `atan2` gating with a `NOOP`-biased prior `(-1.2, -1.2, +1.8, -3.2)`, annealed $(\beta: 0 \to 0.95,\; \tau: 1.0 \to 0.06)$ schedules, the exact associative $\mathbb{Z}_{p_m}$ monoid scan, and the Fourier harmonic basis. **What gradient descent learns:** attention weights that parse local token order (such as `VOID ADD REG_A` vs `ADD REG_A VOID`), bank router weights $(W_{\text{ctrl}, b}, b_{\text{ctrl}, b})$ that demultiplex entities into banks and ignore chatter tokens, harmonic readout projections, and query-matching weights.

## Concrete example

Once the bank router sharpens, every token's discrete action compiles to a pair `(m, k)` on each ring $p \in (3, 5, 7, 11)$, allowing arbitrary token spans—including resets and thousands of `NOOP` chatter tokens—to be reduced in parallel via an associative prefix scan:

```python
MODULI = (3, 5, 7, 11)  # 12 bits per bank (1,155 CRT states); 48 bits across 4 banks


def action_to_monoid(action, p):
    if action == "CLR":
        return (0, 0)         # s -> (0 * s + 0) % p
    delta = {"+1": 1, "-1": p - 1, "NOOP": 0}[action]
    return (1, delta)         # s -> (1 * s + delta) % p


def compose_monoid(left, right, p):
    # Apply earlier transform `left`, then later transform `right`:
    m_l, k_l = left
    m_r, k_r = right
    return (m_r * m_l, (m_r * k_l + k_r) % p)


# Local causal attention parses "[VOID, ADD, REG_A]" -> NOOP, "[ADD, REG_A, VOID]" -> +1:
actions = ["+1", "NOOP", "+1", "CLR", "+1", "+1", "NOOP", "-1"]
state = []
for p in MODULI:
    acc = (1, 0)
    for act in actions:
        acc = compose_monoid(acc, action_to_monoid(act, p), p)
    state.append(acc[1])
print(state)  # [1, 1, 1, 1] -> exact count +1 after CLR across arbitrarily long NOOP spans
```

## Measured scope and limits

Trained only on counts $|C_t| \le 24$ with mandatory $> W$ distractor gaps (`5,441` parameters), `sw_tf_coprime` compiled with **0.00% discrepancy** across `fp32`, `bf16_state`, sequential `int_wells_48b`, and parallel `assoc_scan_48b` across all 420 horizon rows and 144 distractor-desert rows:

- **Continuous distractor resistance (`4,000` chatter tokens):** Across `4,000` continuous residual-stream distractors (`250×` the $W = 8$ window), `sw_tf_coprime` (`assoc_scan_48b`) held **75.00%** 3-seed mean balanced accuracy (`100.00%` on fully routed Seed 2), whereas removing well snapping (`sw_tf_coprime_nosnap`, $\beta = 0, \tau = 1$), Mamba/Griffin-style `sw_tf_selective_lru` (`512`-bit `fp32`), and `full_tf_only` ($O(L)$ KV cache) all collapsed to chance (**41.67%**, **50.00%**, and **50.00%**).
- **Local order + long horizon division of labor:** Without self-attention ahead of the rings, `coprime_notf` failed order-sensitive `VOID` syntax at **52.08%** (chance), confirming that causal attention is required to resolve local non-commutative token order before writing to Abelian rings (`68.06%` snapped `sw_tf_coprime`, `83.33%` soft `sw_tf_coprime_nosnap`).
- **Critical optimization trade-off for 1B scaling:** Cooling $\tau$ early (`58%` of training on from-scratch embeddings) produced `100.00%` zero-shot extrapolation at every depth through $D = 1{,}154$ (`48×` training horizon) on Seed 2, while freezing Seeds 0–1 after routing only one of the two registers (`75.00%–87.50%` 3-seed mean vs `91.67%` in-range for $\tau = 1$ `sw_tf_coprime_nosnap`). For 1B LLM integration, keep soft routing ($\tau = 1, \beta = 0$) until short-context entity routing converges, then run a short final $(\beta \to 0.95, \tau \to 0.05)$ snap phase to compile to the parallel integer scan.

[Experiment 8 implementation](tools/transformer_sidecar.cpp) · [Experiment 8 report](results/08-transformer-sidecar/README.md) · [Protocol](results/08-transformer-sidecar/protocol.md) · [Standalone co-prime wells (Experiment 7)](results/07-coprime-wells/README.md) · [Earlier discrete designs (Experiments 1–6)](results/06-trainability-cliff/README.md)
