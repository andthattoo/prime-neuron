# Experiment 8 — Sliding-window Transformer + co-prime well sidecar

Experiment 7 proved that decoupled co-prime residue wells $p = (3, 5, 7, 11)$ learn exact modular counting via Adam + BPTT from a discrete 4-token lookup table. Before attaching co-prime wells to a 1B LLM on an H100/H200, this experiment tests every real Transformer residual-stream integration risk inside a matched **~5.4K-parameter 2-layer Pre-RMSNorm Causal RoPE Transformer** (strictly below the repository's 1,000,000-parameter limit):

1. **Continuous residual-stream distractors (`4,000` tokens):** Does a sparse NOOP-biased action gate + discrete well contraction reject thousands of continuous residual vectors $\tilde{h}_t \in \mathbb{R}^{16}$ without phase diffusion?
2. **Local non-commutative syntax (`VOID ADD REG_A` vs `ADD REG_A VOID`):** Does causal self-attention ahead of the sidecar resolve order-dependent multi-token cancellations that 1-layer Abelian rings cannot parse alone?
3. **Sub-well cheat prevention and $O(\log L)$ parallel associative scan:** Can smooth circular training compile losslessly into discrete integer registers (`48` bits across 4 banks) executed via an associative prefix scan $(m_2 m_1,\; (m_2 k_1 + k_2) \bmod p_m)$?
4. **Attention shortcut starvation:** Ensuring queries sit past the local sliding window ($W = 8$) so local attention cannot starve the sidecar of gradients.

## Architecture (`D = 16`, `H = 4` heads, `W = 8` sliding window, `4` banks)

- **Block 1 (Local syntax & entity extraction):** Token embeddings ($V = 24$) $\to$ Pre-RMSNorm 4-head causal RoPE self-attention (window $W = 8$ with learned relative offset bias) $\to$ Pre-RMSNorm `16 → 24 → 16` `tanh` FFN $\to h^{(1)}_t \in \mathbb{R}^{16}$.
- **Multi-Bank Co-Prime Sidecar ($B = 4$ banks $\times p = (3, 5, 7, 11)$, `48` bits quantized state):**
  - Shared bank router projects $\tilde{h}_t = \operatorname{RMSNorm}(h^{(1)}_t)$ to 4 action probabilities over exact prime-well generators $\{+1, -1, \text{NOOP}, \text{CLR}\}$ with temperature $\tau$ annealed $1.0 \to 0.06$:
    $$p_{b, t} = \operatorname{softmax}\!\bigl((W_{\text{ctrl}, b}\tilde{h}_t + b_{\text{ctrl}, b}) / \tau\bigr), \qquad b_{\text{ctrl}, b}(0) = (-1.2, -1.2, +1.8, -3.2)$$
  - Each ring $m \in \{1, 2, 3, 4\}$ in bank $b$ updates on $S^1$ via the convex generator expectation followed by post-update well contraction ($\beta: 0 \to 0.95$):
    $$(u_x, u_y) = p^{(+1)}_{b,t} R_{+\frac{2\pi}{p_m}} z_{t-1} + p^{(-1)}_{b,t} R_{-\frac{2\pi}{p_m}} z_{t-1} + p^{(0)}_{b,t} z_{t-1} + p^{(\text{clr})}_{b,t}(1, 0), \qquad \theta_{b,m,t} = \operatorname{atan2}(u_y, u_x) - \frac{\beta}{p_m}\sin\bigl(p_m \operatorname{atan2}(u_y, u_x)\bigr)$$
  - At quantized parallel inference (`assoc_scan_48b`), $a_{b,t} = \arg\max p_{b,t}$ defines an exact associative affine map $s \mapsto (m_{b,t} s + k_{b,t}) \bmod p_m$ ($m \in \{0,1\}, k \in \{-1,0,+1\}$) reducible in $O(\log L)$ parallel depth.
  - Per-bank `22 → 6` `tanh` harmonic decoders project back into the residual stream: $h^{(\text{mem})}_t = h^{(1)}_t + W_{\text{mem}} \psi_t$.
- **Block 2 (Query-bank matching):** Pre-RMSNorm 4-head causal attention $\to$ Pre-RMSNorm FFN $\to$ binary logit at `QRY REG_k`.

## Matched arms (~5,305–5,471 parameters, 3 paired seeds, 3,800 Adam steps)

| Arm | Params | Attention | Sidecar Memory | What It Isolates |
|---|---:|---|---|---|
| `sw_tf_coprime` | 5,441 | `W = 8` causal | 4 banks $p=(3,5,7,11)$ (`48b` int), $\beta \to 0.95, \tau \to 0.06$ | Full proposed LLM sidecar + associative integer scan |
| `sw_tf_composite` | 5,465 | `W = 8` causal | 4 banks $p=(4,6,8,9)$ (`48b` int), $\beta \to 0.95, \tau \to 0.06$ | Co-primality vs composite moduli inside Transformer |
| `sw_tf_coprime_nosnap` | 5,441 | `W = 8` causal | 4 banks $(3,5,7,11)$, **$\beta = 0, \tau = 1$** (no well snap) | Discrete well attraction vs continuous distractor drift |
| `sw_tf_coprime_nogate` | 5,305 | `W = 8` causal | 4 banks $(3,5,7,11)$, **un-gated** linear $\Delta = w^\top\tilde{h}$ | Necessity of sparse NOOP-biased gating on residual stream |
| `sw_tf_selective_lru` | 5,441 | `W = 8` causal | 8 write-gated selective complex linear modes (`512b` `fp32`) | Mamba/Griffin-style selective complex SSM baseline |
| `full_tf_only` | 5,471 | **Full $O(L)$** | None ($O(L)$ KV cache; wider `FFN_2 = 62`) | Standard full causal softmax attention extrapolation |
| `sw_tf_only` | 5,471 | `W = 8` causal | None (wider `FFN_2 = 62`) | Verifies zero local-window shortcut across distractor gaps |
| `coprime_notf` | 5,401 | **None** | 4 banks $p=(3,5,7,11)$ (`FFN_2 = 88`) | Tests whether causal attention is required for `VOID` order |
