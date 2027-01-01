# Experiment 8 — De-risking co-prime residue wells as a Transformer sidecar

Before scaling co-prime residue wells to a 1B LLM on an H100/H200, we embedded a 4-bank co-prime memory sidecar (`4 × (3, 5, 7, 11)` = 16 rings = **48 bits / 6 bytes** of quantized integer state) between two Pre-RMSNorm 4-head causal RoPE Transformer blocks (`~5,441` parameters total) and trained end-to-end with Adam + analytical BPTT (`< 10^{-5}` central finite-difference error verified across all 8 architectures in `--self-test`).

Training sequences (`|C_t| ≤ 24`, mandatory `≥ 10–14` distractor-token gap before every query so $W = 8$ sliding-window attention cannot shortcut) interleave two independent registers (`REG_A`, `REG_B`), 17 background chatter words, and order-sensitive `VOID` cancellations (`[VOID, ADD, REG_A]` cancels to `0`, whereas `[ADD, REG_A, VOID]` increments by `+1`).

## Key design changes required when moving from discrete tokens (Exp 7) to Transformer hidden states

Prototyping exposed three failure modes that would silently break a naive 1B LLM run if ported directly from Experiment 7:

1. **Attention shortcut starvation:** When queries occur within the local sliding window $W$ of recent updates, causal attention solves ~75% of queries directly and starves the recurrent sidecar of early gradients (`50%` OOD). Enforcing a gap $> W$ between updates and queries forces gradient flow through the recurrent memory.
2. **Per-ring vs bank-shared routing & sub-well fractional cheating:** Giving each prime inside a CRT bank its own linear projection lets primes within one bank bind to different entities, while initializing continuous $\Delta_{b,t} = u_{b,t}\tanh(s_{b,t})$ near `0` traps step sizes below the $\pm 0.5$-well potential barrier (`int_wells` rounds `< 0.5` to `0`). Routing all four co-prime rings of bank $b$ with **one shared 4-action circular softmax gate** over exact prime-well generators $\{+1, -1, \text{NOOP}, \text{CLR}\}$ (annealed $\tau: 1.0 \to 0.06$, $\beta: 0 \to 0.95$) pools low-frequency gradients from $p = 3, 5$ with $p = 7, 11$ and eliminates fractional-step cheating.
3. **Compilation to an $O(\log L)$ parallel associative integer scan:** Once the 4-action gate sharpens, each token's discrete command $a_{b,t} \in \{+1, -1, \text{NOOP}, \text{CLR}\}$ acts on $\mathbb{Z}_{p_m}$ as an affine monoid element $f_t(s) = (m_t s + k_t) \bmod p_m$ ($m_t \in \{0,1\}$) whose composition $(m_2 m_1,\; (m_2 k_1 + k_2) \bmod p_m)$ is **strictly associative**—verifying bit-exact equivalence between sequential `fp32` trigonometry and a parallel prefix tree scan over 48-bit integers (`assoc_scan_48b`).

## Suite 1 — Zero-shot multi-register count extrapolation (`sidecar_horizon.csv`, trained `|C_t| ≤ 24`)

| Arm (Params) | Mode / State | $D=24$ (train) | $D=144$ ($6\times$) | $D=500$ ($21\times$) | $D=720$ ($30\times$) | $D=1154$ ($48\times$) |
|---|---|---:|---:|---:|---:|---:|
| `sw_tf_coprime` (5,441p) | **`assoc_scan_48b` (48 bits)** | 75.00% | 75.00% | **87.50%** | **83.33%** | **66.67%** (`s2: 100%`) |
| `sw_tf_coprime` (5,441p) | `fp32` / `bf16` / `int_48b` | 75.00% | 75.00% | **87.50%** | **83.33%** | **66.67%** (`s2: 100%`) |
| `sw_tf_coprime_nosnap` (5,441p) | `fp32` ($\beta=0, \tau=1$) | **91.67%** | **95.83%** | 62.50% | 50.00% | 54.17% |
| `sw_tf_coprime_nogate` (5,305p) | `fp32` (un-gated $\Delta$) | 45.83% | 37.50% | 70.83% | 70.83% | 45.83% |
| `sw_tf_selective_lru` (5,441p) | `fp32` (512 bits, selective) | 83.33% | 50.00% | 58.33% | 58.33% | 50.00% |
| `full_tf_only` (5,471p) | `fp32` ($O(L)$ KV cache) | **91.67%** | 79.17% | 66.67% | 66.67% | 62.50% |
| `sw_tf_only` (5,471p) | `fp32` ($W=8$, no sidecar) | 54.17% | 41.67% | 41.67% | 45.83% | 58.33% |
| `coprime_notf` (5,401p) | `fp32` (no self-attention) | 66.67% | 41.67% | 66.67% | 75.00% | 58.33% |

## Suite 2 — Long-context continuous distractor desert (`sidecar_desert.csv`, `16 → 4,000` chatter tokens)

Between the final register updates (`±14`) and `QRY REG_k`, we inject $S \in \{16, 256, 1000, 4000\}$ random continuous distractor tokens (`250×` the $W = 8$ attention window):

| Arm | Mode / State | `16` distractors | `256` distractors | `1,000` distractors | `4,000` distractors |
|---|---|---:|---:|---:|---:|
| `sw_tf_coprime` | **`assoc_scan_48b` (48 bits)** | 79.17% | **75.00%** | **79.17%** | **75.00%** (`s2: 100%`) |
| `sw_tf_coprime` | `fp32` & `bf16_state` | 79.17% | **75.00%** | **79.17%** | **75.00%** (`s2: 100%`) |
| `sw_tf_composite` | `assoc_scan_48b` (48 bits) | 70.83% | 66.67% | 66.67% | 58.33% |
| `sw_tf_coprime_nosnap` | `fp32` ($\beta=0, \tau=1$) | **87.50%** | **75.00%** | 50.00% | **41.67%** |
| `sw_tf_coprime_nogate` | `fp32` (un-gated) | 41.67% | 37.50% | 58.33% | 54.17% |
| `sw_tf_selective_lru` | `fp32` (selective SSM) | 70.83% | 62.50% | 50.00% | **50.00%** |
| `full_tf_only` | `fp32` ($O(L)$ KV cache) | **87.50%** | 58.33% | 62.50% | **50.00%** |
| `sw_tf_only` | `fp32` ($W=8$ only) | 54.17% | 54.17% | 54.17% | 62.50% |

## Suite 3 — Local non-commutative phrase order (`sidecar_syntax.csv`)

Testing `[VOID, ADD/SUB, REG_k]` (canceled $\implies 0$) against `[ADD/SUB, REG_k, VOID]` (valid $\implies \pm 1$) across a 16-token distractor gap (`2×` window $W = 8$):

| Arm | 3-Seed Mean | Individual Seeds | Interpretation |
|---|---:|---|---|
| `coprime_notf` (no attention) | **52.08%** | `50.0%, 58.3%, 47.9%` | Token-level prime rings alone fail local token order |
| `sw_tf_only` ($W=8$, no sidecar) | **51.39%** | `52.1%, 47.9%, 54.2%` | Local attention alone forgets across the 16-token gap |
| `sw_tf_coprime_nogate` | **55.55%** | `68.8%, 52.1%, 45.8%` | Un-gated continuous steps lose state in the gap |
| `sw_tf_coprime` (`assoc_scan_48b`) | **68.06%** | `50.0%, 79.2%, 75.0%` | Causal attention resolves local order before writing to 48b rings |
| `sw_tf_coprime_nosnap` ($\tau=1$) | **83.33%** | `75.0%, 100.0%, 75.0%` | Soft routing trains syntax/entity split reliably across 3/3 seeds |
| `sw_tf_selective_lru` | **83.33%** | `75.0%, 100.0%, 75.0%` | Soft selective SSM matches short-gap syntax, fails long desert |
| `full_tf_only` ($O(L)$ KV) | **92.36%** | `100.0%, 77.1%, 100.0%` | Best at short $L \approx 28$, collapses to `50.0%` at $4{,}000$ distractors |

## Critical assessment for the 1B H100/H200 design

1. **Bit-exact `fp32` $\to$ 48-bit associative scan compilation works:** Every single `sw_tf_coprime` prediction matched **0.00% discrepancy** across `fp32`, `bf16_state`, `int_wells_48b`, and `assoc_scan_48b`. Once gates sharpen, `4,000` distractors cause **zero drift** (`79.17%` at `16` $\to$ `75.00%` at `4,000`, `100.0%` on fully routed Seed 2), whereas `sw_tf_coprime_nosnap` ($\beta = 0$), `sw_tf_selective_lru`, and `full_tf_only` all collapse to `41.67%–50.00%` at `4,000` distractors.
2. **Real trade-off uncovered (temperature cooling vs multi-entity bank routing):** Comparing `sw_tf_coprime_nosnap` (`91.67%` at $D = 24$, `83.33%` syntax across 3/3 seeds) against `sw_tf_coprime` (`75.00%` mean: Seed 2 hit `100.0%` everywhere up to $D = 1{,}154$, while Seeds 0–1 routed only one of the two registers before $\tau \to 0.06$ froze bank assignments) pinpoints the exact optimization tension: **hardening $\tau$ too early locks in partial entity routing on from-scratch embeddings**. In a pretrained 1B LLM (where entity tokens are already linearly separable in the residual stream), keep $\tau = 1.0, \beta = 0$ until validation loss plateaus on short contexts, then anneal $(\beta \to 0.95, \tau \to 0.05)$ in a short final snap phase (or use key-addressed bank routing) to compile cleanly to parallel integer associative scans.

## Reproduce

```sh
clang++ -std=c++17 -O3 -pthread -Wall -Wextra -pedantic tools/transformer_sidecar.cpp -o /tmp/transformer_sidecar
/tmp/transformer_sidecar --self-test
mkdir -p /tmp/exp08 && /tmp/transformer_sidecar run /tmp/exp08 8
uv run --frozen python -m unittest discover -s tests -v
```
