# Prime Neuron

[Latest design](LATEST_DESIGN.md) · [Experiment 8](results/08-transformer-sidecar/README.md) · [Experiment 7](results/07-coprime-wells/README.md) · [Experiment 6](results/06-trainability-cliff/README.md) · [Experiment 5](results/05-matched-controls/README.md) · [Experiment 4](results/04-sparse/README.md) · [Experiment 3](results/03-example-fit/README.md) · [Selectable moduli](results/02-selectable-moduli/README.md) · [Fixed moduli](results/02-two-cell-capacity/README.md) · [Experiment 1 report](results/01-one-cell-capacity/README.md)

## Experiment 8 — De-risking co-prime residue wells as a Transformer sidecar

Embedding a 4-bank co-prime sidecar (`4 × (3, 5, 7, 11)` = **48 bits / 6 bytes** quantized state) between two $W = 8$ causal RoPE Transformer blocks (**5,441 parameters**) exposed and solved three LLM integration risks before scaling to 1B: (1) queries within the attention window starve recurrent gates unless training enforces $> W$ gaps; (2) per-prime routers and zero-initialized continuous $\Delta$ either split banks across entities or stall below the $\pm 0.5$-well barrier, whereas **one shared 4-action circular softmax router per bank** over $\{+1, -1, \text{NOOP}, \text{CLR}\}$ compiles with **0.00% discrepancy** from `fp32` to a parallel $O(\log L)$ associative integer scan (`assoc_scan_48b`); and (3) causal attention ahead of the sidecar resolves order-sensitive `VOID` syntax that standalone rings miss (`coprime_notf` **52.08%** chance vs **68.06%** snapped / **83.33%** soft). Across **4,000 continuous distractor tokens**, `sw_tf_coprime` (`assoc_scan_48b`) held **75.00%** mean accuracy (`100.00%` on fully routed Seed 2, which also scored `100.00%` at every depth through $D = 1{,}154$, `48×` the $|C_t| \le 24$ training limit), while `sw_tf_coprime_nosnap` ($\beta = 0$), selective SSM `sw_tf_selective_lru`, and `full_tf_only` all collapsed to **41.67%–50.00%**; conversely, cooling $\tau$ too early froze Seeds 0–1 on one of two registers (`75.00%` at $D = 24$ vs `91.67%` for $\tau = 1$ `nosnap`), establishing a two-stage train-soft-then-snap recipe for 1B LLM training. [Results and 1B findings](results/08-transformer-sidecar/README.md) · [Protocol](results/08-transformer-sidecar/protocol.md)

## Experiment 7 — Co-prime residue wells trained by gradient descent

Dropping `& 3` truncation for smooth $p_m$-well circular attractors and running pairwise co-prime moduli $p = (3, 5, 7, 11)$ in parallel (**241 parameters**, **12 bits** of quantized integer state) makes prime-modulus memory end-to-end trainable with standard **Adam + BPTT**. Trained only on counts $|C_t| \le 120$ ($L_{\text{train}} \le 256$), `coprime_wells` (`int_wells_12b`) extrapolated zero-shot to **99.17%–100.00%** balanced accuracy through depth **1,154** (`9.6×` max training count, aliasing to **51.11%** at the exact Chinese Remainder Theorem period $3 \times 5 \times 7 \times 11 = 1{,}155$), while matched `composite_wells` $p = (4, 6, 8, 9)$ (`249` params, $\operatorname{lcm} = 72$) collapsed at multiples of 72 (`44.17%–56.11%`) and matched `complex_lru` (`245` params) and `gru` (`260` params) decayed to `50.00%–52.50%` by $D \ge 720$. Over $10{,}000$-step rollouts, 12-bit integer wells held **99.38%** accuracy and post-update well contraction cut $\sigma = 0.04$ phase-noise error more than in half versus continuous phase (`91.85%` vs `83.23%`), though `complex_lru` survived continuous noise better on bounded $\pm 350$ excursions (`96.50%`). On non-Abelian $S_3$ permutations ($L_{\text{train}} \le 32 \to L_{\text{test}} = 2{,}000$), pure 1-layer rotations failed (`49.99%`) and 2-layer $p_1 = 2 \to 3$ hit a zero-derivative Fermat saddle at $\{0, \pi\}$ (`49.91%`), whereas $O(2)$ reflection-gated `dihedral_wells` (`257` params) reached **100.00%** (clean, noisy and 12-bit quantized) on 2 of 3 seeds (`83.06%` mean vs `gru`'s `100.00%` clean / `93.17%` noisy across 3/3 seeds). [Results and critical comparison](results/07-coprime-wells/README.md) · [Protocol](results/07-coprime-wells/protocol.md)

## Experiment 6 — The trainability cliff beyond two cells

Scaling to four coupled cells (**88 stored bits**) breaks Experiment 5's four-task representational ceiling: constructive block-coupled witnesses prove exact four-task solutions exist in `dense_mod_4c`. Yet once two-cell backward pruning is removed, general optimizers—random search, simulated annealing and BPTT with straight-through Fourier derivatives—recovered **0 of 126 four-task sets** (`0/1,134` runs) on shared four-cell modular weights. Spending the exact same 88 bits on **four unshared 22-bit two-cell modular networks** solved **17 sets** (`39/378` runs, `977/1,512` exact task slots) in under half the compute, stopping further width scaling of discrete shared-modulus weights. [Results and decision](results/06-trainability-cliff/README.md) · [Protocol](results/06-trainability-cliff/protocol.md)

## Experiment 5 — Matched controls, four-task ceiling and runtime cost

Against ten matched ≤36-bit two-cell baselines—shared `clamp` or division-free `mod 4` (`& 3`) trunks with per-task biases, per-task input embeddings or four-bit readout heads, plus independent `& 3` networks—selectable moduli remained the **only family to cover more than one named three-task set** (`15/84` vs `0` or `1`). Eliminating redundant codes (`dense_mod`) raised raw triples by **52.35%** to **19,139,455,800** (`12.04×` independent clip) with the same 15 named sets. However, **zero of the 16,777,216 shared weight matrices support four named tasks simultaneously**, and runtime division (`z % p`) took **5.70 ns/bit** (`1.57×` independent clip, `2.23×` `& 3` bias, `1.17×` with 16-way `switch` specialization). [Results and limits](results/05-matched-controls/README.md) · [Protocol](results/05-matched-controls/protocol.md)

## Experiment 4 — How few examples suffice?

The smallest confirmed sample on our grid used **68 words per task**. Label every word of lengths 1–4, then draw 38 more uniformly from lengths 5–7. This recovered all 15 sets in 490/500 fresh trials. For uniform draws from all 254 strings, 250 was the smallest confirmed sample. [Results and limits](results/04-sparse/README.md) · [Sampling and test protocol](results/04-sparse/protocol.md)

## Experiment 3 — Fit both weights and moduli from examples

A bounded constraint search recovered **all 15 known-feasible task sets on every one of five seeds**. It fit a separate 36-bit model for each set from three anonymous columns of short-word labels. Every fit was verified on all nonempty binary words. Random weights with the same local selector search recovered 6 of 75 runs. [Results and limits](results/03-example-fit/README.md) · [Protocol](results/03-example-fit/protocol.md)

## Experiment 2 follow-up — Search the moduli too

Giving each task a four-bit code for a modulus in 2–17 lets all 36 model bits vary. The two shared cells then represent **12,562,643,736 distinct ordered triples**, 7.90× as many as three independent clipped networks. They cover 15 sets of three named tasks versus one. Just 449 shared weight assignments out of 16,777,216 support any such set. [Exact counts and alternative encodings](results/02-selectable-moduli/README.md)

## Experiment 2 — Two cells with fixed moduli, 36 bits

**The capacity advantage reversed with fixed moduli.** At the same storage budget, three independent clipped two-cell networks represent 1,589,323,296 distinct ordered triples. The shared prime bank represents 13,242,768. Each named task is individually possible with the prime bank, yet no three different named tasks share one weight assignment.

The independent control covers one set of three named tasks in all six orders. The composite bank covers three different sets. [Results, examples and reproduction](results/02-two-cell-capacity/README.md) · [Storage and scoring rules](results/02-two-cell-capacity/protocol.md)

## Experiment 1 — One cell, three functions, 36 bits

How many different computations can a single recurrent cell perform if we change only its modulus?

For example, the same three signed bytes compute **odd parity**, **the last bit** and **the penultimate bit**. Choose one modulus before reading a nonempty binary string. The cell starts at zero and keeps two bits of state.

```python
def predict(bits, p):
    h = 0
    for bit in bits:
        h = ((-119 * h + (-55, -43)[int(bit)]) % p) & 3
    return int(h >= 2)


#                            parity  last  penultimate
print([predict("110", p) for p in (5, 7, 11)])  # [0, 0, 1]
print([predict("100", p) for p in (5, 7, 11)])  # [1, 0, 0]
```

[Exact enumeration](prime_neuron/mod_capacity.py) found these weights. The [tests](tests/test_mod_capacity.py) verify the three functions for every nonempty binary string, including inputs with leading zeros.

### Results

Each family gets 36 bits of model storage. We count an ordered triple once if one configuration can compute three distinct, nonconstant functions. The named tasks are nine familiar binary sequence rules. Swapping two selectors changes the order but leaves the task set unchanged.

| Family | Distinct triples | Ordered triples from the nine tasks | Direct ns/bit |
|---|---:|---:|---:|
| Shared moduli 5, 7, 11 | 3,322,367 | 2 | 3.50 |
| Shared moduli 6, 9, 10 | 109,372 | 1 | 3.26 |
| Shared clipped cell with task biases | 1,032 | 0 | 2.20 |
| Three independent four-bit clipped cells | 205,320 | 0 | 2.21 |

The prime bank represented **16.18×** as many triples as the strongest clipped baseline. Direct inference took **1.59×** as long on an Apple M1 Max. Both modular banks covered the same single set of three named tasks.

In a [follow-up across 76 banks](results/01-one-cell-capacity/banks.csv), the best prime bank covered one named task set. The best composite bank covered eight. The experiment shows a capacity advantage over these clipped cells and gives little reason to require primes. Learnability remains open.

### Reproduce

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). The timing check also requires clang++ with C++17 support.

```sh
uv run --frozen python -m unittest discover -s tests -v
```

The [reproduction commands](results/01-one-cell-capacity/README.md#reproduce-locally) regenerate the exact counts, compare them with the saved files and run the [CPU benchmark](tools/cell_latency.cpp).
