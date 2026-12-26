# Trillion-scale moduli with two bits of recurrent state

**Yes.** The trained counter uses three reachable primes above one trillion. A single token may produce a remainder hundreds of billions in magnitude. Only its two lowest bits survive to the next token. All three seeds solved the task after a training-only simplification. The initial exact fits made mistakes on longer strings.

[Code](../../prime_neuron/wide_count.py) · [Tests](../../tests/test_wide_count.py) · [Saved weights and banks](models.json) · [Training and counterexamples](training.csv) · [Validation](validation.csv) · [Single replacements](interventions.csv) · [Composite controls](composites.csv) · [Earlier routed counter](../routed-count-v1/README.md)

## Computation and storage

We learned 36 four-bit token embeddings and two routing coefficients. We supplied a list of 256 primes, an integer expansion, the projection, the pulse rule and the external accumulator. Starting at h = 0, each token executes

```text
p = primes[(a*h + b) % 256]
z = (embedding[token] + 1) << 48
h = (z % p) & 3
count += int(h == 2)
```

The expansion maps 0–15 into multiples of 2⁴⁸ from 2⁴⁸ to 2⁵². Even the smallest expanded value exceeds every tested modulus. A signed 64-bit integer holds every intermediate exactly. We packed four recurrent states per byte between tokens, using 1,024 bytes for 4,096 concurrent strings. The 64-bit count per string, temporary vectors, weights and bank are separate. There are 295 stored scalars including the bank and fixed shift. No learned transition matrix is used.

The two banks contain primes in [10⁹, 2×10⁹) and [10¹², 2×10¹²). Each is split into 256 intervals and we take the first prime congruent to 1 modulo 4 from each interval. All primes therefore have the same two low bits. Since z is divisible by four, h equals −floor(z/p) modulo four. The division quotient is how a large modulus affects a small state.

## What training recovered

We reused the [mixed training protocol](../routed-count-v1/README.md) with seeds 42–44. Each seed supplied 512 strings of length four and 256 of length eight, for 4,096 tokens. The learner saw only randomly permuted token IDs and one final count per string. The task counts letters immediately preceded by digits. No earlier parameters were imported.

The solver tested routing coefficients in lexicographic order and stopped at the first exact embedding assignment. This favors early bank positions and establishes feasibility only. The first fit had three distinct embedding values in each run. After observing generalization failures, we added a greedy simplification. Replace one value everywhere by another whenever every training count stays exact, repeating until no further merge works. The merge decisions use no validation labels. This is an exploratory experiment.

| Bank | Learned (a, b) | Digit embedding | Letter embedding | Reachable states |
|---|---|---:|---:|---|
| Billions | (1, 2) | 1 | 0 | 0, 2, 3 |
| Trillions | (1, 1) | 14 | 1 | 0, 2, 3 |

All three seeds produced these same simplified models. For the trillion-scale model, a letter expands to 562,949,953,421,312.

| Prior h | Selected prime | Letter remainder | Next h on a letter | Next h on a digit |
|---:|---:|---:|---:|---:|
| 0 | 1,003,906,250,041 | 762,453,398,352 | 0 | 3 |
| 3 | 1,015,625,000,029 | 293,703,405,246 | 2 | 3 |
| 2 | 1,011,718,750,057 | 434,328,389,620 | 0 | 3 |

A digit always sets state 3. A letter emits one pulse exactly when it follows state 3. States 0 and 2 use different primes but have identical next-state behavior on the learned vocabulary. So three primes are reached and two distinct behaviors suffice. The audit checks all reachable combinations of h and the previous character class against all 36 next tokens. It proves the simplified models correct for all lengths up to accumulator overflow. Only the post-training audit uses class information.

## Exact validation accuracy

Each row pools three seeds on the same 24,576 shared validation strings, with 4,096 strings at each length. Training strings of length eight were excluded. All first fits reached 100% training accuracy.

| Model | 8 | 16 | 64 | 128 | 1,024 | 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Billions, first fit | 99.37% | 98.69% | 95.45% | 91.16% | 47.87% | 6.23% |
| Trillions, first fit | 98.76% | 95.66% | 80.89% | 64.46% | 2.91% | 0% |
| Both scales, merged | 100% | 100% | 100% | 100% | 100% | 100% |
| Both scales, frozen initial modulus | 11.65% | 0.81% | 0% | 0% | 0% | 0% |
| Both scales, composite swap or refit | 100% | 100% | 100% | 100% | 100% | 100% |

For example, the first trillion-scale fit for seed 42 miscounts `1a11a`. Its merged version returns 2.

## How much do the primes matter?

- Removing the expansion leaves the values 1–16 unchanged by every modulus. No exact training fit exists in this control. Freezing the modulus also removes order sensitivity.
- Holding all weights fixed, we replaced each reachable prime individually by each of the 255 other entries in the same bank. The all-length audit found a counterexample in 678 of 765 substitutions at the billion scale and 663 of 765 at the trillion scale. The identical simplified models across seeds make these repeated checks, not independent trials.
- Replacing every prime p by p + 4(p mod 5) gives a composite divisible by 5 with the same two low bits. This changed 41 of 4,096 possible token-code and modulus responses in the billion bank and zero in the trillion bank. Both frozen models still solved the task, and independent composite refits did too.

These results demonstrate that the numerical modulus influences the computation. They provide no evidence that larger numbers, or primality itself, improve accuracy or efficiency over the previous small counter.

## Reproduction

Use a fresh directory. The solver uses no gradients. It can take exponential time on harder constraints.

```sh
uv run --frozen python -m prime_neuron.wide_count --out runs/wide-count-repeat
uv run --frozen python -m unittest discover -s tests
```
