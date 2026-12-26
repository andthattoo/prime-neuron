# Counting with four necessary states

**The two-neuron threshold RNN is my choice for this task.** All three models learned an exact rule. Direct neural inference was about 1.9× faster on the M1 Max. Both modular cells can express far more two-symbol counting rules, although a composite bank gave the same coverage.

[Python experiment](../../prime_neuron/four_count.py) · [C++ benchmark](../../tools/four_count_bench.cpp) · [Tests](../../tests/test_four_count.py) · [Models and banks](models.json)

## Why this needs all four states

Count the 3rd, 7th, 11th and subsequent fourth letters of each uninterrupted run. Every digit ends the run. For example, `abc7abcdefg` counts three matches. A run of L letters contributes floor((L + 1) / 4).

| Prefix | Length | Count so far | More letters until the next match |
|---|---:|---:|---:|
| `111aaa` | 6 | 1 | 4 |
| `11aaaa` | 6 | 1 | 3 |
| `1aaaaa` | 6 | 1 | 2 |
| `aaaaaa` | 6 | 1 | 1 |

For any two rows, append the shorter of their two delays in letters. Only one count increases. A deterministic streaming model cannot share a state between these prefixes, even if it knows the count and the position. Tracking the current run length modulo four suffices.

## Matched comparison

Each cell starts at h = 0, has four recurrent values and increments a separate integer counter when the new state is 2. The count is never fed back. Both Python and native code use ordinary machine integers for the two logical state bits. The native hot loop evaluates the arithmetic directly. There is no learned transition matrix.

- The **small and large modulus cells** use the same formula, with two unsigned eight-bit coefficients a and b. The prime index is (a × h + b) mod 256. For four-bit token code e, the next state is the low two bits of (((e + 1) × 2⁴⁸) mod p). Each bank contains 256 ascending primes congruent to 1 modulo 4. Small primes range from 5 through 3,733. Large primes range from one trillion to two trillion.
- The **classical RNN** has two hard-threshold neurons. Each sees the two old bits and x = e − 8. It fires when the weighted sum plus bias is nonnegative. The three weights and bias per neuron take values in {−2, −1, 0, 1}. Both neurons update simultaneously.

Each family spends **16 trainable bits on its recurrent update**, giving 65,536 settings. The same two-code learner supplies token embeddings to all three. Expanded into 36 four-bit slots, each model has 160 learned bits. With tying, only two codes and 36 membership bits are needed in addition to the 16 cell bits. These are encoding budgets, not measured memory use.

The neural model stores 44 scalars. Each modular model stores 295, including 256 frozen moduli and the fixed shift count. The benchmark's 64-bit modulus array costs 2,048 bytes. Only four entries are used by a fitted model, so a deployment could prune the bank. No pruning or lookup compilation was timed.

## Full alphabet training

For each seed from 42 to 71 we used the same uniformly sampled lowercase-letter and digit strings for all models, with randomly permuted token IDs. At the largest budget each model received 512 four-character and 256 eight-character examples, 4,096 tokens in total. Smaller budgets took prefixes within each length. The only labels were final counts.

We used exact discrete search within a **shared two-group prior**. We ranked opaque IDs by summing the final count minus the mean for that length over every occurrence. We tried all 35 cuts of this ranking, both numeric codes and all recurrent settings, discarding predictions inconsistent with any training total. Training-only caches group identical predictions. The lowest packed parameter index breaks ties before validation. The learner can miss a solution when the ranking interleaves the true groups. A failed fit here says nothing about arbitrary free embeddings or gradient training.

| Strings | Tokens | Small prime | Large prime | Threshold RNN |
|---:|---:|---:|---:|---:|
| 48 | 256 | 0/30 | 0/30 | 0/30 |
| 96 | 512 | 3/30 | 3/30 | 3/30 |
| 192 | 1,024 | 20/30 | 19/30 | 20/30 |
| 384 | 2,048 | 30/30 | 30/30 | 30/30 |
| 768 | 4,096 | 30/30 | 30/30 | 30/30 |

Entries count selected models certified for every string. After fitting, we traverse all reachable pairs of model state and reference run length modulo four, checking all 36 possible next tokens. A mismatch supplies a counterexample. Exhausting this finite product proves correctness up to counter overflow. See [per-seed fits and failures](training.csv).

For direct validation we also ran the full-budget models from seeds 42–44 on **24,576 shared strings** at lengths 8, 16, 64, 128, 1,024 and 4,096. Every model got every count right. [Validation rows](validation.csv)

| Cell | Letter / digit codes | Update parameters | Letter cycle | Digit from any state |
|---|---|---|---|---|
| Small prime | 15 / 3 | a = 1, b = 8 | 0 → 3 → 1 → 2 → 0 | 0 |
| Large prime | 1 / 10 | a = 1, b = 55 | 0 → 1 → 3 → 2 → 0 | 0 |
| Threshold RNN | 8 / 9 | (0, 1, −2, −1), (−2, −1, −2, 1) | 0 → 1 → 3 → 2 → 0 | 0 |

All four routed primes are necessary for these particular arithmetic implementations because the four letter transitions have different outputs. The small cell selects 73, 89, 97 and 101. The large cell selects 1,214,843,750,033, 1,218,750,000,073, 1,222,656,250,001 and 1,226,562,500,089 in state order.

## Rule identification without the character grouping problem

In a separate diagnostic, the alphabet was just `0` and `a`. Across 256 paired streams, each starting from a fresh seed in 1000–1255, both symbols were equally likely. Strings alternated between lengths four and eight. After each final-count label, we removed every inconsistent candidate. We recorded the first point at which **every** remaining fit computed the true rule for all lengths. This is a stricter criterion than finding one good fit. The ground truth was used to measure the stopping point and never to reject a candidate.

| Cell | Median labels | Middle 50% of labels | Median tokens |
|---|---:|---:|---:|
| Small prime | 141 | 89.5–216 | 846 |
| Large prime | 141 | 89.5–216 | 846 |
| Threshold RNN | 82 | 36–150 | 492 |

The neural model needed fewer labels on 143 streams and tied on 113. Both prime models had identical behavior sets, so they tied on every stream. This measures how quickly supervision excludes competing explanations, not training speed or a general advantage in sample efficiency. [Paired results](identification.csv)

## Expressiveness and its cost

We exhaustively enumerated all choices of two input codes and cell parameters. There are 4⁸ = 65,536 possible maps from four states and two symbols to a next state. We discarded unreachable or indistinguishable states via reachability and refinement by future pulses. Exactly 20,726 maps need all four states. State 0 is fixed by initialization and state 2 by the pulse. Swapping 1 and 3 is the remaining renaming symmetry, leaving 10,363 distinct counting functions. [Capacity data](capacity.csv)

| Cell | All transition maps represented | Distinct four-state functions represented |
|---|---:|---:|
| Small prime | 65,536 | 10,363 |
| Large prime | 65,536 | 10,363 |
| Threshold RNN | 7,680 | 868 |
| Composite control | 65,536 | 10,363 |

The last row uses the first 256 composite numbers congruent to 1 modulo 4 as a capacity-only control. This is a result about the chosen modular arithmetic, fixed banks and quantized threshold family. It does not establish a special advantage of primality. A direct binary-input transition table would also encode any one map in 16 bits. That is a useful storage reference, excluded as a model here.

## Native inference on Apple M1 Max

Apple Clang 21.0.0, C++17, −O3, one CPU thread. The benchmark processes 256 fixed strings of length 4,096 per pass and checks the resulting total. It uses one warm-up followed by nine interleaved trials per saved model. The table summarizes 27 timings per family across three identical learned models. Parsing, construction and training were excluded. [Raw timings](timings.csv)

| Cell | Median ns/token | Middle 50% |
|---|---:|---:|
| Small prime | 7.27 | 7.23–7.47 |
| Large prime | 7.31 | 7.21–7.51 |
| Threshold RNN | 3.80 | 3.75–3.93 |

Both modular arms used the same 64-bit remainder kernel. The small difference between them is within timing variation. These numbers describe these direct sequential implementations only. The shared solver compares identical data and code budgets. We did not equalize training FLOPs.

## Reproduce

Use a new directory. The native comparison requires clang++. All non-timing artifacts matched a second run.

```sh
uv run --frozen python -m prime_neuron.four_count --out runs/four-count-repeat
uv run --frozen python -m unittest discover -s tests
```
