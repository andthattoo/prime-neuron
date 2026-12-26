# Learning a modular counter from final counts

The neuron learned which characters behave alike and when to count. With 512 random four-character strings, all three runs of the original rule recovered a single behavior within the search space. **Fourteen ordered prime pairs implement it.** The labels leave multiple choices for both the primes and the raw embeddings.

[Training code](../../prime_neuron/prime_count.py) · [Training results](training.csv) · [Selected models](models.json) · [Validation](validation.csv) · [All full-budget solutions](solutions.csv) · [Tests](../../tests/test_prime_count.py)

## What the learner saw

The task is to count letters immediately preceded by digits. For example, `1a23bc` scores 2. Each training example contained four uniformly sampled characters and one total in {0, 1, 2}. The learner received randomly permuted token IDs and no character classes, labeled pairs, prefix labels or intermediate states. Seeds 42, 43 and 44 each generated a separate stream. Smaller budgets use prefixes of the same stream.

We supplied the parity selector, the pulse rule and addition. We fitted 36 independent integer embeddings and two ordered moduli, for **38 stored parameters**. Starting with state and count zero, the inference code implements

```text
p     = moduli[h & 1]
h     = embedding[token] % p
count = count + int(h == 2)
```

There is no learned transition matrix. The state h fits in two bits. Only its parity is needed for the next step. The count uses a separate 64-bit integer. The Python implementation uses byte arrays for embeddings, moduli and h.

## What the learner found

The tie-break takes the lexicographically smallest fitting prime pair and then the smallest fitting embeddings in permuted ID order. Each selected model used even modulus 2, odd modulus 3, digit embedding 1 and letter embedding 2. This table describes the resulting state after one token.

| Previous state | Modulus | Digit | Letter |
|---|---:|---:|---:|
| Even, including the start | 2 | 1 | 0 |
| Odd | 3 | 1 | 2 |

Every digit leaves odd parity. Every letter leaves even parity and pulses precisely when the preceding token was a digit. This proves correctness by induction for any length up to accumulator capacity. The post-training check verifies both incoming parities for all 36 symbols. It never participates in fitting or tie-breaking.

The number of distinct fitting behaviors among prime models changed with the training budget. A behavior specifies the next parity and pulse for every token under both incoming parities.

| Four-character strings | Seed 42 | Seed 43 | Seed 44 |
|---:|---:|---:|---:|
| 256 | 6 | 16 | 2 |
| 512 | 1 | 1 | 1 |
| 1,024 | 1 | 1 | 1 |

At 256 the selected models already generalized perfectly, although other exact training fits made different predictions. The 512 result is specific to these seeds, architecture and search bounds. The original pulse and the alternative high-bit pulse differ on state 3. The high-bit variant still allowed two behaviors for seed 44 at 512. Both variants had only one at 1,024.

## Validation and controls

Every selected model got all 1,296 ordered pairs right. At 512 strings, 414, 393 and 397 pairs respectively had never occurred even inside a training string. The models also got all 24,576 shared random validation strings right, with 4,096 each at lengths 8, 16, 64, 128, 1,024 and 4,096. We used the existing validation generator and checked exact integer equality. Identical models reuse their scores.

The search covered embeddings 0–15 and all 196 ordered modulus pairs from 2–15, including equal moduli. Both residues of every embedding had to fit in two bits. Of 36 ordered prime pairs, 14 fit, including the proposed (5, 3). At the full budget all 49 fitting pairs passed the induction check. Of these, 11 used two composite numbers and 24 mixed prime and composite numbers. No equal-modulus pair fit. A fixed modulus makes each contribution a function of the current character alone.

| Even modulus | Odd modulus | One digit embedding | One letter embedding |
|---:|---:|---:|---:|
| 2 | 3 | 1 | 2 |
| 5 | 3 | 1 | 5 |
| 3 | 5 | 1 | 12 |
| 6 | 4 | 1 | 6 |

The results establish that switching moduli can implement the rule. They give no evidence for a special advantage of primality or a speedup over a Boolean counter.

## Exact training and reproduction

For each modulus pair, the solver groups embeddings that give identical next parity and pulse on both branches. With the original pulse, states 1 and 3 are equivalent. For each string the solver traces possible partial counts forward and removes choices that cannot reach the final label, working backward. It repeats until stable and branches on any remaining ambiguous token. Tied occurrences share one final assignment. Modulus pairs with identical sets of allowed behaviors reuse the same search. The procedure uses no gradients. Its worst-case search cost grows exponentially.

The original pulse took roughly 0.09–0.13 seconds per 512-string fit on this Mac, including the control search. Timings exclude validation. All fitted families were replayed with the direct modular recurrence. The tests compare the exact solution set to exhaustive enumeration on a two-symbol vocabulary. A second run reproduced the saved results apart from elapsed times.

Use a fresh output directory.

```sh
uv run --frozen python -m prime_neuron.prime_count --out runs/prime-count-repeat
uv run --frozen python -m unittest discover -s tests
```
