# Can a two-bit neuron learn how to select a prime?

**Yes, within a supplied formula.** All three seeds recovered correct routing from final counts. With 256 available primes, four-bit embeddings left one fitting formula after mixed-length training. Eight-bit embeddings allowed ten. One of those ten uses four distinct primes and treats the two odd states differently.

[Code](../../prime_neuron/routed_count.py) · [Tests](../../tests/test_routed_count.py) · [Training](training.csv) · [Models and counterexamples](models.json) · [Validation](validation.csv) · [Previous fixed selector](../prime-count-v1/README.md)

## What was learned

For each of 36 opaque token IDs the solver learned an integer embedding. It also learned two global integers a and b between 0 and K−1. We provided the list P of the first K primes, the affine formula, a two-bit hidden state starting at zero, the pulse condition and a separate integer accumulator. The prime list was sorted except for one control shuffled with seed 0.

```text
index = (a * h + b) % K
h = embedding[token] % P[index]
count += int(h == 2)
```

The model has no transition matrix. Constants, parity and other rules compete within this family. A constant selector (a = 0) never fit. We count the K frozen primes as well as the 38 learned integers. The largest model stored 294 parameters.

## A routing rule that goes beyond parity

All seeds found the following solution among the ten with 256 primes and eight-bit embeddings. It uses a = 1, b = 2, digit embedding 1 and letter embedding 198. Every row is reachable. The table shows the results of applying the formula.

| Incoming h | Selected prime | Next h on digit | Next h on letter | Count a letter? |
|---:|---:|---:|---:|---|
| 0 | 5 | 1 | 3 | No |
| 1 | 7 | 1 | 2 | Yes |
| 2 | 11 | 1 | 0 | No |
| 3 | 13 | 1 | 3 | No |

Only state 1 represents a preceding digit. A letter in state 1 produces the only pulse because 198 % 7 = 2. State 3 is also odd, yet a letter in that state produces no pulse. For example, `1aaaa` gives states 1, 2, 0, 3, 3 and one match. This solution illustrates the range of fitting rules. The deterministic tie-break selected (1, 0) with letter embedding 170 for the primary eight-bit validation run.

## Same tokens, different training labels

The target is the total number of letters immediately preceded by a digit. We used the previous experiment's seeds 42–44, permuted token IDs and uniformly sampled streams. Each seed provided 4,096 tokens in the same order for both conditions.

- **Short** used 1,024 four-character strings.
- **Mixed** retained the first 512 strings, then joined successive pairs of the remaining strings into 256 eight-character strings. Each joined string had one newly computed label, including any boundary match. The learner saw no constituent labels for those strings.

We introduced the mixed condition after finding a short-string failure. An exploratory all-eight-character search was stopped for runtime. It contributes no results. The eight-bit controls followed the four-bit experiment. This is exploratory validation.

With 256 sorted primes and four-bit embeddings, the short data admitted two coefficient pairs. The lexicographically first (1, 0) used 1 for digits and 8 for letters. It counts every string up to length four correctly. On `1aaaa` its states are 1, 2, 3, 1, 2, giving two pulses. The other fit (128, 0) worked at every length. The mixed totals ruled out the first formula.

| Sorted 256 primes, four-bit embeddings | Length 8 | 16 | 64 | 128 | 1,024 | 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Short, selected model | 2,915 | 1,005 | 2 | 0 | 0 | 0 |
| Mixed, selected model | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 |

Values are exact counts correct out of 4,096 shared validation strings at each length. Results agreed across all three seeds. Every selected mixed model that fit passed all 24,576 strings. The four-field example above also passed them in a separate replay.

## How many primes were useful?

Mixed training produced the same numbers of fitting formulas on every seed.

| K | Embedding bits | Fitting (a, b) pairs | Selected (a, b) | Reachable primes of selected fit |
|---:|---:|---:|---|---|
| 2 | 4 | 1 | (1, 0) | 2, 3 |
| 3 | 4 | 4 | (1, 0) | 2, 3, 5 |
| 6 | 4 | 3 | (3, 0) | 2, 7 |
| 7 | 4 | 0 | — | — |
| 31 | 4 | 0 | — | — |
| 64 | 4 | 1 | (32, 0) | 2, 137 |
| 256 | 4 | 1 | (128, 0) | 2, 727 |
| 256 shuffled | 4 | 1 | (128, 10) | 2, 617 |
| 31 | 8 | 10 | (1, 0) | 2, 3, 5 |
| 256 | 8 | 10 | (1, 0) | 2, 3, 5 |

The selector sees only four possible states, so one model can route to at most four primes. With embeddings from 0 to 15, every prime above 15 passes the value through unchanged. The 256-prime four-bit result implements parity, with 727 playing the same role as 617 in the shuffled version.

Changing K changes the index arithmetic. A larger list can remove a previously available route. In particular, K/2 gives an alternating index for even K. The failures with 7 and 31 are specific to this formula, ordering and embedding range. For every token we require legal two-bit residues at all four incoming states, including unreachable ones. The experiment establishes no speed advantage or special need for primes.

## Verification and reproduction

The exact solver checks all K² coefficient pairs, merging those with identical arithmetic over the embedding range. Within each training set it reuses feasible assignments across compatible candidate domains. It propagates constraints from totals over the full state, branches on remaining embedding choices and retains one fitting assignment per feasible formula. Raw embeddings are not necessarily unique. The lexicographically first fitting coefficient pair is selected before diagnostics.

We replayed all 141 saved models against training data. Breadth-first search over reachable pairs of (neuron state, whether the last character was a digit) checks all 36 possible next characters. This either finds a shortest failing prefix or proves correctness by induction up to accumulator overflow. The reference digit flag is used only in this post-fit check. Tests compare the solver with direct brute force on a two-token vocabulary.

Use a fresh output directory.

```sh
uv run --frozen python -m prime_neuron.routed_count --out runs/routed-count-repeat
uv run --frozen python -m unittest discover -s tests
```
