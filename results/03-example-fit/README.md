# Experiment 3 — Can two cells learn the weights and moduli?

**Yes for all 15 known-feasible task sets on each of five seeds.** A bounded constraint search fit one 36-bit model per three-task set. Every returned model was correct on all nonempty binary strings. Randomly proposing the shared weights with the same local selector search succeeded in 6 of 75 runs.

[Protocol and caps](protocol.md) · [15 sets](tasks.csv) · [Frozen models and work](frozen.csv) · [Verification](scores.csv) · [Worked example](../../LATEST_DESIGN.md)

## Paired results

| Method | Exact sets by seed, each out of 15 | Training fits | Exact fits | Sets ever solved |
|---|---|---:|---:|---:|
| Constraint fit | 15, 15, 15, 15, 15 | 75/75 | 75/75 | 15/15 |
| Random weights | 2, 1, 1, 2, 0 | 6/75 | 6/75 | 3/15 |

Every run starts fresh. The 15 sets are separate fits, each with three functions sharing eight weights. The random control's successes all combine parity and last bit with a third task. It recovered penultimate bit four times, binary divisibility by three once and ones count divisible by three once.

| Method | Median complete proposals | Maximum | Median scalar updates | Median fit time |
|---|---:|---:|---:|---:|
| Constraint fit | 2,192 | 14,677 | 1,159,107 | 3.43 ms |
| Random weights | 131,072 | 131,072 | 15,940,462 | 48.30 ms |

These medians include failures. The largest constraint run tried 0.0875% of the 16,777,216 shared weight vectors. It also spent work on partial assignments. The constraint method considered a median of 330 first-cell rows and used at most 5,329,375 scalar updates. Each update evaluates one cell's arithmetic. We count rejected proposals and partial updates, share prefix computations and omit unused final hidden writes. Bookkeeping, cache hits and set operations contribute to elapsed time. The timer covers the C++ fitter including reading labels, excluding process startup, label generation and verification. Timings are local observations. The methods share caps and can stop early.

## What the learner sees

The [driver](../../tools/example_fit.py) generates the final answers for all 254 nonempty binary words up to length seven. Each fit gets 762 binary labels in three shuffled columns. The [fitter](../../tools/fit_examples.cpp) has no access through its input to task names, reference automata or prior solutions. The list of sets comes from Experiment 2. Its example parameters are excluded from training. The runtime inputs are method, seed and labels.

1. **Use the one-bit examples.** At reset both recurrent terms vanish. The first cell's two input offsets and a possible modulus must already explain the answers to `0` and `1`.
2. **Check possible continuations.** Try the first cell's recurrent weights. For each candidate modulus, work backward through the labeled prefix tree. At a prefix, a visible state must give the observed label. Retain a hidden state only if appending either bit leads to a visible state compatible with the corresponding child subtree. The child's hidden state can temporarily be any of its four values. Identical labeled subtrees share cached results.
3. **Fit the hidden cell.** The hidden state after one bit depends only on its input offset and the modulus. Intersect those choices with the retained states. If some slot has no choice left, reject the partial weights. Otherwise try hidden recurrent coefficients and run the actual two-cell recurrence.
4. **Fit each selector locally.** With weights fixed, each task can choose its own modulus. Try up to 16 local values, sharing predictions across columns. Stop at the first complete zero-error fit. The random control uses this same final check on uniform weight proposals.

The pruning is safe because a real hidden trajectory must be one of those allowed by the relaxed check. The learner still performs discrete search over small domains. The work caps prevent an exhaustive sweep of the joint space. There is no gradient descent.

## How we checked longer strings

The fitter stopped before scoring. The verifier replayed the examples, then explored reachable pairs of model and reference states. It checked the output on both outgoing bits of every pair. Once all reachable pairs agree, a longer counterexample is impossible. All 81 returned models passed. A separate check using minimized automata also confirmed all 243 slot functions. The other 69 runs exhausted their budgets without fitting the labels.

This establishes recovery on a deliberately feasible benchmark with complete short-word supervision. It does not establish uniqueness of weights, recovery from sparse or noisy samples, or efficiency at greater width. In particular, the pruning step exploits having a label for every short prefix.

## Reproduce

From the project root, use Python 3.11 and a C++17 compiler. Fit first, then verify the frozen file. Timing is excluded from the reproducibility comparison.

```sh
mkdir -p runs
out=$(mktemp -d runs/experiment-03.XXXXXXXX)
clang++ -std=c++17 -O3 -Wall -Wextra -pedantic tools/fit_examples.cpp -o "$out/fit"
uv run --frozen python tools/example_fit.py train "$out/fit" "$out/frozen.csv"
uv run --frozen python tools/example_fit.py verify "$out/frozen.csv" "$out/scores.csv"
cut -d, -f1-9,11 "$out/frozen.csv" > "$out/replay.csv"
cut -d, -f1-9,11 results/03-example-fit/frozen.csv | cmp - "$out/replay.csv"
cmp results/03-example-fit/scores.csv "$out/scores.csv"
uv run --frozen python -m unittest discover -s tests -v
```

In `frozen.csv`, the set number is the one-based line of `tasks.csv`. Slot order is recorded per run. The model column stores each cell's two recurrent weights and two offsets in sequence, followed by three codes. Add two to each code for its modulus. A blank model indicates no fit.
