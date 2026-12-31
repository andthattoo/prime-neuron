# Experiment 4 — How many labeled words do we need?

**68 labeled strings per task** gave the smallest confirmed sample on this grid. Use the 30 nonempty binary strings of lengths 1–4, then draw 38 different strings uniformly from the 224 strings of lengths 5–7. Each two-cell model receives the three answers for each selected string, or 204 binary labels. The recipe recovered all 15 task sets together in **490 of 500** fresh trials. For uniform sampling, 250 words was the smallest size to clear the same reliability standard.

| Sampling method | Smallest confirmed N | Perfect trials | Next smaller tested N | Perfect trials there |
|---|---:|---:|---:|---:|
| Uniform over all lengths 1–7 | 250 | 148/150 | 249 | 147/150 |
| Shortest first, randomized within length | 84 | 148/150 | 80 | 147/150 |
| All 30 shortest plus random longer strings | 68 | 490/500 | 64 | 484/500 |

The cutoffs are 148/150 for the first two rows and 489/500 for the independent follow-up. Even 147/150 (98% observed) leaves too much uncertainty to qualify under the planned tests. A lower size falling short does not prove it is insufficient. With 84 shortest-first words, the corpus consists of all 62 words through length five and 22 randomly selected six-bit words.

At 68 words, **7,490 of 7,500** individual fits were exact. The ten failures matched every training label and diverged on unseen words. Five missed parity, four missed divisibility of the binary value by three and one missed divisibility of the ones count by three. At 80 words with the same 30 short examples and 50 random longer ones, 498 of 500 panels passed.

## Why sampling changes the result

Each fit sees three labels per selected string, one for each anonymous task. The same strings are reused across the 15 fits, with a fresh 36-bit model for every set. Unselected prefixes carry no label. The [fitter](../../tools/fit_examples.cpp) follows unlabeled paths but accepts either output there. The [verifier](../../tools/sparse_fit.py) checks the frozen model against each rule by exploring all reachable state pairs. A response that fits every example and fails on even one unobserved word counts as a failure.

- **Uniform sampling can miss the first decisions.** At 240 words, 34 of 150 draws omitted at least one of the six words of lengths one and two. All 18 failed panels were in that group. The two one-bit examples directly constrain the visible cell's offsets because both states start at zero. Missing a label leaves more candidates for the solver.
- **Short examples can leave ambiguity.** All 2,250 fits at the 84-word shortest-first setting matched their training examples. Two returned models got parity wrong elsewhere. Their shortest counterexamples were `111110` and `110100`.
- **The compute cap matters.** With 30 short words guaranteed, 128 words gave only 145/160 successful panels. Each failed panel had a fit that exhausted the work budget. At 84 words the same policy passed 160/160. More observed branches can cost more work, so success need not rise with sample size.

## Evidence and interpretation

The [protocol](protocol.md) specifies the statistical unit and error control. Each trial draws a corpus according to its policy and uses new optimizer seeds. The corpus is deterministic at complete length boundaries for the shortest-first policy. Sizes within a trial are paired, so the rows cannot be pooled as independent measurements. The goal is at least 95% probability of recovering all 15 sets together. At each stage, test sizes in descending order and stop qualifying at the first size below the cutoff. This limits the chance of any false qualification across all four test sequences to under 5%. The required observed rate exceeds 95% to allow for sampling uncertainty.

The original 30-word-core sequence failed its first test at 128. All smaller sizes there are descriptive. A new, independent study tested 80 down to 60 using 500 fresh trials per size and a stricter cutoff. Results apply to these 15 known-feasible sets, noiseless labels, the specified 254-word pool and the Experiment 3 search caps. They establish sufficient sizes on the tested grid. They do not identify a universal sample minimum.

| Stage | Trial design | Results | Saved fits |
|---|---|---|---|
| Development | [20 panels](screen.csv) | [Screen](screen-summary.csv) | [CSV.gz](screen-frozen.csv.gz) |
| Development | [30 panels](refine.csv) | [Refinement](refine-summary.csv) | [CSV.gz](refine-frozen.csv.gz) |
| Confirmation | [150 or 160 panels](confirm.csv) | [Confirmation](confirm-summary.csv) | [CSV.gz](confirm-frozen.csv.gz) |
| Independent follow-up | [500 panels](replicate.csv) | [Replication](replicate-summary.csv) | [CSV.gz](replicate-frozen.csv.gz) |

The summary column `all15` counts perfect panels. The columns `exact`, `budget` and `wrong` count individual three-task fits. A separate check using the [Experiment 2 automaton minimizer](../../tools/two_cell.h) agreed with the reachable-pair verdicts. The [tests](../../tests/test_sparse_fit.py) replay the two confirmation datasets.

## Reproduce

Run from the repository root with the project's Python 3.11 environment. Each plan lists the sample sizes in order. The [driver](../../tools/sparse_fit.py) reconstructs the exact words and task permutations from the seed. Stored fits use the Experiment 3 coefficient order and three selector codes. A blank model indicates budget exhaustion. To inspect a mistaken function, the verifier records a shortest counterexample in the scores CSV.

```sh
mkdir -p runs
out=$(mktemp -d runs/experiment-04.XXXXXXXX)
r=results/04-sparse
clang++ -std=c++17 -O3 -Wall -Wextra -pedantic tools/fit_examples.cpp -o "$out/fit"
for stage in screen refine confirm replicate
do
  uv run --frozen python -m tools.sparse_fit train "$r/$stage.csv" "$out/fit" "$out/$stage.csv" --workers 6
  gzip -dc "$r/$stage-frozen.csv.gz" | cmp - "$out/$stage.csv" || exit 1
  uv run --frozen python -m tools.sparse_fit verify "$r/$stage.csv" "$out/$stage.csv" "$out/$stage-scores.csv" > "$out/$stage-summary.csv"
  cmp "$r/$stage-summary.csv" "$out/$stage-summary.csv" || exit 1
done
uv run --frozen python -m unittest discover -s tests -v
```

To rescore the saved models alone, pass the corresponding compressed file directly to the verifier.

```sh
uv run --frozen python -m tools.sparse_fit verify "$r/confirm.csv" "$r/confirm-frozen.csv.gz" "$out/rescored.csv"
```
