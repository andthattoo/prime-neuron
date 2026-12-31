# Experiment 4 — Sparse labeled examples

## Unit and sampling

A panel draws one corpus of N distinct words from the [Experiment 3](../03-example-fit/protocol.md) pool of 254 binary strings of lengths 1–7. The panel uses that same corpus for 15 separate fits, one per known-feasible set. Each fit gets three anonymous columns of N final labels, 3N bits of supervision. It receives no answer for a missing word, even when the word is a prefix of a longer example. No training state carries over. The 15 fits within a panel are correlated. The panel is the statistical unit.

- **Uniform** randomizes all 254 words without replacement. This is the primary question.
- **Short first** randomizes independently within each length and takes shorter lengths first. At N = 2^(d+1) − 2 every word through length d is labeled. At intermediate sizes only the last length is random. This tests the value of deliberately collecting short examples.

For each panel, pair slot shuffles and solver seeds across sizes and samplers. Use nested samples within each ordering. Retain the 36-bit model, codes 2–17 after decoding, constraint method, first perfect training fit, 131,072 complete weight proposals and 16,777,216 scalar update cap from Experiment 3. Missing labels allow either output. Skip wholly unobserved subtrees while retaining all ancestors of observed words. No restarts or verifier feedback.

## Decision rule

Freeze predictions before verification. A panel passes only if all 15 fits each implement all three assigned functions on **every nonempty word**. Count failures to fit separately from exact training fits with a counterexample.

Define reliable as a panel success probability of at least 95% over fresh data draws and search seeds. Screen sample sizes with development panels, then lock descending candidate sizes per sampler before opening independent confirmation panels. Use 150 new panels per size. Test from largest to smallest within a sampler and stop qualifying smaller sizes on the first failure. Use a one-sided exact binomial test with 2.5% per sampler, protecting a combined 5% false qualification rate. At 95% true success the probability of at least 148 successes is 0.01815, and of at least 147 it is 0.05477. Require **148/150**. The first true null in each fixed sequence controls the chance of any false qualification, even though sizes are paired. Report the smallest confirmed size on this grid. This does not prove a global minimum.

## Added sampling check after screening, before confirmation

Short-word omissions accounted for several failures in development. Test a third policy that includes all 6, 14 or 30 shortest words and draws the rest uniformly from the remaining pool. Choose one core length on development panels. Keep the original thresholds for uniform and short first. For this additional fixed sequence use 160 independent confirmation panels and require 158/160. With discrete cutoffs the combined false qualification probability is at most 2 × 0.018155 + 0.012181 < 0.05 by the union bound. Pair the first 150 panels across policies. The confirmation grid is chosen without looking at its outcomes.

## Locked confirmation grid

The 30-word core was the only one of the three to pass all 30 development panels at both 80 and 96 words. Use this core for confirmation. The [locked sizes](confirm.csv) include every integer from 254 through 248 for uniform sampling and four-word steps around the expected transitions for the two structured policies. Compute lower sizes even after the first failure for descriptive comparison only. The development seeds are 1000–1019 and 2000–2029. The fresh confirmation seeds start at 10000.

## Independent follow-up after confirmation

The 30-word core failed at the first size in its original sequence (128). Every smaller result from that sequence is descriptive. Larger samples increased work and sometimes exhausted the search cap. The apparent improvement near 72 deserves an independent check. Use fresh seeds 20000–20499, with a new [fixed sequence](replicate.csv) of 80, 76, 72, 68, 64 and 60. Keep the learner and both caps unchanged. Require at least 489/500 perfect panels and stop qualifying at the first size below the cutoff. The probability of at most 11 misses in 500 trials at 95% reliability is 0.001144. Adding this independent test sequence keeps the overall bound below 5% (2 × 0.018155 + 0.012181 + 0.001144 = 0.049635). This second study qualifies specific sizes only. It cannot establish that all larger sizes work.
