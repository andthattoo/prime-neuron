# Experiment 3 — Fit two cells from examples

Can a bounded learner recover all [15 feasible sets](tasks.csv) under the [2–17 decoder](../02-selectable-moduli/README.md)? Each set is a **separate fit**. Its three tasks share one 36-bit model. Many weights can implement the same rules. Score behavior, irrespective of which weights or moduli implement it.

## Inputs and separation

- Use all 254 nonempty binary words of lengths 1 through 7, including leading zeros. Give the learner three anonymous columns of final binary labels. Each prefix label comes from a separate labeled word. No hidden states or auxiliary labels.
- Shuffle the slot order for each set and seed, paired across methods. Start from scratch for every run. Only the three task names per set were extracted from Experiment 2 to define the benchmark. The fitter receives no filenames, task names, earlier parameters, transition tables, verifier feedback or fitted models.
- Fix the two-cell update, zero reset, high-bit readout, eight shared signed three-bit coefficients and three independently selectable four-bit codes. Both cells use the same p = 2 + code for a slot throughout its pass. All 11 scalars are fitted, with no learned readout. Require the first model with zero errors on all 762 labels. On budget exhaustion return failure.

## Methods and work limits

1. **Constraint fit.** Try randomized partial assignments. One-bit labels constrain the first cell's input offsets and moduli. With its recurrent weights, check which hidden states could still explain the observed continuations, temporarily allowing arbitrary hidden updates. Restrict the second cell's offsets using those possibilities. Try the remaining recurrent coefficients and check the actual coupled dynamics. Reject a partial assignment if any slot has no possible modulus.
2. **Random control.** Sample complete eight-coefficient vectors uniformly. Give the control the same ability to choose each slot's modulus by testing local alternatives, stopping on mismatches. This isolates the benefit of pruning shared weights. Both methods may check all 16 local values independently. Neither scans all 4,096 selector triples.

Use seeds 0–4, with a fresh run for each of the 15 sets on every seed. Per set, method and seed, stop at 131,072 complete weight proposals (1/128 of the weight space) or 16,777,216 scalar cell updates, whichever comes first. Count repeat proposals, partial evaluations, failed candidates and table construction. Reuse shared prefixes. Record elapsed fit time separately because pruning and bookkeeping have costs. No extra retries, adaptive stopping based on exact scores or selection among seeds.

## Success

Freeze the training output before the verifier runs. Check each predicted rule against its reference on every nonempty word by reachable state pairs. Any discrepancy fails the whole set. Report training fits, exact recoveries per seed, the union over five seeds and per-set frequencies. One 15/15 seed establishes full coverage in one panel. Reserve “reliable” for all 75 fits passing. A union of 15 alone is weaker. No performance claim about unseen tasks, noisy labels or larger networks follows.
