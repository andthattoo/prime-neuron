# Can the same weights implement different counting circuits?

**Yes.** In four of 30 paired runs, one network counted correctly on every string under all five primes, and two recurrent connections exchanged roles across primes. In these runs, cutting the first connection breaks the rule under one modulus and preserves it under another. Cutting the second connection reverses that result.

The ten-neuron clipped RNN was the most reliable learner. The composite bank outperformed the prime bank on this task. All five models learned the same digit-to-letter count. The experiment shows that different internal circuits can implement one function. It leaves open how many *different functions* a fixed storage budget could support.

[Both budgets](summary.csv) · [Models](full/models.json) · [By seed](full/by_seed.csv) · [By modulus](full/by_modulus.csv) · [Circuit comparisons](full/circuits.csv) · [Switching](full/switching.csv)

## Five approaches

Count a letter exactly when the previous character was a digit. For example, `12ab9cc` scores 2. The input alphabet contains 26 lowercase letters and ten digits. The only training label is the final integer count. There are ten synchronous recurrent cells per network, two logical state bits per cell, signed 8-bit learned coefficients and one write-only accumulator. The RNN uses a clipped linear update with the same integer search and state limits as the modular models.

Thirty paired seeds, 42–71, used the same strings for every approach. A pass means one proposed network evaluated on the whole training set under one modulus or the clipped update. The primary cap was 300,000 passes per approach per seed, including every modulus. Training stopped earlier at zero training error.

| Approach | Scalars | Logical bits | Exact at 60k passes | Exact at 300k passes | Accuracy at length 12 | Accuracy at length 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed mod 11 | 168 | 1,092 | 27/30 | 27/30 | 99.53% | 90.13% |
| Five separate prime networks | 696 | 5,316 | 15/30 | 17/30 | 99.01% | 87.69% |
| **One network, five primes** | **172** | **1,124** | **3/30** | **9/30** | **87.08%** | **67.52%** |
| One network, five composites | 172 | 1,124 | 4/30 | 19/30 | 94.64% | 89.39% |
| Clipped integer RNN | 167 | 1,084 | 30/30 | 30/30 | 100% | 100% |

**Exact** means a proof for every finite input string. For five-modulus rows the whole set has to pass, including all five independently trained networks. This is a stricter requirement than a single network passing once. Counting successes individually gives 129/150 independent prime fits, 94/150 shared prime fits and 130/150 shared composite fits. The individual fields of the same model are correlated.

The two accuracy columns use the larger budget and average exact final-count accuracy over seeds and trained moduli. Length 12 enumerates all 4,096 letter/digit patterns equally, including rare sequences. Length 1,024 uses 256 identical validation strings sampled uniformly over the 36-character alphabet for every model. The distributions differ. We never average predicted counts across fields or select the best prime using validation.

[Earlier checkpoints](early/) · [Fitting logs](full/training.csv) · [Length 12 and transfer tests](full/transfer.csv) · [Long sequences](full/long.csv) · [All-string certificates and shortest failures](full/audit.csv)

## A learned circuit in seed 59

We selected this example after looking at the interventions. It is the one shared-prime fit with both a reversal of required edges and a successful arbitrary-switching proof. Cell numbers are zero-based. All five stored nonzero recurrent weights remain nonzero under all five primes. In particular, 4 → 5 has weight +1 and 7 → 3 has weight +2.

| Fixed modulus | Cells required individually | Smallest sufficient cell set | Required recurrent edges |
|---|---|---|---|
| 5, 7 or 13 | 4, 5, 8 | 4, 5, 8 | 4 → 5 |
| 11 | 3, 5, 7, 8 | 3, 5, 7, 8 | 7 → 3 |
| 17 | 3, 4, 5, 7, 8 | 3, 4, 5, 7, 8 | 4 → 5 and 7 → 3 |

Each cut below sets just one recurrent weight to zero for the entire string `0a`. The model starts from zero and should add one on `a`. A nonnegative score triggers the increment.

| Modulus | Intact score | Cut 4 → 5 | Cut 7 → 3 |
|---|---:|---:|---:|
| 5 | +5 | −1 | +1 |
| 7 | +5 | −1 | +1 |
| 11 | +1 | +1 | −3 |
| 13 | +5 | −1 | +1 |
| 17 | +3 | −1 | −1 |

After `0`, cell 4 holds 3 in every field. For `a`, cell 5 applies the remainder and low-bit projection to −35 + 3. Under mod 5 its state drops from 3 to 0 when the edge is cut. Under mod 11 both −32 and −35 yield a state of 1 after projection. For the other connection, cutting 7 → 3 removes four points from the output score on this example. That is enough to lose the match at 11 and 17. Thus a connection can carry a signal even when deleting it preserves the entire counting function.

[Every cell and edge deletion](full/lesions.csv) · [All tied smallest sets](full/subsets.csv) · [Replay code](../../prime_neuron/mod_trace.py)

```sh
uv run --frozen python -m prime_neuron.mod_trace 0a --seed 59
uv run --frozen python -m prime_neuron.mod_trace 0a --seed 59 --cut 4 5
uv run --frozen python -m prime_neuron.mod_trace 0a --seed 59 --cut 7 3
uv run --frozen python -m prime_neuron.mod_trace 0a --seed 52 --schedule 5 13
```

## Did different subnetworks emerge?

We first [certified the intact model](../../prime_neuron/mod_audit.py) under each fixed modulus. Only then did we clamp each neuron to zero or delete a single recurrent edge. We call a component required if some string becomes incorrect. We also searched all subsets of cells with paths to the output in increasing size, keeping every tie at the minimum. Removed cells stayed zero. One-at-a-time necessity and minimum sufficient sets can differ because simultaneous deletions can compensate for each other.

| Among fits exact under all five fixed moduli | Shared primes | Shared composites |
|---|---:|---:|
| All five fixed moduli certified | 9 | 19 |
| Some pair required different cells | 7 | 15 |
| Some pair required different recurrent edges | 6 | 13 |
| Two cells traded necessity across a pair | 4 | 12 |
| Two recurrent edges traded necessity across a pair | 4 | 8 |
| No one minimum-size cell set worked as a minimum across all fields | 6 | 12 |
| Correct for every character-by-character modulus schedule | 3 | 3 |

The four prime fits with an edge reversal were seeds 52, 53, 59 and 62. A difference in remainders alone would be weak evidence. A reversal directly demonstrates a change in functional dependence. The circuits may overlap, and this test does not imply any inference speedup. Our implementation evaluates all ten cells. The model received no reward for separating the circuits.

### Can we switch fields in the middle of a string?

The [switching audit](../../prime_neuron/mod_switch.py) allowed **any** trained global modulus on every step with no reset. It explored every reachable pair of recurrent state and reference digit flag. Seeds 46, 47 and 59 passed for the prime bank. Six other exact fixed-prime fits failed. For instance, seed 52 misses `0a` when it processes `0` under mod 5 and `a` under mod 13. A representation learned in one field can be misread in another. Training always used one modulus for an entire pass.

For both audits, correct counts on every prefix require correct increments on each transition. Each unique combination of input code and reference character class has one representative. Only cells with no path to the readout are omitted. The switching audit keeps the union of paths across moduli. All searches finished within the state limit. Every reported failure includes a witness. These claims assume an unbounded external count, equivalently any string whose count fits the accumulator.

## How difficult was joint optimization?

All 30 independent bundles reached zero training error. Only 12 shared-prime and 19 shared-composite runs did. The median number of passes was 1,596.5 for fixed 11, 11,993 in total for the independent models, 300,000 for shared primes, 219,707.5 for shared composites and 2,350.5 for the RNN. A median at the cap includes failed fits.

Of 468,155 proposed edits that improved at least one prime, 460,860 (98.4%) hurt another. Of 26,103 strictly improving joint edits, 18,808 (72.1%) hurt at least one prime. These pooled counts exclude restart initializations. They describe this search trajectory and include repeated proposals. They do not establish that the objective is intrinsically hard.

Under a different prime, networks trained independently scored only 13.87% on average on the length-12 patterns, versus 99.01% at their own prime. The joint model scored 87.08% at its trained primes and 34.78% over the eleven other moduli from 4 through 19. See the [transfer matrix](full/independent_matrix.csv) and [hidden-state differences](full/field_differences.csv). The extra direct low-bit control, marked −1, is equivalent to modulus 4.

## Protocol and limitations

- **Inputs.** We shuffle the 36 character IDs. A substitution probe replaces one position of a random string with each opaque token, trying new strings until two different final totals appear. That partitions IDs into two groups, an inductive bias shared by all models. No digit flags or per-position labels enter the fitting procedure. The partition uses final-count information before the recurrent search. The models therefore do not learn raw character embeddings end to end.
- **Examples.** We keep the probes and sample 16, 32 and 64 distinct group patterns of lengths 4, 6 and 8, respectively, instantiating each with random IDs from the inferred groups. We deduplicate complete group strings for equal loss weight per pattern. This leaves 112–121 training patterns per seed. Common prefixes are evaluated once per pass. The reference digit flag is used only to label whole strings and for post-training checks.
- **Update.** Start with ten zeros. Compute `z = W @ h + E[:, token_group]`. All cells write `(z % modulus) & 3` with nonnegative remainders. The RNN writes `clip(z, 0, 3)`. The readout adds one when `v @ new_state + bias >= 0`. There is no shortcut from the token to the head and no feedback from the count.
- **Banks.** Primes 5, 7, 11, 13, 17 and composites 6, 9, 10, 14, 15 are fixed by hand. The composites differ in parity, shared factors and interaction with the low-bit projection. Their higher score here does not isolate a general advantage of composite numbers.
- **Search.** The [C++17 trainer](../../tools/mod_search.cpp) proposes signed byte values and scores the sum of absolute final errors across strings and fields. With the denominator fixed this gives the same decisions as averaging. The shared model makes one decision for all five passes. Independent networks have separate weights and decisions, with the same initialization seed. The fixed-11 model and the independent mod-11 run follow the same trajectory until stopping. Each field’s input and recurrent state resets at the start of each string.
- **Optimization choices.** At initialization each recurrent weight has an 8% chance of a draw. Draws for these weights and inputs mix a small range with the full signed byte range. Most proposals edit one coordinate. Strict improvements are accepted. Ties are accepted with 20% probability only if the number of nonzero recurrent edges does not grow. Restarts occur every 1,200 candidates, retaining the first best across restarts. We chose the tie rule after exploratory pilots on separate seeds. This explicitly favors sparsity on ties. Zero loss stops the run even when an unseen counterexample exists.
- **Budget.** The shared model gets up to 60,000 candidates evaluated five times each. Each independent model gets up to 60,000 candidates. The single and RNN models get up to 300,000 candidates. The 60,000-pass checkpoint uses one fifth of those limits. Within each seed the same training prefix tree makes the upper bound on dense state updates equal across arms. The integer operations have different costs. This is a pass budget, not measured FLOP or wall-clock parity. Logs record actual token work, state updates and timings from concurrent CPU jobs. Each inference step evaluates one 10×10 recurrent matrix, ten inputs, ten reductions or clips, and ten readout terms per chosen network. Computing all five fields costs five passes.
- **Storage.** A network has 100 recurrent coefficients, 20 input values, ten readout weights and one bias. All 131 fit in signed bytes. Count a 36-bit group map once per approach and one byte per frozen modulus. The independent bundle shares only the group map. The state costs another 20 logical bits per stream plus the external count. These are logical encoding budgets. The training implementation uses widened integers and JSON checkpoints. All models stay below 1,000,000 stored parameters.
- **Scope.** A simple two-cell construction can copy the current digit flag into one cell and its previous value into another, then count when the latter exceeds the former. That works unchanged under every tested modulus. This task permits diverse solutions but does not require them. The networks saw only one objective. There is no trained selector and no evidence here of improved language modeling.

## Reproduce

From the repository root with Python 3.11, uv and clang++ on a CPU, use a fresh run directory. No spot GPU is needed. A second local run reproduced both sets of model weights and the summary tables exactly.

```sh
uv run --frozen python -m prime_neuron.mod_fit --out runs/modulus-sharing-v1
uv run --frozen python -m prime_neuron.mod_report --root runs/modulus-sharing-v1
uv run --frozen python -m unittest discover -s tests -p 'test_mod_*.py'
```

[Fit and data](../../prime_neuron/mod_fit.py) · [Search settings](config.json) · [Transfer audit](../../prime_neuron/mod_transfer.py) · [Summary and validation](../../prime_neuron/mod_report.py)
