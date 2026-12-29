# Different computations with the same weights

**One fixed network solves five binary sequence problems.** The only task signal at inference is the modulus used during every recurrent update. The input weights, recurrent weights, bias and output weights stay the same. A constrained search found this solution, and a separate finite-state check verified correctness for every nonempty binary string. Ordinary joint training with the previous optimizer never solved all five tasks in 30 runs.

[Learned weights](structured/models.json) · [Every reachable transition](structured/states.csv) · [Validation and exact checks](summary.csv) · [Alternative assignments](structured/permutations.csv)

## What the network computes

We changed the [previous counting experiment](../modulus-sharing-v1/README.md) to use native binary inputs and a single final yes/no decision. Each task sees the same 126 nonempty strings through length six. Each training example gives the answer for the complete string. The model starts at zero for every pair of string and modulus. There is no input task ID, learned field selector, external counter or field-specific head.

| Modulus | Target | Answer on `0110111` | Cell whose state changes with the string |
|---|---|---|---|
| 5 | Odd number of ones | Yes, five ones | 1 |
| 7 | First bit equals one | No | 2 |
| 11 | Penultimate bit equals one | Yes | 3 |
| 13 | Contains consecutive ones | Yes | 2 |
| 17 | Binary value divisible by three | No, 55 has remainder one | 3 |

One-bit strings have no penultimate bit and receive zero on that task. Leading zeros are retained. Zero is divisible by three. Each evaluation uses one modulus for the entire sequence. Getting five answers requires five passes.

## The actual program

With input bit `x` and previous hidden vector `h`, all cells update synchronously using exact integer arithmetic. The remainder is nonnegative, including for negative inputs.

```python
z = W @ h + E[:, x]
h = (z % p) & 3
answer = int(v @ h + bias >= 0)  # after the last update
```

The search used a ten-cell representation. The successful solution uses these four rows. All other coefficients are zero. The last two weight columns multiply the old state of cell 0 and the cell’s own old state.

| Cell | Input 0 | Input 1 | From cell 0 | From self | Output weight |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 | 0 | 0 |
| 1 | −116 | 122 | 125 | −121 | 2 |
| 2 | 44 | 19 | −110 | 106 | −2 |
| 3 | −26 | 65 | 60 | −86 | −1 |

The output bias is −1. The score is always `2 h₁ − 2 h₂ − h₃ − 1`. The first cell is a supplied flag for whether an earlier input exists. It starts at zero and becomes one for every nonempty prefix.

**Cell 2 illustrates how the same weights compute different functions.** Under mod 7 its state after the first bit is 2 for zero and 1 for one. Every subsequent bit leaves that state unchanged. Under mod 13, an initial one sets the state to 2. A following one sends it to 0. After observing `11`, the cell stays at 0 for every continuation. Its input and recurrent coefficients are identical in both cases.

**Cell 3** represents `00`, `01`, `10` and `11` by 3, 2, 1 and 0 under mod 11, with a missing predecessor treated as zero. Under mod 17 it represents remainders 0, 1 and 2 by 0, 2 and 3. Which bit a cell preserves, or which state it makes absorbing, depends on the arithmetic.

Only one cell varies with the input under each fixed prime. The remaining cells can still provide nonzero constants to the shared threshold. [Zero-clamp results](structured/clamps.csv) therefore sometimes identify several necessary cells, even when only one cell holds input-dependent information.

## Training and independent checks

### Direct joint search

We adapted the earlier [signed-byte optimizer](../../tools/mod_tasks_direct.cpp) to score final binary errors on a shared prefix tree. The [driver](../../prime_neuron/mod_tasks_direct.py) used paired seeds 42–71, the same initial genome per seed, sparse initialization, restarts every 1,200 candidates and the original neutral-edit rule. The joint model scores the same proposal against all five tasks and minimizes the mean error. The independent control has five separate sets of weights. Each network receives up to 60,000 candidates and stops on a perfect training fit. Both arms have a cap of 300,000 passes per seed counting each field separately. One pass evaluates 126 distinct nonempty prefixes.

| Training method | Mean training accuracy | Mean accuracy, length 12 | Mean balanced accuracy, length 12 | All five tasks proved correct |
|---|---:|---:|---:|---:|
| Joint direct search | 77.19% | 72.82% | 71.97% | 0/30 |
| Five independent searches | 99.83% | 95.16% | 95.88% | 0/30 bundles |
| Structured search | 100% | 100% | 100% | One deterministic solution |

Each task and each seed receive equal weight. We evaluated all 4,096 length-12 strings on each task, 20,480 predictions per set. Balanced accuracy averages recall of the two classes. This matters for `11`, which occurs in 3,719 of those strings. Sixteen independent bundles fit all training labels but none generalized exactly on all five tasks. Independent fits yielded 81 exact individual classifiers out of 150. Joint fits yielded 21 out of 150. Of 687,620 joint proposals improving at least one task, 675,460 also hurt at least one other task. These pooled counts are observations about this search procedure.

[Direct training log](direct/training.csv) · [All 180 direct checkpoints](direct/models.json) · [Per-task outcomes and shortest failures](direct/audit.csv) · [Individual clamps](direct/clamps.csv)

### Structured search

This is an exploratory follow-up with stronger assumptions. We restricted the network to a constant flag and at most three self-recurrent cells, each receiving the flag and the current bit. We required a cell to separate positive and negative training labels under each modulus it serves, and to stay constant on the training strings in all other fields. Exactly one cell must carry the varying state per field. We imposed this separation. The solver chose which cell serves which tasks.

The [solver](../../prime_neuron/mod_tasks_solve.py) receives only the five columns of final training labels. It never uses the reference automata. It works in three stages.

1. For each modulus, enumerate local residue choices for the two input coefficients, self weight and flag weight. Evaluate their states over training prefixes. Retain rows that stay constant or separate the labels by a threshold.
2. Find signed-byte coefficients that meet those conditions under every modulus with a consistent output sign. Of 65,536 input pairs, 1,133 survive the first filter. Adding the self coefficient leaves 12,279 triples with potential to vary. Adding the flag coefficient and enforcing a common sign leaves 545 candidate rows.
3. Search for a disjoint cover of the five tasks, trying fewer cells first. Test readout magnitudes 1–3 and a common integer bias. The first valid combination appeared on the 1,552nd readout check. The assignments of cell roles are fitting diagnostics. The forward pass only uses the saved weights and modulus.

This is a single deterministic search, with no matched compute claim against the randomized optimizer. Direct search and structured search differ in both the allowed connections and the fitting algorithm. We explored the restricted family on this task suite. The completeness claim applies to the saved classifier on these five functions. We make no claim that four cells are globally minimal.

### Verification and sensitivity to the modulus assignment

The [independent audit](../../prime_neuron/mod_tasks_audit.py) explores reachable pairs of model state and reference state, trying both next bits from every pair. Each transition must give the right answer if the string ends there. Once a pair repeats, all continuations from it have been covered. This proves correctness for any nonempty length or yields a shortest failing input. No search hit the 100,000-state limit. The [primary certificates](structured/audit.csv) show 2, 3, 5, 5 and 4 reachable pairs after pruning cells with no path to the output. We separately checked the full ten-cell states when identifying which cells vary.

We also refit the constrained model for every permutation of the five task assignments. **20 of 120 assignments** produced a training fit, including the original. Every one of those 20 selected fits passed the arbitrary-length check. Each assignment has its own learned weights. The remaining 100 cases rule out solutions only within the searched family and constraints. The experiment does not test mid-string switching, how to learn the task selector or whether primes are necessary.

[Search sizes](structured/search.csv) · [All fitted assignments](structured/assignments.json) · [All assignment checks](structured/permutations.csv)

## Cost and scope

The ten-cell model stores 100 recurrent entries, 20 input entries, ten readout entries, one bias and five moduli, totaling **136 scalars** including zeros. Five independent models store 660 scalars. Coefficients fit in signed bytes and the chosen primes each fit in one byte. Intermediates use wider integers. The recurrent state uses 20 logical bits for ten cells. These are representation counts, not measured memory or speed. The structured fit zeros out six cells by design. An independently specialized sparse baseline could also use fewer parameters. This result establishes shared computation for five small finite-state tasks. It does not establish a compression or training advantage over a competitive multitask baseline.

## Reproduce

Use Python 3.11, uv and clang++ from the repo root. No GPU is needed. The first two commands use the saved shared model. The training commands require fresh output directories. Repeating the local experiment reproduced the weights, search results and all measurements except timings.

```sh
uv run --frozen python -m prime_neuron.mod_tasks_trace 0110111
uv run --frozen python -m prime_neuron.mod_tasks_trace 0110111 --modulus 13 --steps

uv run --frozen python -m prime_neuron.mod_tasks_direct --out runs/modulus-tasks-v1/direct
uv run --frozen python -m prime_neuron.mod_tasks_solve --out runs/modulus-tasks-v1/structured
uv run --frozen python -m prime_neuron.mod_tasks_report --root runs/modulus-tasks-v1
uv run --frozen python -m unittest discover -s tests -p 'test_mod_tasks*.py'
```

[Trace a model](../../prime_neuron/mod_tasks_trace.py) · [Aggregate and verify](../../prime_neuron/mod_tasks_report.py) · [Current design](../../LATEST_DESIGN.md)
