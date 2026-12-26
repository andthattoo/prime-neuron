# Prime Neuron

**[Latest design · Shared Event Memory](LATEST_DESIGN.md)**

Can a recurrent neuron learn to choose a modulus from its current state, using only the final count for each training string?

**Yes, within a fixed arithmetic formula.** A neuron with two bits of recurrent state learned to route between four primes above one trillion. Small primes solved the same task. A classical two-neuron network ran about 1.9× faster on an Apple M1 Max, and composite moduli matched the prime banks in a separate test of expressiveness.

## Three neurons sharing context

The [delayed-digit experiment](results/delayed-v1/README.md) compares five ways to connect three two-bit cells. The state sum, learned weighted sum and dense RNN each learned the exact rule in 12 of 12 runs. Nine of 12 firing models succeeded. In seven of those nine, an odd number of spikes meant the character two positions back was a digit. An exhaustive check rules out three independent four-state cells under the same memory assumptions.

Only 5 of the 45 exact models assigned a distinct neuron to each of the three positions from the start. In a [follow-up favoring fewer states per cell](results/delayed-compact-v1/README.md), that happened in 2 of 44 exact models.

Replay a trained model in the checkout with `uv run --frozen python -m prime_neuron.delay_trace 7abz`.

## Learning to read past events

In the [associative recall study](results/recall-v1/README.md), 32 two-bit cells wrote snapshots into 1 KiB of memory. From final answers alone, discrete search found which cell, event and saved value to read. All five shared routers solved all 36 queries, including six held-out combinations. A 1,191-parameter Transformer also reached 100% on standard recall. Its accuracy on delayed and overwritten records depended on its positional bias.

## Try the saved models

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). The counting models require only NumPy. The Shared Event Memory training code uses `clang++` with C++17 support. Its Transformer comparisons use MLX on Apple silicon.

```sh
git clone https://github.com/andthattoo/prime-neuron.git
cd prime-neuron
uv sync --frozen
uv run --frozen python -m prime_neuron abc7abcdefg
```

Count the 3rd, 7th, 11th and every subsequent fourth letter in a run. A digit resets the run. The first run in `abc7abcdefg` contributes one match and the second contributes two.

```text
input     abc7abcdefg  count
small     31203120312  3
large     13201320132  3
neural    13201320132  3
```

Each digit in a model row shows its state after reading the character above it. All three models count visits to state 2. The small-prime model uses a different internal numbering and still counts at exactly the same positions.

## What the neuron learns

The four-state experiment starts with `h = 0` and `count = 0`. For each token, the modular neuron computes

```python
p = bank[(a * h + b) % 256]
h = (((embedding[token] + 1) << 48) % p) & 3
count += int(h == 2)
```

The learner chooses the token embeddings and coefficients `a` and `b` by discrete search. We supply the bank, update formula and counting condition. Only the low two bits survive to the next step. The arithmetic uses wider integers. A separate integer holds the output count and never feeds back into the cell.

## Four-state comparison

All three models had two bits of recurrent state, 16 trainable bits for the update and the same assumption that tokens form two groups. Training used randomly permuted character IDs and final counts. We matched examples and learned bit budgets. Training compute and total storage differed.

| Model | Exact fits across 30 seeds at 384 strings | Stored scalars | Median ns/token on M1 Max | Four-state rules covered on two symbols |
|---|---:|---:|---:|---:|
| Small primes | 30/30 | 295 | 7.27 | 10,363 / 10,363 |
| Trillion-scale primes | 30/30 | 295 | 7.31 | 10,363 / 10,363 |
| Two threshold neurons | 30/30 | 44 | 3.80 | 868 / 10,363 |

We checked exact fits by exploring every reachable model and reference state pair over all 36 characters. The last column comes from a separate exhaustive enumeration with two input symbols. A composite bank covered all 10,363 rules too. These experiments give no evidence that primality or larger moduli improve this task.

## Experiment reports

1. [Fixed selector](results/prime-count-v1/README.md) — count letters immediately following digits. Multiple prime and composite pairs implement the learned behavior.
2. [Learned routing](results/routed-count-v1/README.md) — learn which modulus to use and examine where short training strings leave ambiguity.
3. [Trillion-scale moduli](results/wide-count-v1/README.md) — keep two bits of state, inspect failed fits and test composite replacements.
4. [Four necessary states](results/four-count-v1/README.md) — prove the state requirement and compare correctness, rule identification, coverage and native inference time.
5. [Delayed digit](results/delayed-v1/README.md) — trace individual neurons and silence broadcasts to test which messages matter.
6. [Associative recall](results/recall-v1/README.md) — inspect learned memory addresses, exhaustive correctness checks and Transformer controls.

Each report links to the saved models, raw measurements and reproduction commands. Use fresh output directories under `runs/`. Reproducing the native benchmark requires `clang++` with C++17 support.

```sh
uv run --frozen python -m unittest discover -s tests
```
