# Prime Neuron

**[Latest tested design · Five tasks in one network](LATEST_DESIGN.md)**

One recurrent network answers five questions about a binary string. **Only the modulus changes.** All five runs use the same input weights, recurrent weights and final yes/no readout. Choose the modulus once before the first bit.

| Modulus | Question | Answer for `0110111` | Cell that holds the input history |
|---|---|---|---|
| 5 | Is the number of ones odd? | Yes | 1 |
| 7 | Is the first bit one? | No | 2 |
| 11 | Is the next-to-last bit one? | Yes | 3 |
| 13 | Does `11` occur anywhere? | Yes | 2 |
| 17 | Is the binary value divisible by three? | No | 3 |

**Watch cell 2 on the same input.** Under 7, it remembers the first bit. Under 13, it enters state 0 when it sees consecutive ones and stays there.

```text
input         1 0 0 1 0 1 1
cell 2 mod 7  1 1 1 1 1 1 1
cell 2 mod 13 2 3 1 2 3 2 0
```

A [constrained search](prime_neuron/mod_tasks_solve.py) found these weights using final answers for the 126 nonempty strings of lengths 1–6. We supplied a start flag and required one cell to carry the input history under each modulus. The search chose which cells to reuse. The saved ten-cell model has four active cells and 136 stored scalars including zeros and moduli.

We [checked every reachable transition](results/modulus-tasks-v1/structured/states.csv) against the target rules. The model is correct for **every nonempty binary string**, including strings with leading zeros. Direct joint search solved all five tasks in **0 of 30 runs**. With separate fits for all 120 assignments of tasks to primes, the constrained search found 20 exact solutions. Whether this approach improves compression or training efficiency remains open.

[Experiment and limitations](results/modulus-tasks-v1/README.md) · [Saved weights](results/modulus-tasks-v1/structured/models.json) · [Verification code](prime_neuron/mod_tasks_audit.py)

## Try it in plain Python

This is the saved network with the six always-zero cells omitted. Each update keeps the low two bits of the nonnegative remainder. The flag `seen` tells the cells whether they have already read a bit.

```python
def classify(bits, p):
    if not bits or set(bits) - {"0", "1"} or p not in (5, 7, 11, 13, 17):
        raise ValueError("Expected a nonempty bit string and a supported modulus")
    seen = a = b = c = 0
    for bit in bits:
        x = int(bit)
        a = (((-116, 122)[x] + 125 * seen - 121 * a) % p) & 3
        b = (((44, 19)[x] - 110 * seen + 106 * b) % p) & 3
        c = (((-26, 65)[x] + 60 * seen - 86 * c) % p) & 3
        seen = 1
    return int(2 * a - 2 * b - c - 1 >= 0)

print([classify("0110111", p) for p in (5, 7, 11, 13, 17)])  # [1, 0, 1, 1, 0]
```

To [trace](prime_neuron/mod_tasks_trace.py) the full checkpoint from a checkout, use Python 3.11 and [uv](https://docs.astral.sh/uv/). Omit `--modulus` to run all five passes.

```sh
uv run --frozen python -m prime_neuron.mod_tasks_trace 1001011 --modulus 7 --steps
uv run --frozen python -m prime_neuron.mod_tasks_trace 1001011 --modulus 13 --steps
uv run --frozen python -m unittest discover -s tests -p 'test_mod_tasks*.py'
```

## One task under five moduli

Can changing the modulus change which connections a fixed neural network needs? In our [ten-neuron counting study](results/modulus-sharing-v1/README.md), nine of 30 networks learned the exact same counting rule under all five primes. In four of those nine, two connections traded roles. Cutting one broke the network under one prime, while cutting the other broke it under another. Three networks stayed correct even when we switched the prime at every character.

The clipped integer RNN solved the task in all 30 runs. The composite bank solved it more often than the prime bank. We have evidence of different circuits in the same weights, with no demonstrated efficiency advantage from primality.

## Choosing a modulus for counting

Can a recurrent neuron learn to choose a modulus from its current state, using only the final count for each training string?

**Yes, within a fixed arithmetic formula.** A neuron with two bits of recurrent state learned to route between four primes above one trillion. Small primes solved the same task. A classical two-neuron network ran about 1.9× faster on an Apple M1 Max, and composite moduli matched the prime banks in a separate test of expressiveness.

## Three neurons sharing context

The [delayed-digit experiment](results/delayed-v1/README.md) compares five ways to connect three two-bit cells. The state sum, learned weighted sum and dense RNN each learned the exact rule in 12 of 12 runs. Nine of 12 firing models succeeded. In seven of those nine, an odd number of spikes meant the character two positions back was a digit. An exhaustive check rules out three independent four-state cells under the same memory assumptions.

Only 5 of the 45 exact models assigned a distinct neuron to each of the three positions from the start. In a [follow-up favoring fewer states per cell](results/delayed-compact-v1/README.md), that happened in 2 of 44 exact models.

Replay a trained model in the checkout with `uv run --frozen python -m prime_neuron.delay_trace 7abz`.

## Learning to read past events

In the [associative recall study](results/recall-v1/README.md), 32 two-bit cells wrote snapshots into 1 KiB of memory. From final answers alone, discrete search found which cell, event and saved value to read. All five shared routers solved all 36 queries, including six held-out combinations. A 1,191-parameter Transformer also reached 100% on standard recall. Its accuracy on delayed and overwritten records depended on its positional bias.

## Try the saved models

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). Replaying saved counting models requires only NumPy. Retraining the direct searches in both modulus studies requires `clang++` with C++17 support. The Shared Event Memory training code uses `clang++` with C++17 support. Its Transformer comparisons use MLX on Apple silicon.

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
7. [One network under five moduli](results/modulus-sharing-v1/README.md) — train ten recurrent cells against the average counting loss and test which cells and connections each modulus needs.
8. [Five tasks in one network](results/modulus-tasks-v1/README.md) — change the task by changing only the modulus. Compare direct training with a constrained search and certify the answers for every nonempty string.

Each report links to the saved models, raw measurements and reproduction commands. Use fresh output directories under `runs/`. Reproducing the native benchmark requires `clang++` with C++17 support.

```sh
uv run --frozen python -m unittest discover -s tests
```
