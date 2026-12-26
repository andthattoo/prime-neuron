# Can three two-bit neurons learn to share memory?

**Yes. The most surprising solution encoded a digit flag in the parity of the spike count.** Seven of nine exact firing models discovered that code. A plain sum of states, a learned weighted sum and a dense integer RNN were all reliable on this task. We found no accuracy advantage for the learned weights or for modular arithmetic over the dense RNN.

[Saved models](models.json) · [Training](training.csv) · [Individual cells](neurons.csv) · [All reachable contexts](states.csv) · [Validation](validation.csv) · [Tests](../../tests/test_delayed.py)

## Task

Count a letter if the character **exactly three positions earlier** was a digit. The two intervening characters can be anything. There is no reset. For example, `7abz` counts the `z` and `123abc` counts all three letters.

The relevant history is three digit flags, with zeros before the start. Appending one, two and then three letters reveals the oldest, middle and newest flags through successive count increments. All eight histories therefore require distinct joint states. The output count is write-only.

## Five paired runs per seed

Every row uses three synchronous cells with values 0–3, initialized at zero. A shared type of readout sees all **old** states and the current token code. The table counts fits certified for every possible string. The last two columns count certified fits where three different neurons can each identify a different lag.

| Model | Certified | Mean exact count at 4,096 | Median proposals | Three distinct lags from start | After ≥3 characters |
|---|---:|---:|---:|---:|---:|
| Independent | 0/12 | 0.42% | 2,000,000 | 0 | 0 |
| Shared firing count | 9/12 | 75% | 1,457,820 | 0 | 0 |
| Shared state sum | 12/12 | 100% | 262,819 | 2 | 5 |
| Learned weighted sum | 12/12 | 100% | 208,261 | 2 | 6 |
| Dense clipped RNN | 12/12 | 100% | 208,309 | 1 | 1 |

We measured a lag as decoded if *every* reachable occurrence of a cell value implies the same digit flag for that lag. State labels can be permuted. A cell can carry extra information. A match does not imply exclusive dedication. The warm-up check starts from every reachable pair, advances by all three-character continuations and repeats the same decoding test on the resulting set. This distinguishes ambiguous initialization from persistent ambiguity.

- All 45 exact models jointly encoded the three flags. Only 5 had the three-way assignment from the start, rising to 12 after warm-up.
- In 40/45 exact models at least one neuron individually decoded a lag from the start. One model even ran with an unused cell (state sum, seed 48).
- Clamping a cell to zero changed the computed function for 134 of 135 cells in exact models. Removing just its outgoing messages changed it for 102. A cell can be essential to the output without broadcasting.

## What did each cell learn?

Let x, y and z be the newest, second and third most recent digit flags **before** reading the next character. Examples below were selected after the runs to illustrate different mechanisms.

| Model and seed | A | B | C |
|---|---|---|---|
| Independent 50 | x | No exact lag | No exact lag |
| Firing 48 | x XOR y | x | z |
| State sum 46 | z after warm-up | y after warm-up | x after warm-up |
| Weighted 45 | x | z and extra context | y |
| Dense 42 | y | x | z and extra context |

### A shared firing count transmits the middle bit

In firing seed 48, A takes value 2 when x and y differ, B takes value 2 when x is 1, and C takes value 3 when z is 1. Otherwise each is zero. Only state 2 broadcasts a spike.

| x | y | A spike | B spike | Total spikes | Odd? |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 | 1 |
| 1 | 0 | 1 | 1 | 2 | 0 |
| 1 | 1 | 0 | 1 | 1 | 1 |

The total loses the identity of the sender. Its parity still equals y. C selects prime 773 for even totals and 2,729 for odd totals because its index is `(65 + 128 F) mod 256`. Its embedding is 11 for both token types, giving next states 0 and 3. At the next step, the head counts if C is 3 and the new token is a letter.

Muting either A or B changes the output on `0aa`. Muting C has no effect because C never spikes. Clamping C breaks `0aaa`. The parity relationship holds across every reachable history in firing seeds 43, 44, 47, 48, 49, 50 and 53. This was a post-fit observation. The search favored simple strides including 128, which makes parity easy to express.

### A listener with no broadcast weight

Weighted seed 45 learned sender weights (2, 0, 2). A stores 3x, C stores 2y and B stores z × (3 − y). The field takes values 0, 4, 6 or 10. B never contributes to that field. It reads the messages and is the only cell with nonzero weight in the output head. Muting A or C breaks `0aaa`. Muting B leaves all counts intact, while clamping B removes the response.

### Why independence fails

In independent seed 50, both `0aa` and `0a0a` lead to (0, 0, 2), even though appending an `a` should increment the count only for the first. This is a general limitation for this task.

The [exhaustive check](../../tools/independent_bound.cpp) allows any deterministic four-state update for each independent cell on a binary alphabet, even a completely arbitrary memoryless readout. It enumerates 5,477 single-cell machines up to relabeling and unreachable rows. For every unordered pair, it lists collisions of joint states on the 255 prefixes of length 0–7. Whenever two colliding prefixes have different padded three-bit histories, the third cell must distinguish them. Intersecting the sets of eligible third cells leaves **no candidate for any of the 15,001,503 pairs** ([output](independent-bound.txt)). This includes machines with extra states per history. It assumes fixed starts and no external clock, count feedback, skip connections from earlier inputs or other memory.

## Training and checks

1. Each of seeds 42–53 permutes 36 lowercase letters and digits into opaque IDs. The learner has a two-group prior. It probes one random position of a random template with all 36 substitutions, repeating with fresh templates until two final totals appear. Equality of those totals determines the two groups. Group zero contains opaque ID zero. This is active, contrastive data collection with whole-string labels only.
2. Add 16 distinct random binary patterns per length 5–12, filling each position uniformly from its true class during data generation. Keep all probes. Each seed supplied 164–380 labeled strings and 129–142 unique grouped strings after removing duplicates. No internal state, lag, target pulse, prefix label within an example or neuron role is supplied. All arms receive identical grouped examples per seed.
3. [Direct search](../../tools/delay_direct.cpp) minimizes summed absolute error on final counts. It mutates parameters, accepts ties, restarts after 1,800 proposals without strict local improvement and stops at the first perfect training fit or two million evaluated proposals. A training-only cache reuses cell evaluations. Proposals favor simple weights, equal embeddings, quarter-bank strides and occasional cancellation of self-broadcast. These choices were explored in pilots. The experiment matches example sets and proposal ceilings. Training FLOPs, actual proposals and parameter counts differ. The times in training.csv include native process overhead under four concurrent jobs. These are small development runs, unsuitable for claiming an efficiency ranking.
4. [Verification](../../prime_neuron/delayed.py) explores all reachable pairs of joint state and three-bit reference history, at most 512. It checks both token classes and every character assignment at the output and successor step, recording a shortest failing prefix. Equal pulses on all edges imply equal totals for any length up to count overflow. All zero-error training fits passed. Separate paired validation uses balanced random digit/letter strings of lengths 16, 64, 256 and 4,096, with 2,048, 1,024, 512 and 256 examples per length.

### Model details

The shared head emits one if `w · h + u × token + bias ≥ 0`. All five parameters are integers from −8 to 8. The head has no recurrent state. The count is never returned to the cells.

The four modular variants use per-cell parameters `[a,b,c,e0,e1,s]`. The field F is zero, the number of old states equal to 2, the sum of old states, or the sum weighted by each sender's s. Coefficients a, b, c are bytes, both token embeddings are four bits, and s ranges from −3 to 3. All modular cells use the same frozen bank of 256 primes as the previous small-prime experiment.

```python
p = bank[(a * h_i + b + c * F) % 256]
next_i = (((embedding[token] + 1) << 48) % p) & 3
```

The dense baseline uses three ordinary affine recurrent rows with parameters `[wA,wB,wC,u,bias]` from −3 to 3, clipped to 0–3. With all 36 character slots, head, fixed bank, shift and even unused coefficient slots charged, storage is 316 scalars per modular model and 56 per dense model. Six logical bits describe the recurrent states. The arithmetic and external counter use wider integers.

### Inspection files

In [neurons.csv](neurons.csv), cells 0, 1, 2 are A, B, C. Digits in `lags` and `warm_lags` denote separately decodable positions. Each entry in `xor` describes a decodable parity over the listed positions. `lags_without` probes the other two cells together. `mute_change` gives a shortest string whose count changes when this cell's outgoing messages to other cells are removed, preserving its self-feedback and readout. `clamp_change` holds it at zero instead. Empty witnesses mean no output difference anywhere. These are comparisons to the original model, even for imperfect fits.

[states.csv](states.csv) lists every reachable state and history, oldest bit first. A representative prefix uses `0` for a digit and `a` for a letter. Field values and next output pulses use that row as the old state. In [training.csv](training.csv), `field_lags` and `parity_lags` apply the exact decoder to the field and its parity.

## Reproduce

Use Python 3.11, uv, and clang++ with C++17. The original runs used Apple Clang 21 on an M1 Max. Run from the project root with fresh directories.

```sh
uv run --frozen python -m prime_neuron.delay_trace 7abz --arm firing --seed 48
uv run --frozen python -m prime_neuron.delay_trace 7abz --arm weighted --seed 45 --mute C
uv run --frozen python -m prime_neuron.delay_fit --out runs/delay-repeat
uv run --frozen python -m prime_neuron.delay_fit --compact --out runs/compact-repeat
clang++ -O3 -std=c++17 tools/independent_bound.cpp -o runs/independent_bound
runs/independent_bound
uv run --frozen python -m unittest discover -s tests
```

All 120 selected models and their validation results matched a repeat run. See the [follow-up on simpler representations](../delayed-compact-v1/README.md) for the tie-break experiment.
