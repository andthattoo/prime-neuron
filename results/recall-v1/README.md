# Learning which past neuron to read

**The event-memory model learned exact recall from final answers in all five runs.** Each learned query chooses a writer cell, one of its four states, and a different cell to read from the saved snapshot. The successful router reused parts of an address across related queries. Giving each query a separate address fit the training combinations equally well and failed on new combinations.

This was a structured test of retrieval. We supplied a latest-event memory and a discrete search procedure. The cells learned their roles and addresses through a centralized training algorithm. We did not give them targets for individual states, addresses, roles or timestamps.

## A learned read from seed 42

Each input record is a key and three independent values. The last row is a request for a key and field. The desired answer is the requested value from the latest record with that key. Here is a [real held-out query](trace.csv). All IDs are zero-based.

```text
record     key    values          cell 7     cell 16
  5          9    1  3  3            0           0
  6          0    2  1  2            1           1    save snapshot at [7, 1]
  7          5    0  2  3            2           2
  8          1    3  1  3            2           3
query        0    field 0
```

The learned route for key 0 was cell 7, state 1. This state occurs exactly when the key is 0. Field 0 selected cell 16, whose saved state was 1. Its decoder mapped 1 to the correct answer, **2**. The current state of cell 16 would have produced 3. The pair (key 0, field 0) never appeared as a training request. Both parts appeared in other queries.

Across seeds, 9–11 different cells served as event writers for the 12 keys. Some used two different states for two different keys. Exactly three additional cells supplied values in each learned solution. See [every selected route](events/routes.csv) and [the learned split of the query](events/directions.csv).

## Accuracy

Each figure is a percentage over five paired seeds, 42–46. Each seed used the same 96,000 training episodes across models. There are 2,048 validation examples per condition per seed. The accuracy of a uniform guess is 25%. A model exploiting the last record can exceed chance on several conditions.

| Model | Stored scalars | Standard | Held pairs | 12 keys | Rewrite | First of 32 | Rewrite in 32 | Four rewrites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Learned shared routes | 745 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Separate routes per query | 957 | 100 | 24.86 | 100 | 100 | 100 | 100 | 100 |
| Frozen random cells, learned shared routes | 745 | 71.44 | 71.62 | 61.54 | 78.39 | 36.19 | 59.53 | 81.52 |
| One-layer Transformer | 1,191 | 100 | 100 | 99.93 | 98.70 | 24.85 | 81.24 | 99.00 |
| Two-layer Transformer | 21,070 | 100 | 97.72 | 99.77 | 98.93 | 31.87 | 83.53 | 98.67 |
| One layer, weaker recency bias | 1,191 | 100 | 100 | 100 | 85.81 | 95.43 | 92.15 | 86.80 |
| One layer, no recency bias | 1,191 | 100 | 100 | 100 | 42.30 | 100 | 41.78 | 43.92 |

[Aggregate scores, seed SDs, worst seeds and learning curves](summary.csv) · [Event model runs](events/metrics.csv) · [Main Transformer runs](transformers/metrics.csv) · [Recency controls](controls/metrics.csv)

At 1,024 examples the shared router averaged 73.20% on ordinary recall and the small Transformer averaged 25.77%. At 16,384 examples the Transformer led 97.91% to 90.94%. Both reached 100% by 65,536. Search and gradient descent have different costs and learning curves.

### What the comparisons establish

* **The chosen historical event matters.** On standard recall, incrementing the writer index modulo 32 dropped accuracy to 32.49%. Incrementing the event state modulo four gave 25.25%. Incrementing the payload cell index gave 25.13%. Using only the last snapshot gave 34.66%. Disabling memory gave 25.90%. Reading the oldest matching event instead of the newest gave 0% on conflicting rewrites and 100% on unique keys.
* **Shared addresses generalize to held combinations.** Untied queries have no way to constrain the unused entries. Their deterministic tie break outputs zero for unseen queries. The shared router tests both assignments of the two query components to the address and the payload. Every run preferred key to address and field to payload. We designed this factorization option. The association between each ID and a specific neuron was learned.
* **The first-of-32 failure depends on positional bias.** The one-layer model favors recent records with a linear score slope of 0.25. We subsequently tried 0.0625 and zero at equal compute. A weaker bias recovers much of the long-delay result and costs accuracy on short rewrites. With zero slope, a single-layer final query cannot distinguish different permutations of the same records. The result is specific to these baselines and training distribution.
* **Latest matching event is an architectural assumption.** This memory precisely suits a last-write task. A hand-coded dictionary could solve it with only 12 × 3 × 2 = 72 payload bits for always-present queries. The experiment demonstrates discovery of working addresses. It does not show that prime arithmetic is required, or that this memory beats attention for language. Once fitted, the modular encoders can be compiled into small categorical lookup tables.

## Why the exact result extends to arbitrary lengths

The [certificate](../../prime_neuron/recall_fit.py) checks all 768 possible records for every query. For each of the 36 routes in each of the five shared models, the chosen event fires if and only if the input key matches. On every matching record the decoder recovers the requested field from the selected payload neuron. The writer and payload neuron are distinct. All 180 checks passed.

These cell emissions are deterministic functions of the current record. Thus a matching record overwrites the correct slot with a decodable answer. A nonmatching record leaves that slot unchanged. Induction gives exact retrieval for any finite sequence containing the queried key, including any number of rewrites. The certificate is specific to this input alphabet and record format. Missing keys and new symbols are outside the claim.

## Architecture and learning

There are 32 two-bit cells. Each cell has the same 14-scalar format, consisting of a selectable input column, a prime index, and twelve four-bit embeddings. Every cell starts randomly. For every record it emits

```python
symbol = record[cell.column]
state = (((cell.embedding[symbol] + 1) << 48) % bank[cell.prime_index]) & 3
```

The 32 states form one 64-bit snapshot. Each cell writes the same snapshot into its own slot for the state it just emitted, even if it stayed in that state. All slots start at zero. The query retrieves a single snapshot, selects a single two-bit value, and decodes that value. The query never writes to the memory.

The snapshot store is **1,024 bytes per stream** (32 × 4 × 8). This excludes model parameters, current state, input buffers and temporary arithmetic. Each record costs 32 emissions and 32 word writes. One query reads one word and selects two bits. Cost grows linearly with sequence length at this width. Wider populations can require multiple words per snapshot.

The [training procedure](../../prime_neuron/recall.py) uses 94 successive windows of up to 1,024 examples. Each window picks one cell and tries 16 alternatives. Eight can change a single scalar and eight resample a complete cell. A [C++ count kernel](../../tools/recall_counts.cpp) scores possible reads by tallying the observed payload state against the final answer. For any proposed population, each query can choose among 32 × 4 × 31 = 3,968 distinct writer, event and other-cell combinations. Each decoder selects the most frequent label for each state. A change survives if it strictly improves the best training accuracy for that window. All comparisons use complete candidate populations with at most one replacement.

We then refit addresses on the training prefix. The independent model assigns one route and four decoder entries per query. The shared model first pools the best address scores over one query component and then fits a common payload and decoder for each ID of the other component. It tries both directions and keeps the one with more correct training answers. The frozen control runs the same shared readout search on initial cells. Prefix checkpoints do not feed back into training. The shared model counts 448 cell scalars, the 256 primes, the fixed shift, 24 address scalars, 15 payload and decoder scalars, and one direction choice.

The [data generator](../../prime_neuron/recall_data.py) uses 12 keys, three value fields and four equiprobable values. Training has eight records followed by one query. A quarter of episodes repeat the queried key. Six of 36 query combinations are excluded throughout training. Ordinary and held queries use eight unique keys. The full-capacity condition uses all twelve. Rewrite probes force conflicting old and new values. The long probes use extra distractors with replacement and lie outside the trained length distribution. In the first-of-32 probe the target always comes first. The four-rewrite probe independently shuffles two copies of each of four distinct keys with conflicting values in all fields. This removes the shortcut of recognizing the only duplicate key.

### Compute and reproducibility

The main event training pass and final route fit perform **1,277,952,000 integer histogram increments** per seed, including scratch candidates. This excludes validation, intermediate readout refits, reductions and the frozen control. The Transformer estimates are 7.044 and 117.041 billion training FLOPs per seed. The event model reuses training examples for search and final fitting. Training examples and order match across architectures. Compute is not matched, and histogram increments are not equivalent to FLOPs. The event model ran on CPU and the [Transformers](../../prime_neuron/recall_transformer.py) used MLX on an Apple M1 Max. Each Transformer sees one token per structured record and a terminal query. All variants count frozen weights and are below 1M stored parameters.

Use Python 3.11, uv, clang++ with C++17 and MLX on Apple silicon for the Transformer runs. Run from the repository root with fresh output directories.

```sh
export VECLIB_MAXIMUM_THREADS=1
uv run --frozen python -m prime_neuron.recall_fit --out runs/recall-events
uv run --frozen --with mlx==0.33.0 python -m prime_neuron.recall_transformer --out runs/recall-transformers
uv run --frozen --with mlx==0.33.0 python -m prime_neuron.recall_transformer --recency-controls --out runs/recall-controls
uv run --frozen python -m prime_neuron.recall_report --events runs/recall-events --transformers runs/recall-transformers --controls runs/recall-controls --out runs/recall-report
uv run --frozen --with mlx==0.33.0 python -m unittest discover -s tests
```

[Event checkpoints and edit traces](events/) · [Transformer checkpoints](transformers/) · [Control checkpoints](controls/) · [Training operation counts](events/cost.csv)

We reloaded all 15 event checkpoints and checked their final scores, interventions and route certificates. All 20 saved Transformer checkpoints reproduced their seven final scores on reload. New GPU training runs may differ numerically.
