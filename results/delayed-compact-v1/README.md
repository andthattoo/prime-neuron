# Does preferring fewer cell values encourage specialization?

The [primary experiment](../delayed-v1/README.md) found five exact models whose three lags could each be decoded by a distinct neuron from the start. In this exploratory follow-up, the number fell to two. We have no evidence that this particular preference reliably induces one neuron per lag.

We reused the same 12 seeds, model families, training strings, final totals and two-million-proposal limit. On ties in absolute count error, the learner now favors fewer distinct states beyond two per cell, measured on training trajectories including the initial zero. It minimizes `7 × sum_absolute_error + sum(max(0, distinct_values_i − 2))`. The penalty is at most six, so one fewer error always wins. Search stops at the first perfect fit regardless of the penalty. No lag or role labels were added.

| Model | Certified | Distinct lag assignment from start | After ≥3 characters |
|---|---:|---:|---:|
| Independent | 0/12 | 0 | 0 |
| Shared firing | 9/12 | 0 | 0 |
| State sum | 11/12 | 1 | 4 |
| Weighted sum | 12/12 | 1 | 6 |
| Dense clipped RNN | 12/12 | 0 | 0 |

Among the 44 exact fits, 13 used only eight reachable joint states, up from 6 of 45 in the primary run. Compact state use and individually interpretable memory are different properties. These small, paired development runs do not establish a general effect.

[Saved models](models.json) · [Training](training.csv) · [Cell diagnostics](neurons.csv) · [Reachable states](states.csv) · [Validation](validation.csv)

See the [protocol and reproduction commands](../delayed-v1/README.md#reproduce). Add `--compact` to the replay command to select this archive.
