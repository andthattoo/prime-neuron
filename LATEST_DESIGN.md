# Two cells fitted from examples

Each model stores eight signed three-bit weights and three four-bit codes. The caller chooses a task slot for the whole word. The code selects p = 2 + code. Both cells read the previous two states and write simultaneously. The first cell's high bit gives the final answer. Total model storage is **36 bits**, with four more bits of active state.

The [fitter](tools/fit_examples.cpp) receives three anonymous labels for each selected word. Missing labels impose no output constraint. A missing prefix still carries a state if a longer example uses it. The fitter chooses the eight weights and three codes. The architecture supplies the update, decoder, zero reset and readout. Short labels constrain the first cell. If even freely chosen hidden states cannot explain the remaining labels, the fitter discards that branch before trying complete weights.

## A learned model

The [first dense fit](results/03-example-fit/frozen.csv) took 389 complete weight proposals. Its three slots use the same weights.

```python
def predict(bits, slot):
    p = 2 + (15, 2, 3)[slot]
    a = b = 0
    for x in map(int, bits):
        za = -2 * a - 2 * b + (1, -2)[x]
        zb = -a - 3 * b + (-3, -4)[x]
        a, b = (za % p) & 3, (zb % p) & 3
    return int(a >= 2)
```

For input `110` the model gives these answers.

| Slot | p | State after each bit | Rule | Answer |
|---|---|---|---|---|
| 0 | 17 | (3,1) → (3,3) → (2,2) | First bit one? | Yes |
| 1 | 4 | (2,0) → (2,2) → (1,1) | Last bit one? | No |
| 2 | 5 | (3,1) → (0,0) → (1,2) | Odd number of ones? | No |

## Sampling examples

The smallest confirmed setting used all 30 nonempty words through length four and 38 random words of lengths five through seven. Each fit saw 68 examples per task. In 490 of 500 trials, all 15 separate fits passed verification on every nonempty word. Search costs depend on which prefixes have labels. The result is specific to this solver, work limit and task pool.

[Trainability cliff](results/06-trainability-cliff/README.md) · [Matched controls and limits](results/05-matched-controls/README.md) · [Experiment 4 results](results/04-sparse/README.md) · [Sampling code](tools/sparse_fit.py) · [Dense baseline](results/03-example-fit/README.md) · [How capacity was established](results/02-selectable-moduli/README.md)
