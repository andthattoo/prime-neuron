# Experiment 1 — A two-bit recurrent cell

Can three functions share three integer weights? Select one modulus for an entire binary string. Reset the cell to zero for each question.

## Write and read

For each bit, multiply the previous state by `w` and add the input weight for that bit. Take the nonnegative remainder under the selected modulus and keep its two low bits.

```python
h = ((w * h + E[bit]) % p) & 3
```

After the final bit, states 2 and 3 mean yes. The weights use three signed bytes. The three fixed moduli use four bits each, bringing model storage to 36 bits. The two-bit state is separate.

## What the search finds

We supply the update, the moduli, the initial state and the readout. The [enumerator](prime_neuron/mod_capacity.py) tries every legal weight tuple without training data. It groups models that agree on every nonempty input.

One solution uses `w = -119` and `E = (-55, -43)`. For the input `110`, all three passes see the same bits.

| Modulus | State after each bit | Question | Answer |
|---|---|---|---|
| 5 | 2 → 0 → 0 | Odd number of ones? | No |
| 7 | 2 → 2 → 1 | Last bit one? | No |
| 11 | 1 → 3 → 2 | Penultimate bit one? | Yes |

[Experiment 1 results](results/01-one-cell-capacity/README.md) · [Model coefficients](results/01-one-cell-capacity/witnesses.csv) · [Bank comparison](prime_neuron/mod_capacity_banks.py)
