# Prime Neuron

[Latest design](LATEST_DESIGN.md) · [Experiment 1 report](results/01-one-cell-capacity/README.md) · [Protocol](results/01-one-cell-capacity/protocol.md)

## Experiment 1 — One cell, three functions, 36 bits

How many different computations can a single recurrent cell perform if we change only its modulus?

For example, the same three signed bytes compute **odd parity**, **the last bit** and **the penultimate bit**. Choose one modulus before reading a nonempty binary string. The cell starts at zero and keeps two bits of state.

```python
def predict(bits, p):
    h = 0
    for bit in bits:
        h = ((-119 * h + (-55, -43)[int(bit)]) % p) & 3
    return int(h >= 2)


#                            parity  last  penultimate
print([predict("110", p) for p in (5, 7, 11)])  # [0, 0, 1]
print([predict("100", p) for p in (5, 7, 11)])  # [1, 0, 0]
```

[Exact enumeration](prime_neuron/mod_capacity.py) found these weights. The [tests](tests/test_mod_capacity.py) verify the three functions for every nonempty binary string, including inputs with leading zeros.

### Results

Each family gets 36 bits of model storage. We count an ordered triple once if one configuration can compute three distinct, nonconstant functions. The named tasks are nine familiar binary sequence rules. Swapping two selectors changes the order but leaves the task set unchanged.

| Family | Distinct triples | Ordered triples from the nine tasks | Direct ns/bit |
|---|---:|---:|---:|
| Shared moduli 5, 7, 11 | 3,322,367 | 2 | 3.50 |
| Shared moduli 6, 9, 10 | 109,372 | 1 | 3.26 |
| Shared clipped cell with task biases | 1,032 | 0 | 2.20 |
| Three independent four-bit clipped cells | 205,320 | 0 | 2.21 |

The prime bank represented **16.18×** as many triples as the strongest clipped baseline. Direct inference took **1.59×** as long on an Apple M1 Max. Both modular banks covered the same single set of three named tasks.

In a [follow-up across 76 banks](results/01-one-cell-capacity/banks.csv), the best prime bank covered one named task set. The best composite bank covered eight. The experiment shows a capacity advantage over these clipped cells and gives little reason to require primes. Learnability remains open.

### Reproduce

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). The timing check also requires clang++ with C++17 support.

```sh
uv run --frozen python -m unittest discover -s tests -v
```

The [reproduction commands](results/01-one-cell-capacity/README.md#reproduce-locally) regenerate the exact counts, compare them with the saved files and run the [CPU benchmark](tools/cell_latency.cpp).
