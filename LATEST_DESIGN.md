# Two cells with selectable moduli

Store eight shared three-bit weights and three four-bit codes, **36 bits total**. The caller chooses a task slot. Decode its code to a modulus p and use it for the whole word. Each neuron reads the previous two states and the next bit. Both write simultaneously. The first neuron's high bit gives the final answer.

The [search](tools/selectable_moduli.cpp) chooses the weights and the codes together. The architecture supplies the zero reset, update rule, decoder and output threshold. We use exhaustive search without training data. Here is one network using the offset decoder.

```python
def predict(bits, slot):
    p = 2 + (2, 1, 4)[slot]
    a = b = 0
    for x in map(int, bits):
        za = -2 * a - b + (-4, -2)[x]
        zb = 2 * a + b + (-1, -3)[x]
        a, b = (za % p) & 3, (zb % p) & 3
    return int(a >= 2)
```

The three slots read the same input `110`, binary six.

| Slot | Modulus | State after each bit | Question | Answer |
|---|---|---|---|---|
| 0 | 4 | (2,1) → (1,2) → (0,3) | Odd number of ones? | No |
| 1 | 3 | (1,0) → (2,2) → (2,2) | Binary value divisible by three? | Yes |
| 2 | 6 | (0,3) → (1,0) → (0,1) | Ones count divisible by three? | No |

Moduli 2–17 provide 7.90× the ordered triples of the independent clipped baseline and cover 15 named task sets. Only 449 of 16,777,216 weight assignments can realize three distinct named tasks for some codes. Learning remains open.

[Selectable moduli](results/02-selectable-moduli/README.md) · [Fixed moduli](results/02-two-cell-capacity/README.md) · [One cell](results/01-one-cell-capacity/README.md)
