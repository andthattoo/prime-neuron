# Experiment 2 — Two cells at 36 bits

Does changing the modulus still buy more distinct triples than spending the same storage on three small, separate networks? This is a capacity test with exact search. The independent baseline was piloted before running the shared banks.

Use Experiment 1's [three slots, nine primary targets and distinctness rules](../01-one-cell-capacity/protocol.md). Each pass starts at (0, 0) and uses one externally selected slot. Each input bit x updates both cells simultaneously from the **old** state.

```text
z[i] = W[i,0] * h[0] + W[i,1] * h[1] + E[i,x]
modular       h'[i] = (z[i] mod p[slot]) mod 4
clipped       h'[i] = min(3, max(0, z[i]))
output        h[0] >= 2 after the last bit
```

Remainders are nonnegative. Each model has four active state bits, four recurrent terms and two input lookups per step. Use wide arithmetic. No trained output head, external memory, extra bias or learned transition table.

| Family | W and E | Selectors | Total |
|---|---|---|---|
| Prime | 8 shared signed 3-bit values in −4…3 | 5, 7, 11 at 4 bits each | 36 bits |
| Composite | Same | 6, 9, 10 at 4 bits each | 36 bits |
| Independent clip | Per slot, 4 signs (±1) for W and 4 unsigned 2-bit values for E | Choose one of three separate networks | 36 bits |
| Binary clip, diagnostic | Per slot, 8 signs (±1) for W and E | Same | 24 bits |

Compare the first three rows at equal stored bits. Compare the last row to the modular rows separately if the fixed moduli are considered free. This second accounting matches the number of adjustable bits. Both comparisons change quantization across families. Neither isolates neuron count or proves optimal bit allocation.

## Scoring

Count unique functions per slot and in their union, then distinct ordered triples of pairwise different nonconstant functions over **all nonempty binary words**, including leading zeros. Repeat for the original nine tasks, counting both ordered triples out of 504 and unordered sets out of 84. Keep the positive residue for the ones count at zero. The main question is whether the modular banks clear the previous 2× raw capacity hurdle and cover strictly more named triples than the 36-bit clipped baseline. Failure on either metric ends the case for scaling this design under this criterion. Time per bit would be a separate test if both pass.

Enumerate all 2²⁴ assignments per fixed bank. For independent networks enumerate every single-slot assignment. If N distinct nonconstant functions survive, all N(N−1)(N−2) valid ordered triples are realizable. Apply the same formula to named functions. Use exact equivalence by minimizing reachable finite automata, with no length cutoff or probabilistic equality test.
