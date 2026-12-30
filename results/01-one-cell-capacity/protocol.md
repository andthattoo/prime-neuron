# Experiment 1 — One-cell capacity protocol

Determine exact representational capacity before considering a new training algorithm. Every configuration denotes three Boolean functions. Query a slot externally, reset the state to zero and keep the same slot throughout one nonempty binary word. Leading zeros count. Read out 1 exactly when the final state is 2 or 3. Each slot has two bits of recurrent state. The common reset and output test are fixed operations.

Let z = w h + E[x]. Signed bytes range from −128 to 127, signed nibbles from −8 to 7. Use nonnegative remainders, wide intermediate arithmetic and no wraparound before applying the update.

| Arm | Update in slot j | Model storage |
|---|---|---|
| Prime | (z mod p[j]) mod 4, p = (5, 7, 11) | 3 signed bytes + 3 fixed unsigned nibbles |
| Composite | Same, p = (6, 9, 10) | 3 signed bytes + 3 fixed unsigned nibbles |
| Biased clip | clip(z + b[j], 0, 3) | 3 signed bytes + 3 independently variable signed nibbles |
| Independent clip | clip(z, 0, 3), separate w, E[0], E[1] per slot | 9 signed nibbles |

All are **36 logical model bits**. The moduli consume 12 of those bits even though fixed. The others have 36 free bits. The mode signal, loop code and shared fixed operations cost the same in the accounting. Do not count a packed search representation as a model. No task-specific head, uncounted learned mapping, training data or fitted readout.

## Primary endpoints

1. Count distinct nonconstant Boolean functions per slot and across slots. Equivalence must hold over all finite nonempty binary words.
2. Count distinct ordered triples of pairwise different nonconstant functions, each produced by a single legal model.
3. Repeat (2) restricted to the nine named targets. There are 9 × 8 × 7 = 504 possible ordered triples. Also report unordered sets of three, accepting any slot permutation.

The targets are odd count of ones, first bit, last bit, penultimate bit (false at length one), contains 11, contains 01, binary value divisible by three, count of ones divisible by three, and strictly alternating adjacent bits (true at length one). Zero is divisible by three. The count-mod-three task needs a Boolean readout. Use residue 0 as primary and show the two other residue choices separately.

## Decision rule

The proposed hurdle for continuing is at least twice the best clipped control's joint count, strictly more named triples than the best clipped control, and competitive inference cost. A gain confined to raw counts fails the usefulness criterion. If a composite bank matches or beats the prime bank, drop a prime-specific claim. These thresholds are research priorities. A tie on named triples gives no positive evidence of usefulness. Report tradeoffs if no approach dominates. Benchmark complete single-stream inference separately with the same input schedule. No inference-time cutoff was agreed, so report the actual cost ratios.

## Diagnostics

Measure the fraction of individually feasible triples that survive joint sharing, for all functions and for named targets. The denominator lets the three slots use separate weights from their own respective families. This gives an upper bound that can exceed the 36-bit model budget. Inspect the per-slot target sets. Different periods and common factors confound any comparison of the two fixed modulus banks.
