# Five tasks in one network

**Change only the modulus to change the computation.** The input is a nonempty bit string. One set of signed eight-bit weights and one yes/no readout work for all five tasks. We choose the modulus before reading the first bit and keep it fixed until the end.

| Modulus | Question | Answer for `0110111` |
|---|---|---|
| 5 | Is the number of ones odd? | Yes |
| 7 | Is the first bit one? | No |
| 11 | Is the next-to-last bit one? | Yes |
| 13 | Does `11` occur anywhere? | Yes |
| 17 | Is the binary number divisible by three? | No |

## How it works

1. Start with ten cells set to zero. Read the next bit.
2. Each cell adds its input weight to a weighted sum of previous cell states. Take the remainder under the chosen modulus and save the lowest two bits. All cells update together.
3. After the last bit, combine the cells with one fixed weighted sum. Answer yes if the score is zero or greater.

The successful network uses four cells. We supplied a flag in cell 0 that becomes one after the first bit. Cell 1 tracks parity. **Cell 2** remembers the first bit under 7 and detects `11` under 13. **Cell 3** tracks the two most recent bits under 11 and the running remainder under 17. The other six cells stay zero.

We supplied five tasks, a modulus per task and a restricted layout. The [solver](prime_neuron/mod_tasks_solve.py) found the integer coefficients and the assignment of tasks to cells from final answers on strings of lengths one through six. The dense ten-cell representation stores 136 scalars, including the five moduli. Direct joint training found no exact five-task solution in 30 runs. The structured solution passed a [check of all reachable states](prime_neuron/mod_tasks_audit.py).

[Report and checkpoints](results/modulus-tasks-v1/README.md) · [Replay the network](prime_neuron/mod_tasks_trace.py) · [Earlier counting study](results/modulus-sharing-v1/README.md)
