# Shared Event Memory

**A query asks what one neuron was doing the last time another neuron entered a particular state.**

The current model has 32 two-bit neurons, 745 stored parameters and **1 KiB of snapshot memory per stream**. It reads records containing a key and three values. A query asks for one field of the latest record with a given key.

## How it works

1. **Encode.** Each neuron reads one column and uses a learned embedding and a selected prime to emit a state from 0 to 3.
2. **Remember.** Pack all 32 states into one 64-bit snapshot. Each neuron saves that snapshot in its slot for the state it just emitted. This overwrites the previous snapshot for that event.
3. **Recall.** The key selects a neuron and state. The field selects a different neuron inside that snapshot. A learned decoder converts its two bits into the answer.

For example, one model answered a query for key 0, field 0 by reading neuron 16 from the last snapshot in which neuron 7 emitted state 1. Its decoder turned the saved state 1 into **2**, the correct value. That key and field had never appeared together in a training query. [Follow the eight records](results/recall-v1/trace.csv).

## What was learned

We supplied the four slots per neuron and the rule that the latest write wins. A centralized search used only final answers to learn cell roles, encodings and addresses. Sharing parts of an address across queries let all five runs solve all 36 key–field combinations, including six held out during training.

This result covers structured records where the requested key is present. It leaves open whether the same mechanism can discover useful events in raw text.

[Implementation](prime_neuron/recall.py) · [Experiment and Transformer comparison](results/recall-v1/README.md) · [Learned addresses](results/recall-v1/events/routes.csv)
