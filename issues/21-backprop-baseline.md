# 21: Backprop baseline (Should)

**What to build:** anyone can run the gradient-trained reference for a seed and get a result file with its test accuracy, on the same data and starting network as the other conditions.

**Lands in:** PR 4 · Should · spec item 22

**Blocked by:** 18 (Experiment task and random-search baseline)

**Status:** ready-for-agent

- [ ] Runs in its own process with the JAX backend, trains as item 22 describes, keeps the learning rate with the best validation accuracy, and writes its result file
- [ ] `--seed 0` runs end to end locally
