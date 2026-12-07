# 21: Backprop baseline (Should)

**What to build:** anyone can run the gradient-trained reference for a seed and get a result file with its test accuracy, on the same data and starting network as the other conditions.

**Lands in:** PR 4 · Should · spec item 22

**Blocked by:** 18 (Experiment task and random-search baseline)

**Status:** done (branch `claude/t21-backprop-ab7e7f`, commit `bc33bd40`; reviewed by the master on 2026-12-07; merged into `feat/neural-network` at `b4199060`)

- [x] Runs in its own process with the JAX backend, trains as item 22 describes, keeps the learning rate with the best validation accuracy, and writes its result file
- [x] `--seed 0` runs end to end locally

## Notes from ticket 18 (2026-12-06)

- `task.starting_network(seed)` initializes under the NumPy backend with `keras.utils.set_random_seed(seed)`. Under jax the same seed gives different numbers, so a jax process does not start from the same weights. To start every condition from the same network, take the weights from `task.starting_network(seed)` (for example with `get_weights()`, written by a NumPy process) instead of re-initializing under jax.
