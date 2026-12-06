# 18: Experiment task and random-search baseline

**What to build:** anyone can run the random-search baseline for a budget and a seed and get a result file with its test accuracy, on the fixed task: the rings data, the splits, the starting network, the program and the `fit` call. It is the first end-to-end path of the experiment and needs no API key.

**Lands in:** PR 4 · Must · spec items 19, 21

**Blocked by:** 15 (WeightSpaceProgrammer core behind the `_search` seam)

**Status:** done (branch `claude/t18-random-baseline-821e68`, commits `b01734df` and `bd813586`; reviewed by the master on 2026-12-06; merged into `feat/neural-network` at `a9be5528`)

- [x] The shared task matches the fixed parameters of item 19; the data seed is 0 for every run, and the run seed sets only the network's initialization and the random search
- [x] `run_random_search.py --budget {10,25} --seed N` uses a subclass that overrides only `_search` as item 21 describes, passes no language model, and writes its result file
- [x] `--budget 10 --seed 0` runs end to end locally, and running it twice gives the same test accuracy

## Notes from ticket 11 (2026-12-06)

- Name the starting network's `Input` and the model too (spec item 19, amended): Keras numbers auto-generated names across models in one process.
