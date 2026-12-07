# 19: LM run script with the cost-cap check

**What to build:** anyone with an API key can run the LM condition for a budget and a seed. The script refuses to start when the run would take the spend over the cap, and writes the result file and the trajectory.

**Lands in:** PR 4 · Must · spec item 20

**Blocked by:** 16 (RLM agent search), 18 (Experiment task and random-search baseline)

**Status:** done (branch `claude/t19-lm-run-script-0249ec`, commit `8af797d0`; reviewed by the master on 2026-12-07; merged into `feat/neural-network` at `b4199060`)

- [x] Arguments as in item 20; LM settings as in item 19
- [x] The cap check sums the `cost` of the existing LM result files and refuses before training when that sum plus `--projected-cost` exceeds `--cap-usd`, with one runnable check on temporary result files
- [x] A run writes the trajectory and a result file with every field item 20 lists
- [x] The API key is read from the environment; without it the script stops with a clear error before training
- [x] No real LM is called in this ticket: the first real run is ticket 20

## Notes from ticket 18 (2026-12-06)

- Train and score through `task.run(optimizer, seed)`, which returns the test accuracy; `task.py` also holds `DESCRIPTION`, `TEMPERATURE`, `MAX_ITERATIONS`, `TIMEOUT` and `MAX_PARAMS`.
- Use the field names of `results/random_b<budget>_s<seed>.json`: `budget`, `seed`, `test_accuracy`, the five counters, `evaluate_seconds`, `wall_seconds`; add the tokens, `cost` (US dollars) and the model id.
