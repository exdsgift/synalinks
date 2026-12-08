# 26: Rings with several proposals per run

**Question:** design a set of runs on the rings task in which the `WeightSpaceProgrammer` makes several proposals in one `fit()`, each one starting from the network the previous ones left. The aim is the subject's §2: "writing a network from scratch, then tuning and growing it until it solves the task". Every run so far made one proposal.

**Type:** grilling (HITL), with `mattpocock-skills:grilling` and `mattpocock-skills:domain-modeling`.

**Status:** round 1 answered, round 2 asked (2026-12-08)

## Facts (read from the code on `feat/neural-network`, 2026-12-08)

- **One proposal is one epoch.** `task.run` calls `fit(..., batch_size=200, epochs=1)`: one batch per epoch, so `epochs=K` gives K proposals. `max_evaluations` is a budget per proposal, so K proposals of budget 25 use up to 25K evaluations.
- **The next parent.** After epoch 0, `Optimizer.on_batch_begin` draws the parent at random among `best_candidates`, the best `population_size` children (default 10) by `candidate_score`, a lower confidence bound (`reward - 0.25 / sqrt(reward_count)`) of the validation reward. With K ≤ 10 and the default, the parent is any earlier child, a bad one included. `population_size=1` makes it always the best so far.
- **The starting network never enters the population.** `maybe_add_candidate` appends every child, whatever its validation reward. `on_train_end` assigns the best child. So:
  - with one proposal, the child replaces the start whatever its validation score: the validation split chooses nothing;
  - with K proposals, the validation split chooses among the K children, and proposal 2 starts from a child even if it is worse than the start.
- **No memory across proposals.** Each proposal is a new agent in a new sandbox, which sees the parent network, `parent_reward` (its mean reward on the training batch) and its budget, and nothing of earlier proposals (ticket 09).
- **Only the last trajectory is kept.** `WeightSpaceProgrammer.last_trajectory` is overwritten by each proposal; the counters are running totals over the run.
- **Cost and time of one proposal at budget 25**, from the 6 runs of `rlm_b25_s*` and `rlm_h1_b25_s*`: $0.19 to $0.26 (mean about $0.22), 141 to 209 s.
- **Spend:** $9.90 of $32.40, so $22.50 left.
- **References already measured** (3 seeds): LM b25 0.717 ± 0.043, b50 0.805 ± 0.130, random search b50 0.532 ± 0.046, backprop 0.970 ± 0.002; from the 1-unit start, LM b25 0.656 ± 0.054, random search 0.583 ± 0.053, backprop 0.617 ± 0.002.

## Found in passing

The root README and the demo README say that the validation half "decides what survives". With one proposal per run it chooses nothing (see above). The spec says it right ("Across proposals, the outer loop keeps candidates by validation reward"). Fixed in both READMEs in `b77c7318` (2026-12-08).

## Answer so far

Round 1 (2026-12-08, the user took the master's recommendations):
- **Claims and starts:** both, each with its own criterion, the default 8-unit start first.
  - **A, iterating closes the gap:** from the 8-unit start (42 parameters), test accuracy rises with the proposals.
  - **B, growing until it solves:** from the 1-unit start (7 parameters), the proposals grow the network until it solves the task.
- **Proposals:** K = 6 per run, fixed, no early stop, budget 25 per proposal; 3 seeds per start, about $8 in all.
- **Parent rule:** `population_size=1`, so each proposal starts from the best network so far by validation score. Proposal 2 starts from proposal 1's network even if it is worse than the start, which never enters the population.

Round 2 asked on 2026-12-08: the criterion of A, the criterion of B, the baselines.

Mechanical choices, by the master:
- **Where:** the rings folder. `run_rlm.py` and `run_random_search.py` get `--proposals K` (default 1): `epochs=K` and `population_size=1`. Results go to `rlm_k6_b25_s<seed>.json` and `rlm_h1_k6_b25_s<seed>.json`, and the same names with `random_` for random search.
- **Recorded per proposal, at no LM cost:** the test accuracy, validation score and size of the network kept after it, its cost and agent turns, and its trajectory (`last_trajectory` keeps only the last, so a callback collects each).
- **Report:** a plot of test accuracy against the number of proposals for both starts, with random search and backprop as lines; the criteria are written in `report.py` and its test, and committed before any LM run of this set.

