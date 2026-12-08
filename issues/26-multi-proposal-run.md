# 26: Rings with several proposals per run

**Question:** design a set of runs on the rings task in which the `WeightSpaceProgrammer` makes several proposals in one `fit()`, each one starting from the network the previous ones left. The aim is the subject's §2: "writing a network from scratch, then tuning and growing it until it solves the task". Every run so far made one proposal.

**Type:** grilling (HITL), with `mattpocock-skills:grilling` and `mattpocock-skills:domain-modeling`.

**Status:** done (2026-12-08). LM runs on `28816a1a`, results and READMEs in exdsgift/synalinks#8 (`d65fcace`, `036c29a0`), waiting for the user's merge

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

Round 2 (2026-12-08, the user took the master's recommendations). All means are over seeds 0, 1 and 2, on the network kept after the proposal named; budget 25 per proposal; a verdict only when every condition it compares has its 3 seeds.
- **Criterion of A (8-unit start, K = 6).** Met if:
  1. the mean test accuracy after proposal 6 is at least the mean after proposal 1, in the same runs, plus 0.10;
  2. it is at least the mean of random search with 6 proposals of 25 evaluations, plus 0.10.
  The distance to backprop (0.970) is reported, with no threshold.
- **Criterion of B (1-unit start, K = 6)**, the registered growth criterion with 6 proposals instead of 1. Met if:
  1. the kept network has more parameters than the start (7) in at least 2 seeds;
  2. the mean test accuracy is at least the mean of backprop on the 1-unit start (`backprop_h1_s*`) plus 0.10;
  3. it is above the mean of random search on the 1-unit start with 6 proposals of 25.
  Whether the mean reaches 0.90 is reported apart, with no verdict.
- **Baselines:** random search with `--proposals 6` and `population_size=1` on both starts (no LM cost); backprop from the committed runs (no new runs); the single-proposal LM runs at budget 25 as references.

Mechanical choices, by the master:
- **Where:** the rings folder. `run_rlm.py` and `run_random_search.py` get `--proposals K` (default 1): `epochs=K` and `population_size=1`. Results go to `rlm_k6_b25_s<seed>.json` and `rlm_h1_k6_b25_s<seed>.json`, and the same names with `random_` for random search.
- **Recorded per proposal, at no LM cost:** the test accuracy, validation score and size of the network kept after it, its cost and agent turns, and its trajectory (`last_trajectory` keeps only the last, so a callback collects each).
- **Report:** a plot of test accuracy against the number of proposals for both starts, with random search and backprop as lines; the criteria are written in `report.py` and its test, and committed before any LM run of this set.

## Implementation (exdsgift/synalinks#7, 2026-12-08)

- **Commits:** `981eaebf` adds `task.run(..., proposals=K)` and `--proposals` in both run scripts. `71a6baa9` commits the criteria A and B in `report.py` and its tests, before any K=6 number. `0b4fff1d` adds the random-search runs. 167 tests pass in the container (checked by the master too).
- **Random search, 6 proposals of 25**, mean test accuracy after proposals 1 to 6:
  - default start: 0.537, 0.606, 0.646, 0.676, 0.720, 0.737;
  - 1-unit start: 0.583 flat (no child beat its parent on validation).
- **Bars the LM must clear:** criterion A, at least 0.837 after proposal 6 (0.737 + 0.10), with backprop at 0.970. Criterion B, a mean of at least 0.717 (backprop h1 0.617 + 0.10), above 0.583, with growth in 2 of 3 seeds.
- **"Best so far" is a lower confidence bound.** The best child is chosen by `reward - 0.25 / sqrt(reward_count)`, and the incumbent's count grows each epoch. Its parent rescoring adds 200, and the epoch-end validation adds another 200. A new child is scored once, on 200 samples. So it must beat the incumbent by about 0.008 to 0.018 of validation accuracy, 2 to 4 of 200 samples, to replace it. The README states this when it reports the runs.
- **The record matches the network.** `val_reward` in a proposal's record belongs to the network kept, because the trainer validates the candidate `on_batch_end` promoted, and `on_epoch_end` keeps it.
- **LM run commands:** in the worker's handover note `ticket-26-handover.md`, side-session notes folder.

## Results (2026-12-08)

- **Criterion A, met:** default start, mean 0.725 after proposal 1, 0.894 after proposal 6 (+0.170), random search 6 × 25 at 0.737 (+0.158); backprop 0.076 ahead. Per seed after 6: 0.983, 0.976, 0.724.
- **Criterion B, met:** 1-unit start, grew in 3 of 3 seeds (12, 82, 162 parameters), mean 0.897 (+0.280 over backprop h1 0.617, +0.314 over random 0.583); below 0.90.
- **How the agent solved it:** a regular polygon of ReLU half-planes, directions `(cos θ, sin θ)`, radius 1.4 to 1.5; growing adds sides. 0 of 261 snippets flagged.
- **Cost:** $8.47 for the 6 runs; total $18.37 of $32.40.
- One proposal of the 1-unit seed 2 took 74 minutes because of API timeouts and retries; it does not change the result, and the submission does not mention it.
