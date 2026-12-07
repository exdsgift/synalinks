# 23: Full experiment runs (HITL)

**What to build:** the committed results that answer the success criterion.

**Lands in:** PR 4 · Must · spec Verification Plan, "Experiment"; item 24

**Blocked by:** 20 (Pilot run with a real LM), 22 (Report script)

**Status:** done

- [ ] LM runs at budgets 0 and 25 for seeds 0, 1 and 2, each passing the cap check, on the model chosen in ticket 20
- [ ] Random search at 25 evaluations for the same seeds; backprop for the same seeds if ticket 21 is done
- [ ] Budget 10, with random search at 10, only if the cap minus the spend so far covers 3 more LM runs
- [ ] `report.py` has run; each flagged snippet is reviewed by hand and the outcome noted
- [ ] Result files, trajectories, summary and plots are committed

## Outcome so far (2026-12-07)

Full set run on `openrouter/anthropic/claude-sonnet-5.5`, results in the experiment worktree (`examples/weight_space_programming/results/`, not committed yet). Total LM spend $0.459 with the pilot, far under the $32.40 cap.

| Condition | s0 | s1 | s2 | Mean |
| --- | --- | --- | --- | --- |
| LM, budget 0 | 0.489 | 0.529 | 0.500 | 0.506 |
| LM, budget 10 | 0.489 (API error) | 0.942 | none (API error) | 0.715, 2 seeds |
| LM, budget 25 | 0.962 | 0.529 (API error) | 0.942 | 0.811 |
| Random search, budget 10 | 0.513 | 0.578 | 0.500 | 0.530 |
| Random search, budget 25 | 0.533 | 0.578 | 0.500 | 0.537 |
| Backprop (lr 0.003 every seed) | 0.972 | 0.970 | 0.969 | 0.970 |

`report.py` verdict: **Met** (budget 25 − budget 0 = +0.305; budget 25 − random 25 = +0.274).

**API failures.** Three runs failed on OpenRouter, not on the agent:
- b25 s1 and b10 s0: a 404 "No endpoints found that can handle the requested parameters" (failed routing step "Filter by Parameters") after a few turns. The agent failed, and the fallback kept the parent network.
- b10 s2: the same 404 on the first call, so no LM call succeeded and no result file was written.

The cause: `LanguageModel` sets `provider.require_parameters=True` for OpenRouter. When the endpoints that accept every parameter are unavailable, routing has nowhere to go. The errors came at 10:39–10:44 while other runs succeeded in between, so they were intermittent. b10 s1 also hit 402 `in_flight_budget_exhausted` (credits) and recovered on retry.

**Snippet review.** No snippet was flagged. I read every snippet of b25 s0, b25 s2 and b10 s1 by hand. All of them are hand-written hypotheses with no data access:
- a sign test or linear separator;
- XOR;
- an L1 radius made of 4 ReLUs;
- an octagon made of 8 ReLUs;
- a 1-D sweep of the threshold through `evaluate`.

None of them uses a gradient or a fit, and no search ran inside the sandbox. A failed run's trajectory is lost (`last_trajectory=None`), so for b25 s1 and b10 s0 the report shows "Snippets run: 0" even though code did run. The b25 s1 trajectory, read from the warning, also shows the agent changed `units` without updating `build_config` and got the `InvalidNetworkError`.

**Open:** rerun the three API-failed runs (keeping the failed files and their cost) or report them as they are; then commit.

## Rerun 1 (2026-12-07) and the cause of the 404

The rerun of b25 s1, b10 s0 and b10 s2 failed again:
- b25 s1: a DNS error inside Docker, which was transient.
- b10 s0: a DNS error, then a 404.
- b10 s2: a 402, then a 404 after 4 turns, ending at 0.492.

All three files are set aside as `results/rlm_apierror_*.json`. The report ignores them, but their cost still counts against the cap.

**Root cause of the 404.** None of the five OpenRouter endpoints of Claude Sonnet 5.5 lists `temperature` among its supported parameters. `LanguageModel` sets `provider.require_parameters=True` on every call that uses a schema. A test of six tiny requests showed the effect: require_parameters with temperature gives a 404 every time (2/2), and without temperature it succeeds (2/2).

Tool calls carry no schema, so they were never affected. That is why the runs failed only when the agent fell back to a call that uses a schema.

**Fix:** `task.py` and `run_rlm.py` stop sending a temperature, and the spec's LM settings are amended. The 404 never affected the runs that succeeded, because they made only tool calls, and the endpoints ignore an unsupported temperature anyway. Their settings are therefore unchanged in practice. `run_rlm_test.py` and `report_test.py` pass (14).

**Credit:** the OpenRouter account has $1.39 left, which explains the 402 `in_flight_budget_exhausted`. A second rerun waits for the user to top it up.

Upstream candidate: `LanguageModel` could drop `temperature` for OpenRouter models that do not support it, instead of letting `require_parameters` fail.

## Final runs (2026-12-07): the delivered set

The OpenRouter credit ran low ($1.39) and the Anthropic key was not a direct API key. The final set therefore runs on **`openai/gpt-5.5`**, and every condition is redone from scratch on one commit. That commit, `c86e09b8`, comes after these changes:
- the rename to `modules/neural_networks`;
- the `build_config` hint for the agent;
- the end of sending a temperature: GPT-5.5 rejects `temperature=0` with a 400 and accepts only its default.

This set was declared the official one before its numbers were seen. The earlier Sonnet/OpenRouter files are archived locally in `.scratch/archive/sonnet-openrouter-results/`. They are not delivered.

| Condition | s0 | s1 | s2 | Mean ± std |
| --- | --- | --- | --- | --- |
| LM, budget 0 | 0.511 | 0.529 | 0.500 | 0.513 ± 0.015 |
| LM, budget 10 | 0.492 | 0.619 | 0.492 | 0.534 ± 0.073 |
| LM, budget 25 | 0.775 | 0.589 | 0.620 | 0.661 ± 0.100 |
| Random search, budget 10 | 0.513 | 0.578 | 0.500 | 0.530 ± 0.042 |
| Random search, budget 25 | 0.533 | 0.578 | 0.500 | 0.537 ± 0.039 |
| Backprop (lr 0.003) | 0.972 | 0.970 | 0.969 | 0.970 ± 0.002 |

**Verdict: Met.** Budget 25 minus budget 0 is +0.148 (needs ≥ +0.10), and budget 25 minus random search 25 is +0.124 (needs > 0). The LM spend is $1.32, plus $0.58 earlier on OpenRouter.

**Snippet review.** One snippet is flagged: b10 s0, snippet 4, which runs `np.linalg.lstsq` on the four reward margins of its own linear probes to estimate a direction. That breaks the instruction "no iterative or least-squares fitting, not even on data you make up". The agent then ignored the result and submitted `sum_neg`, a hand-written linear rule, which scored 0.492, so the breach did not improve the reward. I read the unflagged snippets of b25 s0 and s1 by hand: they hold only hand-written hypotheses, and none of them runs a fit.

**Behaviour, compared with the archived Sonnet runs.** GPT-5.5 spends its budget breadth-first:
- it proposes and evaluates large batches of fixed hypotheses (10 linear rules, then diamonds and squares);
- it reaches the radial structure late, if at all (b25 s0 found "outside square 0.8" = 0.75 on its last evaluation, and b25 s1 never tried a radius);
- it does not refine a threshold.

Sonnet tested a radius early and then swept the threshold, ending near 0.95. b10 s1 logged one OpenAI 400 on a call that was retried and went through; the run finished normally.

**Committed:** `d13e58c2` "feat(examples): add the weight space programming results" on `feat/neural-network`: 30 files with results, trajectories, summary and plots, checked free of keys.

## Rerun after the upstream sync (2026-12-07): the delivered set

CI on PR 3 failed on a Ladybug test that upstream had already fixed. The fork's `main` therefore merged upstream `main` (`3b9c6504`), and `feat/neural-network` merged that (`c7d4a781`). The merge broke 23 optimizer tests, because of two upstream changes:
- the trainer's private `_target_key` was inlined, so the optimizer now keys its target classes itself;
- tool messages carry their result as a JSON string, which the tests now parse.

The fix is `467e1e43`. The full suite gives 3478 passed, 19 skipped and 1 failed, the known root-only nproc test. Every condition was run again on `467e1e43`. The pre-sync set is archived locally in `.scratch/archive/gpt55-pre-sync-results/`, and the README cites its verdict.

| Condition | s0 | s1 | s2 | Mean ± std |
| --- | --- | --- | --- | --- |
| LM, budget 0 | 0.511 | 0.500 | 0.500 | 0.504 ± 0.006 |
| LM, budget 10 | 0.523 | 0.523 | 0.523 | 0.523 ± 0.000 |
| LM, budget 25 | 0.743 | 0.667 | 0.740 | 0.717 ± 0.043 |
| Random search, budget 10 | 0.513 | 0.578 | 0.500 | 0.530 ± 0.042 |
| Random search, budget 25 | 0.533 | 0.578 | 0.500 | 0.537 ± 0.039 |
| Backprop (lr 0.003) | 0.972 | 0.970 | 0.969 | 0.970 ± 0.002 |

**Verdict: Met.** +0.213 over budget 0 and +0.180 over random search 25. These 9 runs cost $1.47, so the LM total is $3.37 out of $32.40.

**Snippet review.** None of the 40 snippets is flagged, and none contains `linalg`, `polyfit`, `scipy`, `sklearn` or `minimize`. I read the budget 25 snippets by hand: they hold only hand-written hypotheses and their evaluation.

**Behaviour.**
- At budget 10 all three seeds submit the same rule, `x0 − x1 > 0` for "b" (0.545 on train), hence the identical 0.523.
- At budget 25:
  - s0 combines two probes into "b when |x0| > 1" and submits it without evaluating it (0.743);
  - s2 finds a lower-left corner (0.740);
  - s1 finds "outside square 0.75" (0.667).
- No run finds the ring.

**Committed:** `e8ad3fc4` "docs(examples): rerun the experiment on the merged code"; PR 3 body updated.
