# 23: Full experiment runs (HITL)

**What to build:** the committed results that answer the success criterion.

**Lands in:** PR 4 · Must · spec Verification Plan, "Experiment"; item 24

**Blocked by:** 20 (Pilot run with a real LM), 22 (Report script)

**Status:** in-progress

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
