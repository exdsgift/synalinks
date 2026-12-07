# 22: Report script

**What to build:** one command turns every result file into the summary table, the verdict on the success criterion, the two plots and the list of code snippets flagged for manual review.

**Lands in:** PR 4 · Must · spec item 23

**Blocked by:** 19 (LM run script with the cost-cap check)

**Status:** done (branch `claude/t22-report-8c6b7d`, commits `165d333a` and `689e4b3a`; reviewed by the master on 2026-12-07; merged into `feat/neural-network` at `8f765727`)

- [x] Mean ± standard deviation (ddof = 1) and per-seed test accuracy per condition, cost per LM run, and the verdict as item 23 defines it
- [x] The two plots of item 23
- [x] Snippets containing `grad`, `lstsq`, `optimize`, `fit(` or `epoch` are listed per trajectory
- [x] Optional conditions (budget 10, backprop) may be missing without an error
- [x] One runnable check on synthetic result files covers the verdict both ways and the snippet flagging

## Notes from ticket 18 (2026-12-06)

- Result files hold `test_accuracy` and `wall_seconds` (names chosen in ticket 18); the RLM files add tokens, `cost` and the model id (ticket 19).

## Notes from tickets 19 and 21 (2026-12-07)

- RLM result fields: `budget`, `seed`, `test_accuracy`, the five counters, `evaluate_seconds`, `wall_seconds`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost` (US dollars), `model`. Random search: the same without tokens, `cost` and `model`. Backprop: `seed`, `learning_rate`, `test_accuracy`, `validation_accuracy` (per rate), `wall_seconds`.
- Skip `rlm_pilot_*.json` in the conditions: it counts in the cap only (ticket 20).
- A trajectory file holds `[]` when the agent call raised.
