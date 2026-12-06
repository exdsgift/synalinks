# 22: Report script

**What to build:** one command turns every result file into the summary table, the verdict on the success criterion, the two plots and the list of code snippets flagged for manual review.

**Lands in:** PR 4 · Must · spec item 23

**Blocked by:** 19 (LM run script with the cost-cap check)

**Status:** ready-for-agent

- [ ] Mean ± standard deviation (ddof = 1) and per-seed test accuracy per condition, cost per LM run, and the verdict as item 23 defines it
- [ ] The two plots of item 23
- [ ] Snippets containing `grad`, `lstsq`, `optimize`, `fit(` or `epoch` are listed per trajectory
- [ ] Optional conditions (budget 10, backprop) may be missing without an error
- [ ] One runnable check on synthetic result files covers the verdict both ways and the snippet flagging

## Notes from ticket 18 (2026-12-06)

- Result files hold `test_accuracy` and `wall_seconds` (names chosen in ticket 18); the RLM files add tokens, `cost` and the model id (ticket 19).
