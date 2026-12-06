# 10: Count the optimizer's LMs in operational metrics

**What to build:** when a program is compiled with an optimizer that holds a language model, the operational LM metrics and `BudgetStopping` count that LM's calls, tokens and cost with the program's own LMs. An LM shared by the program and the optimizer counts once; embedding-model accounting does not change.

**Lands in:** PR 1 · Must · spec items 1-2

**Blocked by:** None (can start immediately)

**Status:** done (branch `claude/t10-lm-metrics-cf32da`, commit `afe90ec`; reviewed by the master on 2026-12-06)

- [x] A program whose optimizer holds an LM collects it; the optimizer's `sub_language_model` is collected too
- [x] A program without an `optimizer` attribute, and one whose optimizer is `None`, collect only the LMs of their modules and reward
- [x] An LM shared by the program and the optimizer is collected once
- [x] `OptimizerTotalTokens` bound to the program counts a call recorded on the optimizer's LM in the optimizer phase; `BudgetStopping.spent_cost` includes that call's cost
- [x] `model_holders` is unchanged; the docstrings state that the compiled optimizer's LMs are counted
