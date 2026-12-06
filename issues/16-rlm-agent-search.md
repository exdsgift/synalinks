# 16: RLM agent search

**What to build:** `WeightSpaceProgrammer` trains with a real `RecursiveLanguageModelAgent`. The agent sees the network, the field specs, the parent reward and the budget, never data rows or labels; it calls `propose`, `evaluate` and `submit` from a fresh sandbox per proposal; the optimizer records the trajectory and the agent's cost. CUJ 2 and CUJ 4 pass with a scripted LM.

**Lands in:** PR 3 · Must · spec item 14 (agent data models, `WSP_INSTRUCTIONS`, tool closures, `_search`), item 16 (helper, agent inputs, sandbox and functional tests, the two remaining counters)

**Blocked by:** 10 (Count the optimizer's LMs in operational metrics), 15 (WeightSpaceProgrammer core behind the `_search` seam)

**Status:** ready-for-agent

- [ ] `scripted_agent` helper as in item 16, with `usage` on every response
- [ ] Agent inputs hold no data rows and no labels, and list the output fields with their allowed values in output-index order
- [ ] `WSP_INSTRUCTIONS` is appended to the RLM's default instructions and covers every point of item 14
- [ ] The agent is built on the first `_search`; each proposal gets a new sandbox with the NumPy backend set, closed in `finally`
- [ ] `agent_turns` (closing call included) and `code_executions` match the script; `last_trajectory` holds the messages; an agent call that raises logs a warning, clears the trajectory and falls back
- [ ] A stored id written by the closing call is assigned; an unknown one falls back
- [ ] Sandbox: a REPL variable and a file from proposal 1 are invisible in proposal 2; a file in the test's `tmp_path` cannot be read
- [ ] CUJ 2 on XOR: the variable changed, the candidate population grew, the logs hold the reward and the five counters, `OptimizerTotalTokens` is above zero. CUJ 4: no `submit` and an unknown closing id assign the best evaluated candidate

## Notes from ticket 11 (2026-12-06)

- Use the skip guard as ticket 11 wrote it, inside `mock.patch.dict(os.environ)` (spec item 9, amended), and name every layer and `Input` in tests: Keras numbers auto-generated names across models, so unnamed identical networks differ.
