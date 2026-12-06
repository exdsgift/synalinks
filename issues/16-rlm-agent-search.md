# 16: RLM agent search

**What to build:** `WeightSpaceProgrammer` trains with a real `RecursiveLanguageModelAgent`. The agent sees the network, the field specs, the parent reward and the budget, never data rows or labels; it calls `propose`, `evaluate` and `submit` from a fresh sandbox per proposal; the optimizer records the trajectory and the agent's cost. CUJ 2 and CUJ 4 pass with a scripted LM.

**Lands in:** PR 3 · Must · spec item 14 (agent data models, `WSP_INSTRUCTIONS`, tool closures, `_search`), item 16 (helper, agent inputs, sandbox and functional tests, the two remaining counters)

**Blocked by:** 10 (Count the optimizer's LMs in operational metrics), 15 (WeightSpaceProgrammer core behind the `_search` seam)

**Status:** done (branch `claude/t16-rlm-agent-218a4c`, merge of `main` `293621e6`, commits `d8acb16b` and `d2e184d1`; reviewed by the master on 2026-12-07; merged into `feat/neural-network` at `a9be5528`)

- [x] `scripted_agent` helper as in item 16, with `usage` on every response
- [x] Agent inputs hold no data rows and no labels, and list the output fields with their allowed values in output-index order
- [x] `WSP_INSTRUCTIONS` is appended to the RLM's default instructions and covers every point of item 14
- [x] The agent is built on the first `_search`; each proposal gets a new sandbox with the NumPy backend set, closed in `finally`
- [x] `agent_turns` (closing call included) and `code_executions` match the script; `last_trajectory` holds the messages; an agent call that raises logs a warning, clears the trajectory and falls back
- [x] A stored id written by the closing call is assigned; an unknown one falls back
- [x] Sandbox: a REPL variable and a file from proposal 1 are invisible in proposal 2; a file in the test's `tmp_path` cannot be read
- [x] CUJ 2 on XOR: the variable changed, the candidate population grew, the logs hold the reward and the five counters, `OptimizerTotalTokens` is above zero. CUJ 4: no `submit` and an unknown closing id assign the best evaluated candidate

## Notes from ticket 11 (2026-12-06)

- Use the skip guard as ticket 11 wrote it, inside `mock.patch.dict(os.environ)` (spec item 9, amended), and name every layer and `Input` in tests: Keras numbers auto-generated names across models, so unnamed identical networks differ.

## Notes from ticket 15 (2026-12-06)

- Start from the ticket 15 branch: `_ProposalState`, `_propose`, `_evaluate`, the fallback chain, the counters and `get_config` are there. Ticket 16 adds the data models, `WSP_INSTRUCTIONS`, the `propose`/`evaluate` closures and the body of `_search`; the tests of ticket 15 drive `_search` through a `Scripted` subclass in `weight_space_programmer_test.py`.
- The agent is built on the first `_search`, not in `build` (spec item 14; the architecture's Host tools paragraph is now amended to match).
- `propose_new_candidates` does not catch exceptions: `_search` itself catches an agent failure, logs a warning, sets `last_trajectory` to `None` and returns `None`.
- `reward_by_class` is keyed by `_target_key`, the whole target as JSON (`'{"label": "low"}'`), not the bare enum value, and is omitted unless the output has one enum field. `WSP_INSTRUCTIONS` must say so.
- `reward` is the plain mean of `compute_reward`, not the compile reward's `reduction`; `evaluate_seconds` also records a run in which the program raised.
- `_target_key` is imported inside `_evaluate`: a module-level import is circular (the trainer imports the optimizers).
- Do not wait on a background pytest with `pgrep -f "bin/pytest"`: the waiting `bash -c` matches its own command line and never exits. Run pytest in the foreground, or wait on its PID.
