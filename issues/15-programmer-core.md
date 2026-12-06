# 15: WeightSpaceProgrammer core behind the `_search` seam

**What to build:** a program with a `NeuralNetwork` compiles with `WeightSpaceProgrammer` and trains. At each proposal the optimizer validates and stores candidates, spends the per-proposal evaluation budget on training data only, restores the variable after every evaluation, and assigns the chosen candidate through the fallback chain. The search is the `_search` seam; here a test subclass drives it, with no LM.

**Lands in:** PR 3 · Must · spec item 14 (everything except the agent's data models, `WSP_INSTRUCTIONS`, the tool closures and the body of `_search`), items 13 and 15, item 16 (the unit tests listed below)

**Blocked by:** 13 (NeuralNetwork module with KerasNetwork state)

**Status:** done (branch `claude/t15-programmer-core-05f880`, commit `6f29da80`; reviewed by the master on 2026-12-06; merged into `feat/neural-network` at `6f7ed1f5`)

- [x] Construction: `ValueError` for a negative budget, a non-int `max_iterations` and a non-positive `timeout`; `optimizers.get("weight_space_programmer")` returns an instance; a model-id string is resolved and kept on `self.language_model`; `get_config`/`from_config` round trip
- [x] `build` raises without a `KerasNetwork` variable and when one has no owning module; it tracks no program object and builds no agent
- [x] The `evaluate` and `propose` unit tests of item 16 pass through `_evaluate` and `_propose`
- [x] Choosing the result: a stored id is assigned; an unknown one falls back to the best evaluated, then to the last valid candidate; with nothing valid the variable is unchanged and `failed_proposals` is 1; `"parent"` leaves it unchanged with `failed_proposals` at 0
- [x] A subclass whose `_search` returns a fixed id gets that candidate assigned under the lock, with no LM call
- [x] `evaluations_used`, `rejected_candidates` and `failed_proposals` appear in the metrics `optimize` returns and are reset by `on_train_begin`; `evaluate_seconds` records each program run
- [x] Exported and registered in `ALL_OBJECTS`; `./shell/api_gen.sh` leaves no diff

## Notes from ticket 11 (2026-12-06)

- Use the skip guard as ticket 11 wrote it, inside `mock.patch.dict(os.environ)` (spec item 9, amended), and name every layer and `Input` in tests: Keras numbers auto-generated names across models, so unnamed identical networks differ.
