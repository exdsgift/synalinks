# Synalinks internals the three pieces must plug into

Type: research
Status: resolved
Blocked by:

## Question

How do the existing pieces work that the new module, variable and optimizer must plug into? Specifically: the Optimizer lifecycle and candidate population (`optimize`, `propose_new_candidates`, `find_candidate`, `maybe_add_candidate`, `assign_candidate`, on_batch_begin/end) and how OMEGA/evolutionary optimizers implement `propose_new_candidates`; how a trainable variable's JSON schema is defined (`Trainable`, `Variable`, existing variable types like Instructions/PythonScript) and serialized; the `RecursiveLanguageModelAgent` API (tools, `submit`, host-side tools vs sandbox functions, iterations, sub-LM); the sandbox (`MirageSandbox`): what packages it can import, and whether Keras would be importable; how operational/cost metrics are reported today; how a module with a trainable variable is written and tested (closest existing example).

## Context pointer
Findings: branch `research/synalinks-internals`, file `research/synalinks-internals.md`. Gist:
- RLMOptimizer only needs to override `build` + `propose_new_candidates`. The base `optimize` already scores parent and child on the validation batch and never passes `val_x` to the proposal, so `evaluate` cannot see validation data by construction.
- RLM sandbox tools are fixed at construction and the RPC is JSON-only (no numpy args). Recommended: one stable `evaluate` Tool delegating to per-proposal state (budget, lock, best-so-far). The agent output schema must be small, not the KerasNetwork: on `max_iterations` the final generator would otherwise have to type the whole network.
- Keras is importable in MirageSandbox on Linux and Seatbelt if it is installed on the host. It is NOT importable in the Apple-silicon microVM until it is added to `GUEST_WHEELS`. Set `sandbox.envs["KERAS_BACKEND"]`. Each snippet is a fresh process, and the dill state may silently drop Keras models.
- Blocker found (verified): `Program.load`/`load_variables`/checkpoint restore fail with a KeyError for any variable with dict-valued fields, because `_flatten_nested_dict` recurses into them. KerasNetwork's `architecture`/`weights` need a store format or a loader fix (ticket 05).
- Optimizer-phase LM metrics only bind LMs reachable from the program or reward, so the optimizer's own LM is uncounted unless shared. Never mutate variable weights in place: candidates share references.

## Answer

Extension points are small: the optimizer overrides `build`, `propose_new_candidates`, `get_config`/`from_config`; base `optimize` already keeps validation data away from proposals. Constraints: (1) program load breaks for dict-valued variable fields (`_flatten_nested_dict`), so KerasNetwork must store architecture/weights as JSON strings or flat records, or the loader gets fixed; (2) `evaluate` must not mutate weights in place, restore in `finally`; (3) RLM sandbox tools are fixed at construction and host calls are JSON-only: one `evaluate` tool reading per-proposal optimizer state, small agent output schema, best valid candidate kept host-side as fallback; (4) Keras importable in MirageSandbox on Linux/macOS Seatbelt, not on the Apple-silicon microVM without adding wheels; fresh process per snippet; host-tool time counts against the 60 s timeout; (5) optimizer's own LM is not counted by current metrics. Closest module to copy: `PythonSynthesis`. Full detail on branch `research/synalinks-internals`.
