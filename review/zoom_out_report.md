# Stage 5 — Initial Zoom Out Review

*   **Target:** `docs/designs/weight_space_programming.md` (full file)
*   **Date:** 2026-12-06
*   **Reviewers:** `egm-zoom-out` (standard: zoom-out-standard), `egm-inventive-catalyst` (Mode: REVIEW)
*   **GoldfishContext:** `.scratch/wsp-hackathon/research/{issue-390,wsp-papers,synalinks-internals,keras-facts}.md`; `synalinks/src/optimizers/optimizer.py`, `synalinks/src/modules/synthesis/python_synthesis.py`, `synalinks/src/modules/agents/rlm_agent.py`, `synalinks/src/programs/program.py`, `synalinks/src/metrics/metrics_utils.py`

## Elephant notes (cross-reviewer)

*   **Conflict on `probe`:** zoom-out (Z1) says drop `probe` and its ablation, because the sandbox can already rebuild the network and run forward passes. Catalyst (C6) says the opposite: make `probe` the only forward-pass engine and stop depending on Keras in the sandbox. Both agree the current design is redundant (two ways to run a forward pass); they disagree on which to keep.
*   **Agreement on the hard dependency and the global environment variable:** Z7/Z14 and C1/C2 both flag that `setdefault("KERAS_BACKEND")` at import overrides a backend chosen in `~/.keras/keras.json`, and that the design treats "settled" decisions inconsistently (overrides some, defers to others).
*   **Highest-impact single finding:** C4 — with the inherited `on_batch_begin` and the experiment's 1 epoch × 5 batches, every proposal starts from the same seed network, so a run is "best of 5 cold starts", not iterative training.
*   **Likely build-breaking bug:** the allowlist check on every `class_name` would reject initializers, `DTypePolicy` and Functional node entries (catalyst, out-of-scope note).

--------------------------------------------------------------------------------

## Reviewer: egm-zoom-out

**Verdict:** revise before implementation. No Blockers, 8 Major, 7 Nits. Context is sufficient and the design addresses the root problem. Host-side budget and no labelled rows in the sandbox are the right structural decisions; most Major findings concern extra pieces or missing interfaces.

### Major

**Z1. `probe` duplicates the sandbox; its ablation measures nothing.**
Scope: G4, G7, Open Questions (probe), host tool `probe`, Sandbox step, plan items 7, 15, 21.
The agent can rebuild the Keras model in every snippet from `inputs`, and the sandbox holds no labels, so a forward pass there gives no score — exactly what `probe` returns. `probe` adds a tool, an adapter function, a config argument, tests and an open question. The "no probe" ablation is confounded because the agent keeps the capability in the sandbox; it spends 3 of 12 LM runs (25% of LM budget). Recommendation: drop `probe` and the ablation; keep `propose`, `evaluate`, `submit`.

**Z2. The optimizer ↔ module interface is undefined.**
Scope: proposal state, agent input, `propose`, `build_network(...)` signature, `_ProposalState` / `AgentInputs`.
`propose` needs `input_size`, `output_size`, `max_params` and the agent needs field names/types; all live on `NeuralNetwork`. The optimizer only receives the `KerasNetwork` variable, and no existing optimizer maps a variable back to its module. Simplest option: the module owns validation and exposes I/O context; the optimizer finds the owning module through `self.program`. Alternative: derive I/O sizes from the validated parent and state where `max_params` comes from.

**Z3. Cost counters have no reporting channel.**
Scope: G5, CUJ 2, cost counters, plan item 15, "overrides only five methods".
`Optimizer` has no metrics; `optimize()` returns only `program.compute_metrics(...)` (`optimizer.py:706-707`), and the trainer logs only that (`trainer.py:1097`). Logging counters would require overriding `optimize` or changing the trainer. Simplest option: store counters in a non-trainable `Variable` on the optimizer, like `_iterations` (`optimizer.py:115-122`, saved by `save_own_variables`); `run_rlm.py` reads them; drop the "training logs" promise.

**Z4. `KerasNetwork.description` re-implements `Variable.description`.**
Scope: description field, `propose` copying it, plan items 8 and 17.
`Module.add_variable` already takes `description=` (`module.py:383-421`) and OMEGA already passes `trainable_variable.description` to the LM (`omega.py:745`, `:809`). Using it makes the text read-only by construction, keeps it out of candidate equality and of every stored candidate, and survives save/load via module config. Also removes a naming clash with `Module.description`.

**Z5. Random-search baseline re-implements `evaluate`.**
Scope: plan item 22 vs `evaluate`.
A second copy of swap-in / `predict_on_batch` / `compute_reward` / restore can drift and confound the main comparison. Factor host-side scoring into one function used by both.

**Z6. Keeping the keras-tuner stub plus detection is a workaround.**
Scope: Non-Goals, stub detection, test-pollution risk, subprocess test.
The stub exists only so keras-tuner imports without a backend (`keras_backend.py:3-9`). With Keras a hard dependency, that reason is gone (issue #390 plan step 3 removes it too). Structural fix: make `disable_keras_backend()` a deprecated no-op once real Keras is importable, after checking keras-tuner imports on the NumPy backend.

**Z7. The layer allowlist silently reverses a settled decision of #390.**
Scope: The Problem, `ALLOWED_LAYERS`, Alternative K vs Alternative C.
#390 settles "No restriction to a known-good layer set". The security case is strong, but the design does not say it overrides a settled decision (it does say so for `KERAS_BACKEND`), and it is inconsistent with Alternative C, which treats settled decisions as binding. Label the reversal and its rationale.

**Z8. The experiment harness does not belong in the framework's `examples/`.**
Scope: PR 4 (items 19-26), Open Questions "Pull request timing".
`examples/` holds flat numbered single-file tutorials; research projects are kept out of the tree (`norecursedirs` lists `synalinks-research`). Settle the open question: upstream gets one flat example for CUJ 1-2; the harness stays in the hackathon repository (removes about 8 files from the upstream plan).

### Nits

**Z9. `propose` patch mode is not needed.** The agent builds records in code, so full lists cost no LM tokens; one contract removes merge logic, a rule and a test.

**Z10. Two-level cache with identity-based weight-change detection is premature.** Rebuilding a sub-300-parameter model costs milliseconds; identity detection relies on a "never mutate in place" rule the module cannot enforce. Start with one cache that rebuilds on any content change.

**Z11. Altitude drops.** Keep security/correctness constraints (`SafeModeScope`, `training=False`, restore in `finally`); move or drop `_keras()` caching, 4-decimal rounding, mutable default `weights: list = []`, `scripted_agent` signature. The `asyncio.Lock` is defensive only: sandbox stubs are synchronous and one agent runs per proposal.

**Z12. PR 1 rationale names something that does not exist when metrics bind.** Operational metrics bind at `compile()` (`lm_metrics.py:137-138`); the RLM agent is created later in `build()`, so walking `optimizer._modules` misses it. One-line alternative: append `program.optimizer` itself as a holder (`_collect_language_models` reads `language_model` / `sub_language_model`), which also fixes `EvolutionaryOptimizer`/OMEGA. Test with an unbuilt optimizer.

**Z13. `sub_language_model` and recursion are not needed.** Nothing uses `llm_query`; with the RLM default `recursive=True`, each proposal may make up to 50 extra sub-LM calls. Build with `recursive=False`, drop `sub_language_model`.

**Z14. Rollout statement is inaccurate.** The environment variable beats `~/.keras/keras.json`, so users choosing a backend there get NumPy after `import synalinks`. Disclose, or set the default lazily inside `keras_adapter`.

**Z15. Output decoder should reuse schema helpers.** Enum fields arrive as `$ref` under `$defs`; four private `_resolve_ref` copies exist (`decision_model.py:260`, `json_data_model.py:471`, `lancedb_adapter.py:148`, `ladybug_adapter.py:231`), and `questions_from_schema` (`decision_model.py:324-422`) already classifies output fields. Reuse or promote one helper. Related: limit `ALLOWED_LAYERS` to what the CUJs and experiment need (InputLayer, Dense, Activation/ReLU/LeakyReLU/Softmax, Dropout, containers); Conv1D/pooling/Reshape only make sense on reshaped flat vectors, and BatchNormalization brings non-trainable weights.

--------------------------------------------------------------------------------

## Reviewer: egm-inventive-catalyst

Seven false compromises found.

**C1 (Major). The hard dependency is justified only by "settled", and both reasons in #390 fail here.**
Scope: NFR install size / Python versions, Alternative C, `pyproject.toml`.
#390's reasons were "without other backends Keras is small" (false: the NumPy backend imports jax and scipy at load, keras-facts §1) and "removes the `disable_keras_backend()` workaround" (a Non-Goal here). The design overrides other settled items when evidence demands, so deferring here is inconsistent; Alternative C admits the change costs only `pyproject.toml` plus one guard.
Resolution: ship `synalinks[neural]` (keras, jax, scipy) as an optional extra now, with `keras_adapter._keras()` raising an ImportError naming the extra; give maintainers the two disproven reasons in the PR 2 description. Liabilities: second install path, CI with and without the extra, runtime discovery of a missing extra, maintainer agreement needed.

**C2 (Major). Process-wide `KERAS_BACKEND` at library import for one feature.**
Scope: `synalinks/src/__init__.py` change, NFR Rollout.
`setdefault` respects only the environment variable; `KERAS_BACKEND` overrides `~/.keras/keras.json`, so users who chose JAX/TF there and import synalinks first silently get NumPy (`fit` raises). It is inherited by child processes. It does not even guarantee the backend if keras was imported first.
Resolution: move backend selection into `keras_adapter._keras()` (set only if `"keras"` not in `sys.modules`, right before the lazy import); if Keras is already loaded with another backend, use it for host inference (configs and records are backend-independent; `convert_to_numpy` normalizes) or raise naming the backend. Sandbox keeps its explicit `envs["KERAS_BACKEND"]="numpy"`. Liabilities: import-order dependence needs a clear error; last-bit float differences across backends, so exact-output tests pin the backend.

**C3 (Major). Validation order does not protect the host.**
Scope: G3, `build_network` check order, `propose`.
Step 3 builds the agent-written architecture before the parameter cap (step 7); building allocates every weight. `propose` is free, unlimited and runs in the host process. A typo (`units: 80000`) can request billions of weights and kill the run; an oversized `weights` payload is JSON-parsed before length checks.
Resolution: compute the parameter count from the config before building (practical because of the allowlist), and cap the `architecture` string length and total `values` before parsing. Alternative: build proposals in a memory-limited subprocess. Liabilities: a per-layer count function kept in step with the allowlist, tested against `count_params()`.

**C4 (Major). No continuity between proposals in practice.**
Scope: "What crosses from one proposal to the next", Non-Goal memory, Alternative J, experiment settings.
The inherited `on_batch_begin` writes a random seed candidate into the variable at every batch of epoch 0 (`optimizer.py:516-524`); `on_train_begin` makes the initial network the only seed (`:382-393`). With 1 epoch × 5 batches, all 5 proposals start from the same initial network with a fresh agent: a run is the best of 5 independent cold starts on 40-row batches, not iterative optimization.
Resolution: (a) override `on_batch_begin` so each proposal starts from the current best candidate (as `EvolutionaryOptimizer` does with `select_candidate`), or state that independent restarts are intended and fix the "What crosses" section; (b) give the agent a host-measured, structured history of attempts (diff summary, parameter count, training reward, validation outcome) — no agent-written text — and run it as the planned ablation. Liabilities: warm starts correlate proposals and can lock in an early lucky result; history grows tokens (cap it); extra ablation costs budget.

**C5 (Nit). Remaining-evaluations countdown rejected for the wrong reason.**
Scope: Alternative J, `evaluate`.
The countdown is host-generated, deterministic and lives within one proposal, so the bias argument does not apply; the agent can count anyway, only less reliably (timeouts, dill drops). The original harness reminded the model of unused passes.
Resolution: return `evaluations_remaining` in every `evaluate` result and in the exhausted error. Liability: behaviour depends on remaining budget; report it.

**C6 (Nit). Keras in the sandbox adds cost without adding capability.**
Scope: Sandbox step, microVM risk, Future Improvements.
Costs: per-platform behaviour (no Keras in the Apple-silicon microVM), Keras + jax + scipy re-imported in every snippet against the 60 s timeout, instructions to rebuild models per snippet. Host `probe` already gives free forward passes with activations on agent-chosen inputs.
Resolution: make the host the only forward-pass engine; write instructions around `probe` plus NumPy for weight arithmetic, identical on every sandbox backend. Keras may stay importable but nothing depends on it. Liabilities: dense probing is chunked by `max_probe_rows` with JSON overhead; probe compute runs in the host; departs from "Keras importable in the sandbox" wording.

**C7 (Nit). Proposal failures are handled passively.**
Scope: CUJ 4, choosing the result, cost counters, `run_rlm.py`, `report.py`, snippet timeout.
An outage or rate-limit burst produces result files indistinguishable from "the agent left the seed alone", which then enter the 3-seed mean. An evaluation is charged before the program runs and can be lost to a snippet timeout that `WeightSpaceProgrammer` does not expose.
Resolution: add a `failed_proposals` counter (agent exceptions, no valid candidate, timeouts) written to every result JSON; `report.py` flags or excludes runs above a failure threshold fixed in advance and reruns them; charge an evaluation only when delivered, or refund on timeout (capped); expose `timeout` on the optimizer and pass it to the RLM. Liabilities: the exclusion rule must be pre-registered; reruns cost budget.

**Out-of-scope bug (likely build-breaking).** Step 2 of `build_network` checks every `class_name` anywhere in the config against `ALLOWED_LAYERS`, which lists only layers and containers. A serialized `Dense` contains `GlorotUniform`, `Zeros` and `DTypePolicy` entries, and Functional configs store node arguments as `__keras_tensor__` (unverified for Keras 3). Every valid network would be rejected. keras-facts §Implications 5 included `DTypePolicy` and initializers. Fix: check only layer entries, or add a separate allowlist for these classes.
