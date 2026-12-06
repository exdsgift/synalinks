# Stage 9 — Implementation Readiness Test

*   **Target:** `docs/designs/weight_space_programming.md`, DetailedRange lines 865-1330 (`## Detailed Implementation Plan` to end)
*   **Date:** 2026-12-06
*   **Round:** 1 (review loop, direct dispatch)
*   **Reviewers (all completed):**
    *   `egm-implementation-readiness` (`agents/implementation_readiness.md`, standard `implementation-readiness-standard`): 2 Blocker, 14 Major, 7 Nit. Verdict: not ready.
    *   `egm-codebase-details` (`agents/codebase_details.md`, standard `implementation-readiness-standard`): 3 Blocker, 13 Major, 9 Nit. Verdict: not ready.
    *   `egm-style` (`agents/style.md`, no standard): 1 Blocker, 13 Major, 26 Nit.
*   **GoldfishContext:** the five `research/*.md` files, `optimizer.py`, `evolutionary_optimizer.py`, `python_synthesis.py`, `rlm_agent.py`, `module.py`, `program.py`, `metrics_utils.py`, `lm_metrics.py`, `budget_stopping.py`, `decision_model.py` (style: `CONTEXT.md` and `hackathon-subject.md` only).
*   **Failed Reviewers:** none.

## Verdict

The plan is not ready to implement. The PR order, the file list and most test cases are concrete. Three instructions are wrong as written:

*   `to_variable` would discard the user's weights.
*   Every new test file would skip silently in CI.
*   `MirageSandbox(envs=...)` raises `TypeError`.

The rest of the gaps cluster in five places: the host-tool contracts, the rules of the config walk, the experiment's fixed parameters, the cost cap and counters, and the test environment. After deduplication: 3 Blocker, 21 Major, 20 Nit.

## Elephant verification

The main code claims were checked against the source:

*   **No `envs` parameter.** `MirageSandbox.__init__` (`mirage_sandbox.py:1101-1112`) has none, so `MirageSandbox(envs=...)` raises `TypeError`.
*   **The Keras stub has no marker.** It sets `__version__ = "3.0.0"` and submodules only (`keras_backend.py:48-50`).
*   **`Tool.call` retries any exception.** It is decorated with `@retry(stop_after_attempt(3), retry_if_exception_type(Exception), wait_exponential(1..10))` (`tool.py:335-340`).
*   **`model_holders` reaches more than the LM metrics.** It also feeds `em_metrics.py:52`, and through `lm_metrics.py:80` it feeds `BudgetStopping`.
*   **`fit()` defaults change what the experiment measures.**
    *   The defaults are `minibatch_size=4` and `validation_split=0.1` (`trainer.py:497-502`).
    *   With `minibatch_size` set, the child is scored on a stratified 4-row slice of the validation set (`trainer.py:761-777`).
    *   Without validation data, `fit()` refuses to optimize (`trainer.py:654-661`).
*   **`optimizers.get("<name>")` returns `cls()`** (`optimizers/__init__.py:97`), so a required `language_model` breaks string lookup.
*   **Custom instructions replace the RLM defaults.** The RLM uses `get_default_instructions()` only when `instructions` is empty (`rlm_agent.py:987-993`).
*   **Keras 3.15.1 is already locked**, through `keras-tuner` (`uv.lock:2432-2433`, `pyproject.toml:178`), and jax is not.
*   **The `to_variable` Blocker** follows from Keras's serialization API: `serialize_keras_object` returns the config, not weight values, so a model rebuilt from it is freshly initialized.

## Overlap with the open Stage 8 findings

Three Stage 9 findings repeat findings that were left open at the Stage 8 gate:

*   **IR-M9 is zoom-8r-M1.** `BudgetStopping` cannot cap a run that has a single batch.
*   **IR-M3 is zoom-8r-N2.** It concerns `submit` and the formatting call.
*   **IR-M19 is zoom-8r-N3.** "Land" is undefined.

Two reviewers reached each of these on their own.

## Consolidated findings

Ids are `IR-<severity><n>`. The source column lists the raw reviewer ids: `ir` = implementation readiness, `cd` = codebase details, `st` = style.

### 🔴 Blocker

| Id | Lines | Finding | Fix | Source |
| :--- | :--- | :--- | :--- | :--- |
| IR-B1 | 952-957 | `to_variable` reads weight values from the model rebuilt from config. That model has fresh initial weights, so the user's trained weights are lost. This breaks CUJ 1, and no listed test catches it. | After deserializing, call `rebuilt.set_weights(model.get_weights())`. Read paths from `rebuilt.weights` and values cast to float32. Add a test that the record values equal the flattened `model.get_weights()`. | ir-B1, st-B1 |
| IR-B2 | 1033, 1058, 1171-1203 | `pytest.importorskip("keras")` runs before `KERAS_BACKEND` is set. Keras then falls back to TensorFlow, the import fails, and the whole file is skipped on every CI job. The installed Keras 3.15.1 has no jax. The failed import also caches the wrong backend. Item 16 needs Keras but has no skip guard, so it fails instead of skipping. | Every Keras-dependent test module (items 9, 10, 16) starts with `os.environ.setdefault("KERAS_BACKEND", "numpy")`, then `importorskip("jax")`, `importorskip("scipy")`, then `keras_adapter._keras()` inside `try/except ImportError: pytest.skip(..., allow_module_level=True)`. | ir-B2, cd-B2 |
| IR-B3 | 1149-1151 | `MirageSandbox(envs=..., timeout=...)` raises `TypeError`. `Sandbox.create(envs=...)` is no substitute, because its `timeout` is the sandbox lifetime. | `sandbox = MirageSandbox(timeout=self.timeout)`, then `sandbox.envs["KERAS_BACKEND"] = "numpy"`. Close it with `await sandbox.aclose()` in `finally` (cd-N2). | cd-B1, ir-M1, st-M2 |

### 🟡 Major

**Host tools and the agent call (item 14)**

| Id | Lines | Finding | Fix | Source |
| :--- | :--- | :--- | :--- | :--- |
| IR-M1 | 1127-1139 | Failure behaviour is undefined, and `Tool.call` retries any exception three times with waits of 1-10 s. An exception escaping `evaluate` can therefore run the program three times and spend three units of budget. The contract leaves these questions open: an unknown id; whether the counter increments before or after running; the return value when `predict_on_batch` raises; whether `"parent"` counts toward the cap of 64; whether a refusal at the cap counts as a rejection; the id format; whether values are normalized to float32 and the architecture string canonicalized; whether malformed records raise `InvalidNetworkError`. `Tool` also needs full docstrings and type hints. | Write the contract. Both tools catch every exception and return `{"error": "<Type>: <msg>"}`, never raising. `evaluate` runs in this order: unknown id → error, no cost; budget spent → error, no cost; increment; run under the lock; on an exception, restore, return an error, and the unit counts. The cap excludes `"parent"`. Ids are `"c1"`…`"c64"`. Records are stored as float32 with a canonical architecture string. `build_network` wraps Keras exceptions from checks 5-8 in `InvalidNetworkError`. Docstrings carry `Args:` and types. | ir-M2, st-N13, st-N14, cd-N1 |
| IR-M2 | 1127-1128, 1190-1192, 1255-1261 | Nothing says how the random-search subclass, the test subclass and the unit tests call `propose` and `evaluate`. Calling the `Tool` returns a `JsonDataModel` and goes through the retry. | Make `propose` and `evaluate` public coroutine methods on `WeightSpaceProgrammer`. `build` wraps them in closures with docstrings for `Tool`. Subclasses and tests call the methods. | ir-M3 |
| IR-M3 | 1148-1154, 1189-1190, 1203 | "Returns the submitted `candidate_id`, or `None`" cannot be implemented. Without `submit`, the RLM's formatting call returns an id that the LM writes, in the same shape. Exceptions from the agent call are not handled. A scripted test with no `submit` exhausts the mock at the formatting call. | Define a rule: either accept a returned id if it is in the store (spec 517-519, the simpler option), or return an id only when the trajectory holds `"submit": "accepted"`. `_search` catches `Exception`, warns, and returns `None`. `scripted_agent(snippets, final_candidate_id=None)` scripts the formatting response. Align CUJ 4. | ir-M4, cd-M1, zoom-8r-N2 |
| IR-M4 | 1094-1101 | `AgentInputs` and `_ProposalState` have no types. The agent is never told which output unit maps to which class, so it cannot write a classifier on purpose. `_ProposalState` lacks the module and the parent reward that `_search` needs. | Write full types. `input_fields: list[{name, type}]` in feature order. `output_fields: list[{name, type, allowed_values}]` in output-index order. `parent_reward: float`, `max_evaluations: int`. Add `module` and `parent_reward` to `_ProposalState`. | ir-M5, st-N10, cd-N7 |
| IR-M5 | 1115-1126 | Passing `instructions=` drops the RLM's REPL protocol text: the `inputs` binding, that bound functions are not native tool calls, and how `submit` works. The instruction text and the tool docstrings are inputs to the experiment, yet the plan gives neither. | `instructions = get_default_instructions() + "\n\n" + WSP_INSTRUCTIONS`. Freeze `WSP_INSTRUCTIONS` and both docstrings in the PR and publish them in the experiment README. Add a line about JSON-only arguments (`.tolist()`). | ir-M7, cd-M11 |
| IR-M6 | 1141-1142 | `select_variable_name_to_update` samples from the whole list and returns a name. The plan does not restrict the selection to `KerasNetwork` variables, although the spec does. | Filter to `KerasNetwork` variables first, await the selection, and map the name back to the variable. | cd-M5 |
| IR-M7 | 1104-1109, 1165-1169 | `language_model` is a required keyword. `optimizers.get("weight_space_programmer")` calls `cls()` and raises. A model-id string is never resolved, so PR 1 does not count it and the agent builds its own instance. | `language_model=None`, resolved with `language_models.get(...)`. Raise `ValueError` if it is still `None`. Pass the resolved instance to the agent. | cd-M3, ir-N3 |
| IR-M8 | 1152-1160, 1098, 1183 | The counter semantics are undefined: how `agent_turns` and `code_executions` are derived, whether the formatting call counts, and when the counters reset. `evaluations_used` names both a per-proposal field and a per-run counter. | `agent_turns` = assistant messages, plus 1 if the formatting call ran. `code_executions` = `run_python_code` calls. All counters are ints, reset in `on_train_begin`, and reported as running totals. Rename the per-proposal field to `evaluation_count`. | ir-M8, cd-M12, st-M7 |

**Cost cap and PR 1**

| Id | Lines | Finding | Fix | Source |
| :--- | :--- | :--- | :--- | :--- |
| IR-M9 | 868-869, 1243-1245, 1319-1326 | `BudgetStopping` checks spend only at the end of a batch or an epoch. A run here is a single batch, so it cannot stop one. The euro-to-dollar share is not computed anywhere. | `run_rlm.py` enforces the cap before each run. It sums `cost` from `results/*.json` and refuses a run whose projected cost, taken from the pilot, does not fit. `BudgetStopping` becomes at most a cross-check. Per-run bound: `max_iterations` + 1 calls. State the conversion rate in the README. | ir-M10, cd-M6, zoom-8r-M1 |
| IR-M10 | 877-896 | `model_holders` also feeds `_collect_embedding_models` and `BudgetStopping`. Adding the optimizer therefore also counts OMEGA's `embedding_model`, and existing OMEGA budgets trip earlier. Holders are also read for `decision_model`. `bind_program` receives plain modules and test fakes. The spec's claim that this is "the one change visible to existing users" (831) is wrong. | Decide whether this is intended. If it is, document it, test the collection of the embedding model and `BudgetStopping.spent_cost`, and correct line 831. If it is not, add the optimizer only in `_collect_language_models`. Use `getattr(program, "optimizer", None)`. Reuse the fakes in `lm_metrics_test.py:106-157`. | ir-M9, cd-M4 |
| IR-M11 | 1175-1177, 1201-1202, 895-896 | Token counts come from `response["usage"]`. The `rlm_agent_test.py` helper has no `usage` block, so the assertion "an `Optimizer*` token metric is above zero" fails. | `scripted_agent` adds `usage` to every response. Name the metric asserted (for example `OptimizerTotalTokens`). | ir-M13, cd-M2 |

**Adapter (item 6)**

| Id | Lines | Finding | Fix | Source |
| :--- | :--- | :--- | :--- | :--- |
| IR-M12 | 930-951 | `_check_config` is a security boundary, but its rules are open:<br>• How position maps to an allowlist, and what happens to `*_regularizer` and `*_constraint`.<br>• `Dense(lora_rank=...)` adds weights that the count misses.<br>• Every dtype policy (`float16`, `mixed_*`) uses the class `DTypePolicy`.<br>• Nested containers.<br>• A missing or second `InputLayer`, `batch_shape`, invalid `units`, unresolved references, several inputs or outputs.<br>• `startswith("keras")` admits `keras_hub`.<br>• `registered_name`.<br>• The initializer and activation lists are not written out. | Positions: top level → container; `config.layers` → layer, with containers refused there; `config.dtype` → policy with `name == "float32"`; keys ending in `_initializer` → initializer; any other `class_name` → refused. Per-layer key allowlists (`lora_rank` and quantization absent or null; regularizers and constraints null). `module == "keras"` or starts with `keras.`; `registered_name` null or equal to `class_name`. Literal lists of initializers and activations. An unresolvable width → error. One test per rule. | ir-M6, st-M4, st-M5, cd-N8 |
| IR-M13 | 940-942 | The stub sets no marker attribute, and `keras_backend.py` is not in the file list. A Keras install without jax or scipy shows a raw `ModuleNotFoundError`. | Detect the stub with `not hasattr(keras, "Model")`. Wrap any `ImportError` from `import keras` into the `synalinks[neural]` message. | cd-B3 (rated Blocker; one-line fix), st-M3, ir-N2, cd-M10 |

**Experiment (items 19-23)**

| Id | Lines | Finding | Fix | Source |
| :--- | :--- | :--- | :--- | :--- |
| IR-M14 | 1229-1238, 1198-1199 | The `fit()` call is not specified. The defaults hold out 10% and score each child on 4 validation rows. | `fit(x_train, y_train, validation_data=(x_val, y_val), batch_size=200, minibatch_size=None, epochs=1)`. The XOR test passes `validation_data`. | cd-M7 |
| IR-M15 | 1226-1273 | These parameters change the results and are left open: ring radii, noise and balance; the data seed; the hidden and output activations; layer names, which set the weight paths; Sequential or Functional; LM temperature; `max_iterations` and `timeout`; the CLI of random search; for backprop, loss, epochs, batch, stopping rule and initialization. | Fix the values in items 19-22 before the runs. For example: radii 1.0/2.0, σ = 0.2, data seed 0; `Sequential([Input((2,)), Dense(8, "relu", name="hidden"), Dense(2, name="output")])`; temperature 0; backprop with cross-entropy from logits, full batch, same initialization. | ir-M11, cd-M13, st-N20, st-N23 |
| IR-M16 | 1235-1237 | "Under 300 parameters": the 2 → 8 → 2 MLP has 42 parameters, and candidates can reach `max_params` = 1,000. Lines 130 and 819-820 use the same claim. | "42 parameters; candidates up to 1,000". Update lines 130 and 820. | st-M11 |
| IR-M17 | 1319-1322 | The pilot's measurements feed the wrong decisions. The wall time of `evaluate` sets `timeout`, not the cost cap. The cheap model does not measure the strong model's cost; that has to be projected from tokens. No output records the per-evaluate time. | Rewrite the pilot bullet. Project tokens at the strong model's rates. Wall time → `timeout`. Record per-evaluate durations in the results JSON. | st-M12, ir-N6 |

**Tests, environment and process**

| Id | Lines | Finding | Fix | Source |
| :--- | :--- | :--- | :--- | :--- |
| IR-M18 | 1030-1068, 1171-1203 | The spec, issue #390 or the hackathon promise these tests, but no file contains them: `SafeModeScope` pinned (with unsafe deserialization enabled); the sandbox cannot read the dataset; a Functional config; `build` with two owners; `to_variable` keeps values; `__init__` validation; `evaluate` on an unknown id; the record-count cap. Item 9 is a single 21-line chain of clauses joined by semicolons. | Add each test to its file. Group item 9 by check, as in st-M8. | ir-M12, st-M8, st-M9 |
| IR-M19 | 867-871 | "Land" is undefined, and "needs" and "depends on" are mixed. Priorities are not applied to the items, and the docs pages sit inside PR 2 and PR 3. | Write "merged into the hackathon branch"; upstream opening never blocks PR 4. Tag items Must/Should/Could. Move items 11, 12 and 17 to a final docs step. | st-M1, zoom-8r-N3 |
| IR-M20 | 1302-1307, 1229-1231 | A stock container lacks `/dev/fuse` and user namespaces, and the confined sandbox fails closed there. A mount under `/usr/src/app` makes the dataset readable from the sandbox. The Python version is not given. | Give the exact `docker run` command (fuse device, capabilities, `apt-get install fuse3`, mount at `/work`, Python version). Otherwise state that sandbox tests are verified only in fork CI. | ir-M14, cd-M9 |
| IR-M21 | 903-909, 1070-1080, 1205-1210 | The jax environment marker is left to the implementer, and CI has no Intel Mac. The docs index pages (`Modules API/index.md`, `Optimizers API/index.md`) are missing, and the existing pages use module paths in `:::`. | Write the exact marker and say where it applies. Add both index files as Modify. Use `::: synalinks.src.modules.neural.neural_network` and `::: synalinks.src.optimizers.weight_space_programmer`. | cd-M10, cd-M8, ir-N4 |

### 🟢 Nit

*   **IR-N1** (st-M6). "Nothing is allocated before check 5" → "no Keras object is created before check 5 (`deserialize_keras_object` is not called)". Same fix at lines 88 and 336.
*   **IR-N2** (st-M10). Replace "pre-registered" with "fixed in this design before the runs", and link the commit. Make "mean over 3 seeds" apply to both clauses.
*   **IR-N3** (st-M13, cd-N4). `filterwarnings` also ignores the categories UserWarning, DeprecationWarning, RuntimeWarning, FutureWarning, PendingDeprecationWarning and ImportWarning. Rewrite the Warnings bullet to say so.
*   **IR-N4** (cd-N5). `doc.sh` regenerates the notebooks and blocks on a server, and `format.sh` reformats the whole repository. Use `uv run zensical build --clean` and format only the files you touched.
*   **IR-N5** (cd-N3). Optimizer attributes are tracked automatically. Store the variable-to-module map keyed by name, under `no_automatic_dependency_tracking`.
*   **IR-N6** (cd-N6). Reuse existing code: `_target_key` for `reward_by_class`, the `contains_schema` pattern to detect `KerasNetwork` variables, and OMEGA's pattern of building the agent once. Call the agent with `training=False`.
*   **IR-N7** (cd-N8). `to_variable` drops `compile_config`. `predict` calls `model(features, training=False)` rather than `model.predict`.
*   **IR-N8** (ir-N5). Check the 64 KB limit in UTF-8 bytes, before `json.loads`. Compare paths against `model.weights`. Give the import path of `SafeModeScope`.
*   **IR-N9** (ir-N1, cd-N7, st-N19).
    *   **`NeuralNetwork`:**
        *   Does `get_config` store the construction-time network or the current one?
        *   With `description=""`, the description falls back to the `KerasNetwork` docstring.
        *   `output_size` needs a definition.
        *   Say how `int` regression outputs are rounded.
        *   `build` sets `built`.
    *   **The microVM note:** put it in one place.
*   **IR-N10** (cd-N9). Fork CI runs only for `main` and is off by default: enable Actions and target the fork's `main`.
*   **IR-N11** (ir-N7). `report.py`:
    *   compute the verdict ("beats" means a higher mean);
    *   state the ddof;
    *   list the plots;
    *   define the trajectory JSON format.
*   **IR-N12** (st-N1, N2). PR 1 wording: say "without duplicates", and that `sub_language_model` is counted too. A test cannot compare against "as before".
*   **IR-N13** (st-N3). The lock file pins one version, not "3.16.x or later".
*   **IR-N14** (st-N4). An environment problem should raise `RuntimeError`, not `InvalidNetworkError`.
*   **IR-N15** (st-N5, N6, N7). Write "65,536 bytes". Use the indicative mood consistently. Write dict literals, not set literals, and `tuple[str, float] | None`.
*   **IR-N16** (st-N8, N12). Split `build(inputs)` and the agent instructions into sub-bullets.
*   **IR-N17** (st-N9, N11). Remove "costs little" (unmeasured). State that `__init__` raises `ValueError` on invalid arguments.
*   **IR-N18** (st-N15, N16, N17, N18).
    *   Remove "they also pass on the microVM" (unverified).
    *   Rename "evaluation number `max_evaluations + 1`".
    *   Expand "counters;" into the expected values.
    *   Say which CUJ 4 branch the second run checks.
    *   Rename "functional program" to "functional-API program".
*   **IR-N19** (st-N21, N22). Say which data goes to which file. Write "cost in US dollars". Use "host tools", not "host functions".
*   **IR-N20** (st-N24, N25, N26).
    *   Remove "the page the jury opens first".
    *   Give the image tag.
    *   Say whether the pilot's spend counts toward the cap.
    *   Spell out EGM or drop the footer.

## Elephant notes

*   **Which fixes only the author can decide:**
    *   **IR-M10 (PR 1 scope).** Should PR 1 also count embedding models? If the optimizer is added only in `_collect_language_models`, existing OMEGA users see no change.
    *   **IR-M3 (end without submit).** Should a known id from the formatting call be accepted, or only an explicit `submit`?
    *   **IR-M15 (experiment parameters).** The values are part of the protocol fixed before the runs.
    *   **zoom-8r-M2 (Stage 8, still open).** Random search: Must, or a split criterion?
*   **Mechanical fixes:** everything else has one defensible fix and can be applied directly.
*   **Effect on the effort estimate:** none of these findings adds a component. They fix contracts that the implementation would otherwise have to decide during TDD. IR-B1, IR-B2, IR-B3 and IR-M14 would have produced silent failures: lost weights, tests skipped in CI, a crash at the first proposal, and children scored on 4 rows.

## Resolution (2026-12-06)

The author chose "Resolve findings with agent", then "Applica le consigliate" (D1 a, D2 a, D3 as proposed, D4 a). The classification and the edits are in `goldfish_review_report.md`, which has status resolved. The re-audit was not run: the author did not ask for another round.
