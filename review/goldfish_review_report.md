# Goldfish Annotated Review Report — Stage 9

Status: resolved (2026-12-06). The author replied "Applica le consigliate" and chose D1 a, D2 a, D3 as proposed and D4 a. All PROPOSE FIX items were applied to the target, with one exception: the contest in IR-M18 was applied as proposed, so the two-owner check was removed instead of being tested. IR-N6 (OMEGA pattern) and IR-N16 were declined. The Stage 8 residuals zoom-8r-M1, M2, N1, N2, N3, N5, N6, N7, N8 and N9 (blank line) were resolved together, because they state the same facts. Still open from Stage 8: zoom-8r-N9 (no default if the maintainers do not answer), N10 (loader fix wording) and N11 (walking skeleton, a sequencing choice for /to-tickets).

**Target:** `docs/designs/weight_space_programming.md` (DetailedRange, lines 865-1330; a few fixes also touch FeatureRange lines that state the same fact, and are listed as such)

**Source:** `implementation_readiness_report.md`. The ids are the consolidated ones (IR-…). The earlier Stage 7 resolution is in `goldfish_review_report_stage7.md`.

**Summary:**

*   **PROPOSE FIX:** 41.
*   **Author decision needed:** 4 (D1-D4). These are fixes with more than one defensible answer.
*   **CONTEST:** 1 partial: the two-owner check in IR-M18.
*   **DECLINE:** 2 (IR-N6 in part, IR-N16).

## Author decisions (needed before the related fixes are applied)

### D1 — How a proposal ends without `submit` (IR-M3, also zoom-8r-N2)

When `max_iterations` runs out, the RLM makes one more LM call. That call writes a `candidate_id` in the same output shape that `submit` produces. Two options:

*   **(a) Accept any returned id that is in the candidate store.** The spec already says "none or unknown" (lines 517-519). If the id is unknown, use the fallback chain. CUJ 4 is reworded: "a known id from the closing call is used; otherwise the best evaluated candidate, then the last valid one".
    *   **Pros:** no parsing of the trajectory, and the shortest code.
    *   **Cons:** an id the LM picks without having evaluated it can beat the best evaluated candidate.
*   **(b) Accept only an explicit `submit`.** `_search` returns an id only when the trajectory holds the RLM's `"submit": "accepted"` tool message (`rlm_agent.py:1569-1570`). Otherwise the fallback chain applies, as CUJ 4 now says.
    *   **Pros:** CUJ 4 stays as written, and the fallback is deterministic.
    *   **Cons:** the code depends on the text of an RLM message, which is internal.

### D2 — Scope of the PR 1 change (IR-M10)

`model_holders` also feeds the embedding-model metrics, and `BudgetStopping` reads both.

*   **(a) Add the optimizer only in `_collect_language_models`.** Optimizer LMs are counted; embedding accounting does not change. The cost is one line in `lm_metrics.py` instead of `metrics_utils.py`.
*   **(b) Add it in `model_holders`.** The optimizer's LM and its embedding model are both counted, for example OMEGA's `embedding_model`. Existing OMEGA users then see higher EM metrics, and their `BudgetStopping` trips earlier.

Either way, existing optimizers' LMs start being counted. Line 831 must say so.

### D3 — Fixed experiment parameters (IR-M15)

Proposed values, which become part of the protocol fixed before the runs:

*   **Data:**
    *   Two rings of radius 1.0 (label `"a"`) and 2.0 (label `"b"`), with Gaussian radial noise σ = 0.25 and uniform angles.
    *   Classes are balanced.
    *   One data seed (0) is shared by every run; the run seed sets only the network's initialization and the random search.
*   **Starting network:**
    *   `Sequential([Input((2,)), Dense(8, activation="relu", name="hidden"), Dense(2, name="output")])`.
    *   The output is logits, decoded by argmax.
*   **LM runs:** temperature 0, `max_iterations=30`, `timeout=60`.
*   **Backprop:**
    *   Adam with sparse categorical cross-entropy from logits.
    *   Full batch (200 rows), 500 epochs, no early stopping.
    *   It starts from the same seeded initialization.
    *   Learning rates 1e-3, 3e-3 and 1e-2; the one with the best validation accuracy is kept.
*   **Random search:**
    *   CLI arguments `--budget {10,25}` and `--seed`.
    *   The parent is not evaluated.

Accept these values or replace any of them.

### D4 — Random search: Must, or a split criterion (zoom-8r-M2, open since Stage 8)

*   **(a) Move random search at 25 × 3 seeds to Must.**
    *   **Pros:** G7 stays a single criterion.
    *   **Cons:** about 2-3 h more in Must. It uses no LM spend.
*   **(b) Split G7.** Budget 25 against budget 0 becomes the primary criterion and decides the verdict (Must). Budget 25 against random search becomes secondary (Should).
    *   **Cons:** the primary criterion alone does not answer the critique that gains come from search.

## Prioritized Findings & AI Suggestions

### [IR-B1] [`implementation-readiness`, `style`] - Severity: Blocker
*   **Affected Scope:** item 6, lines 952-957 (`to_variable`)
*   **Discrepancy:** values are read from a model rebuilt from config, which has fresh initial weights.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `serialize_keras_object` returns the config, not weight values. CUJ 1 requires the user's weights bit for bit.
*   ***Proposed Edit:*** "serializes the model with `serialize_keras_object`, drops `compile_config`, deserializes it once under `SafeModeScope(True)`, copies the weights with `rebuilt.set_weights(model.get_weights())` (same config, same order), and reads `variable.path`, shape and float32 values from `rebuilt.weights`." In item 9, add the test: the record values equal the flattened `model.get_weights()` of a model with non-default weights.

### [IR-B2] [`implementation-readiness`, `codebase-details`] - Severity: Blocker
*   **Affected Scope:** items 9, 10 and 16 (lines 1033, 1058, 1171-1203)
*   **Discrepancy:** `importorskip("keras")` runs before the backend is set, so the files skip in CI. Item 16 has no guard.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** Keras 3.15.1 is already in `uv.lock` without jax. With no `KERAS_BACKEND`, Keras defaults to TensorFlow.
*   ***Proposed Edit:*** One guard, written once in item 9 and referenced from items 10 and 16. Each Keras-dependent test module starts with `os.environ.setdefault("KERAS_BACKEND", "numpy")`, then `pytest.importorskip("jax")`, `pytest.importorskip("scipy")`, then calls `keras_adapter._keras()` inside `try/except ImportError: pytest.skip(..., allow_module_level=True)`.

### [IR-B3] [`codebase-details`, `implementation-readiness`, `style`] - Severity: Blocker
*   **Affected Scope:** item 14 `_search`, lines 1149-1151
*   **Discrepancy:** `MirageSandbox(envs=...)` raises `TypeError`.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `mirage_sandbox.py:1101-1112` has no `envs` parameter; `envs` is an attribute set by `Sandbox.__init__`.
*   ***Proposed Edit:*** "creates `MirageSandbox(timeout=self.timeout)`, sets `sandbox.envs["KERAS_BACKEND"] = "numpy"`, runs the agent with it as the call's `sandbox`, and closes it with `await sandbox.aclose()` in `finally`".

### [IR-M13] [`codebase-details` (Blocker), `style`, `implementation-readiness`] - Severity: Blocker (highest raw severity)
*   **Affected Scope:** item 6, lines 940-942
*   **Discrepancy:** the stub sets no marker attribute. A Keras install without jax shows a raw error.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `keras_backend.py:48-50` sets only `__version__` and submodules.
*   ***Proposed Edit:*** "raises `RuntimeError` naming `disable_keras_backend()` when `keras` has no `Model` attribute (the stub defines none); any other `ImportError` from `import keras`, including a missing jax or scipy, is re-raised as an `ImportError` naming `synalinks[neural]`." This also covers IR-N14 (`RuntimeError` instead of `InvalidNetworkError`).

### [IR-M1] [`implementation-readiness`, `style`, `codebase-details`] - Severity: Major
*   **Affected Scope:** item 14 host tools, lines 1127-1139
*   **Discrepancy:** failure behaviour, counting rules and ids are undefined. `Tool.call` retries any exception three times.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `tool.py:335-340` retries on every `Exception`. Without the rules below, the budget and counters depend on which choices the implementer makes.
*   ***Proposed Edit:*** Add a contract paragraph:
    *   Both tools catch every exception and return `{"error": "<Type>: <message>"}`; they never raise.
    *   `propose` validates the records' types (an `InvalidNetworkError` for non-numeric values or bad shapes). It stores the values as float32-rounded lists and the architecture as `json.dumps(json.loads(a), sort_keys=True)`. It gives ids `"c1"`…`"c64"`, and a duplicate gets a new id. Once 64 candidates are stored it refuses (`"parent"` does not count). Each failed validation and each refusal increments `rejected_candidates`.
    *   `evaluate` runs in this order:
        *   an unknown id returns an error and costs nothing;
        *   a spent budget returns `"evaluation budget exhausted"` and costs nothing;
        *   otherwise it increments the count, then runs under the lock;
        *   if the program raises, it restores the variable and returns an error, and the unit counts.
    *   `build_network` wraps every exception raised by Keras in checks 5-8 in `InvalidNetworkError`.
    *   Both tools have docstrings with `Args:` and type hints, as `Tool` requires.

### [IR-M2] [`implementation-readiness`] - Severity: Major
*   **Affected Scope:** lines 1127-1128, 1190-1192, 1255-1261
*   **Discrepancy:** nothing says how subclasses and tests call `propose` and `evaluate`.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** calling through the `Tool` returns a `JsonDataModel` and adds retries.
*   ***Proposed Edit:*** "The tools are two methods, `async def _propose(self, architecture: str, weights: list[dict]) -> dict` and `async def _evaluate(self, candidate_id: str) -> dict`, which read `self._proposal`. `build` wraps them in closures named `propose` and `evaluate` for `Tool`. Subclasses and tests call the methods." Items 16 and 21 then refer to `_propose` and `_evaluate`.

### [IR-M3] [`implementation-readiness`, `codebase-details`] - Severity: Major
*   **Affected Scope:** lines 1148-1154, 1189-1190, 1203; CUJ 4 (lines 249-255) and step 4 (517-524)
*   **Discrepancy:** "returns the submitted id, or `None`" cannot be implemented, and exceptions raised by the agent are not handled.
*   ***AI Suggestion:*** PROPOSE FIX, depending on **D1**
*   ***Proposed Edit:***
    *   Apply the D1 rule.
    *   `_search` catches `Exception` from the agent call, warns, keeps whatever trajectory exists, and returns `None`.
    *   `scripted_agent(snippets, final_candidate_id=None)` appends a structured response for the closing call when a script has no `submit`.
    *   `failed_proposals` counts only steps where no valid candidate exists or the agent raised. Keeping the parent after evaluating it is a choice, not a failure.
    *   CUJ 4 and step 4 are aligned with D1.

### [IR-M4] [`implementation-readiness`, `style`, `codebase-details`] - Severity: Major
*   **Affected Scope:** lines 1094-1101
*   **Discrepancy:** no types are given, and nothing maps output units to classes.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   **`AgentInputs`:**
        *   `description: str`, `architecture: str`, `weights: list[WeightRecord]`.
        *   `input_fields: list[FieldSpec]`, where `FieldSpec` is `name: str` and `type: Literal["int", "float", "bool"]`, in feature order.
        *   `output_fields: list[OutputSpec]`, where `OutputSpec` is `name: str`, `type: str` and `allowed_values: list | None`. The list is in output-index order: for classification, output unit i is `allowed_values[i]`.
        *   `parent_reward: float`, `max_evaluations: int`.
    *   **`_ProposalState`:** add `module` and `parent_reward`. Rename the per-proposal counter to `evaluation_count` (also IR-M8).
    *   **`best_evaluated`:** typed `tuple[str, float] | None`.

### [IR-M5] [`implementation-readiness`, `codebase-details`] - Severity: Major
*   **Affected Scope:** lines 1115-1126
*   **Discrepancy:** passing custom `instructions` drops the RLM protocol text.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `rlm_agent.py:987-993` uses the default text only when `instructions` is empty.
*   ***Proposed Edit:*** `instructions = get_default_instructions() + "\n\n" + WSP_INSTRUCTIONS`, where `WSP_INSTRUCTIONS` is a module constant. List what it states, as sub-bullets: task; tool contracts; per-proposal budget and its error; persistence of the REPL namespace within one proposal; JSON-only arguments (`.tolist()`); fitting ban; Net2Net hint; `submit`. Freeze the text in PR 3 and quote it in the experiment README.

### [IR-M6] [`codebase-details`] - Severity: Major
*   **Affected Scope:** lines 1141-1142
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** "filters `trainable_variables` to the `KerasNetwork` ones (`contains_schema` with the `KerasNetwork` schema), awaits `select_variable_name_to_update` on that list, and maps the returned name back to its variable."

### [IR-M7] [`codebase-details`, `implementation-readiness`; also zoom-8r-N4] - Severity: Major
*   **Affected Scope:** lines 1104-1109, 1165-1169, 1258-1263
*   **Discrepancy:**
    *   A required `language_model` breaks `optimizers.get("weight_space_programmer")`.
    *   A model-id string is never resolved.
    *   The random-search baseline needs an LM it never calls.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   `language_model=None`. `__init__` resolves a given value with `language_models.get(...)`.
    *   The agent is built the first time `_search` runs, with `language_models.get(self.language_model)`. That call falls back to the configured default and raises `ValueError` if there is none.
    *   Random search passes no LM.
    *   An LM passed explicitly is counted from `compile()` onwards.

### [IR-M8] [`implementation-readiness`, `codebase-details`, `style`] - Severity: Major
*   **Affected Scope:** lines 1152-1160, 1098, 1183
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   `agent_turns` = assistant messages in the trajectory, plus 1 when the closing call ran.
    *   `code_executions` = `run_python_code` tool calls.
    *   `evaluations_used` = total `evaluate` calls that ran the program.
    *   `rejected_candidates` and `failed_proposals` as defined in IR-M1 and IR-M3.
    *   All counters are ints, reset in an overridden `on_train_begin` (which calls `super()`), and reported as running totals.

### [IR-M9] [`implementation-readiness`, `codebase-details`; also zoom-8r-M1] - Severity: Major
*   **Affected Scope:** lines 868-869, 1243-1245, 1319-1326. The same fact appears in FeatureRange lines 186-187, 263-264, 432-435 and 821-827.
*   **Discrepancy:** `BudgetStopping` cannot stop a run that has a single batch.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   Remove `--max-cost` and `BudgetStopping` from `run_rlm.py`.
    *   Before each run, `run_rlm.py` sums the `cost` fields of the existing `results/*.json`. It refuses to start if that sum plus the run's projected cost, taken from the pilot, exceeds the cap. The cap is converted to US dollars at a rate stated in the README.
    *   One run is bounded by `max_iterations` + 1 LM calls.
    *   PR 1 stays first, for G5 cost reporting and PR 3's metric test, not for the cap.
    *   CUJ 5, the NFR Cost bullet, the PR 1 paragraph and Scope are reworded to match.

### [IR-M10] [`implementation-readiness`, `codebase-details`] - Severity: Major
*   **Affected Scope:** items 1-2, lines 877-896; FeatureRange line 831
*   ***AI Suggestion:*** PROPOSE FIX, depending on **D2**
*   ***Proposed Edit:***
    *   Apply D2.
    *   Use `getattr(program, "optimizer", None)`.
    *   Reword line 831: existing optimizers' LMs (and, with D2 b, their embedding models) start being counted.
    *   Tests reuse the fakes in `lm_metrics_test.py:106-157` and add a `BudgetStopping.spent_cost` case.

### [IR-M11] [`implementation-readiness`, `codebase-details`] - Severity: Major
*   **Affected Scope:** lines 1175-1177, 1201-1202, 895-896
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** "`scripted_agent` adds `"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}` to every response". The tests assert on the `Optimizer*` total-token metric by its exact class name, taken from `lm_metrics.py`.

### [IR-M12] [`implementation-readiness`, `style`, `codebase-details`] - Severity: Major
*   **Affected Scope:** item 6, lines 930-951
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** Rewrite the allowlists and `_check_config` as explicit rules:
    *   **Positions:**
        *   the top-level object is a container;
        *   entries of `config.layers` are layers, and a container there is refused;
        *   `config.dtype` of any object is a `DTypePolicy` with `name == "float32"`;
        *   values of keys ending in `_initializer` are initializers;
        *   any other object with a `class_name` is refused.
    *   **Per-layer keys:** every config key must be one that the pinned Keras emits for that class. `*_regularizer` and `*_constraint` keys must be null. `lora_rank` and any quantization key must be absent or null.
    *   **Module and registered name:** `module == "keras"` or starts with `"keras."`; `registered_name` is null or equal to `class_name`.
    *   **Literal lists, written in the file:** the initializer class names and the activation names.
    *   **Graph shape:** exactly one `InputLayer`, with `batch_shape == [null, n]`, and exactly one output. `units` must be a positive int, not a bool. An unresolved connection or a width that cannot be determined raises an error.
    *   **Tests:** one per rule (IR-M18).

### [IR-M14] [`codebase-details`] - Severity: Major
*   **Affected Scope:** item 19, lines 1237-1238; XOR test, lines 1198-1199
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `trainer.py:497-502` sets the defaults `minibatch_size=4` and `validation_split=0.1`. Lines 761-777 then score each child on 4 validation rows.
*   ***Proposed Edit:*** `fit(x_train, y_train, validation_data=(x_val, y_val), batch_size=200, minibatch_size=None, epochs=1)`; the XOR test passes `validation_data` explicitly.

### [IR-M15] [`implementation-readiness`, `codebase-details`, `style`] - Severity: Major
*   **Affected Scope:** items 19-22, lines 1226-1273
*   ***AI Suggestion:*** PROPOSE FIX, depending on **D3**
*   ***Proposed Edit:*** write the D3 values into items 19-22, with one sub-bullet per item of `task.py`.

### [IR-M16] [`style`] - Severity: Major
*   **Affected Scope:** line 1236; FeatureRange lines 130 and 819-820
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** "42 parameters; `max_params` = 1,000, so candidates can grow to 1,000 parameters". Lines 130 and 820 are aligned.

### [IR-M17] [`style`, `implementation-readiness`] - Severity: Major
*   **Affected Scope:** lines 1319-1322; FeatureRange line 603-604 ("or reduce the batch size", zoom-8r-N1)
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   The pilot projects the full set's cost from its token counts, priced at the strong model's rates. If the projection exceeds the cap, the full set runs on the cheap model.
    *   The wall time of `evaluate` and of the imports sets `timeout`.
    *   `run_rlm.py` records the duration of each `evaluate` in the results JSON. To make that possible, the optimizer keeps `evaluate_seconds: list[float]` as run state.
    *   In Risks, remove "or reduce the batch size".

### [IR-M18] [`implementation-readiness`, `style`] - Severity: Major
*   **Affected Scope:** items 9, 10 and 16
*   ***AI Suggestion:*** PROPOSE FIX, with one part CONTESTED
*   ***Justification for the contest:*** the readiness reviewer asks for a test of `build` with two owning modules. Stage 8 (zoom-8r-N8) found the "more than one module" check speculative: `add_variable` creates one variable per module. The proposal is to drop that check (line 1112) rather than test it. `build` maps each variable to the module whose `state` it is, and raises when a `KerasNetwork` variable is missing or has no owner.
*   ***Proposed Edit:***
    *   Group item 9 by check (as in st-M8). Add these tests:
        *   `in_safe_mode()` is true during deserialization even after `keras.config.enable_unsafe_deserialization()`, run in a subprocess;
        *   the record-count cap;
        *   a Functional config;
        *   one test per rule of IR-M12;
        *   `to_variable` keeps the values (IR-B1).
    *   Item 16 gets these tests:
        *   a snippet cannot read a file the test writes to a host temporary directory outside the sandbox binds;
        *   `__init__` validation;
        *   `evaluate` on an unknown id costs nothing;
        *   the order of the `evaluate` contract (IR-M1).

### [IR-M19] [`style`; also zoom-8r-N3] - Severity: Major
*   **Affected Scope:** lines 867-871 and item headings
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   The intro reads: "in the order they merge into the hackathon branch; each pull request passes `./shell/test.sh`; opening a pull request upstream never blocks PR 4". Use "depends on" throughout.
    *   Tag each item Must, Should or Could, following Scope.
    *   Items 11, 12 and 17 (docs) are Should; PR 4 does not wait for them.

### [IR-M20] [`implementation-readiness`, `codebase-details`] - Severity: Major
*   **Affected Scope:** lines 1302-1307
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** give the exact command: `docker run --rm -it --privileged -v "$PWD":/work -w /work python:3.13 bash -c "apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural && uv run pytest …"`. Mount the repository at `/work`, not under `/usr`, so that the sandbox's read-only binds do not expose `examples/`. If the container cannot confine, the sandbox tests count as verified only in fork CI.

### [IR-M21] [`codebase-details`, `implementation-readiness`] - Severity: Major
*   **Affected Scope:** items 3, 11 and 17
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:***
    *   `jax; platform_system != 'Darwin' or platform_machine != 'x86_64'`, in both the extra and the dev group. That marker excludes only Intel macOS, which has no current jaxlib wheel.
    *   Add `docs/Synalinks API/Modules API/index.md` and `docs/Synalinks API/Optimizers API/index.md` as Modify.
    *   Pages use `::: synalinks.src.modules.neural.neural_network` and `::: synalinks.src.optimizers.weight_space_programmer`.

### Nits

| Id | Suggestion | Proposed edit |
| :--- | :--- | :--- |
| IR-N1 | PROPOSE FIX | "no Keras object is created before check 5 (`deserialize_keras_object` is not called)"; same at lines 88 and 336 |
| IR-N2 | PROPOSE FIX | "fixed in this design before the runs (link to the commit)"; "mean over 3 seeds" applies to both clauses |
| IR-N3 | PROPOSE FIX | Warnings bullet names the ignored categories |
| IR-N4 | PROPOSE FIX | `uv run zensical build --clean`; format only the touched files |
| IR-N5 | PROPOSE FIX | the variable-to-module map is keyed by variable name and built under `no_automatic_dependency_tracking` |
| IR-N6 | PROPOSE FIX in part | reuse `_target_key` (`trainer.py:98`) for `reward_by_class`, and call the agent with `training=False`. **DECLINE** the OMEGA build-time `Program` pattern: lazy construction (IR-M7) is simpler |
| IR-N7 | PROPOSE FIX | `predict` calls `model(features, training=False)`; `compile_config` is dropped (in IR-B1) |
| IR-N8 | PROPOSE FIX | 65,536 bytes measured in UTF-8 before `json.loads`; paths compared against `model.weights`; import `SafeModeScope` from `keras.src.saving.serialization_lib` |
| IR-N9 | PROPOSE FIX | `get_config` stores the current variable content; an empty description falls back to the `KerasNetwork` docstring (stated); `output_size` defined; `int` regression outputs rounded to the nearest integer; the microVM note goes in the optimizer page only, and line 620 is aligned |
| IR-N10 | PROPOSE FIX | enable Actions on the fork; open pull requests against the fork's `main` |
| IR-N11 | PROPOSE FIX | `report.py` computes the verdict ("beats" means a higher mean), uses ddof = 1, lists the plots, and reads the trajectory as the list of RLM messages written by `run_rlm.py` |
| IR-N12 | PROPOSE FIX | PR 1 wording ("without duplicates", `sub_language_model` and `decision_model` named); testable comparison instead of "as before" |
| IR-N13 | PROPOSE FIX | the lock pins one version within `>=3.16.0,<4` |
| IR-N14 | PROPOSE FIX | covered by IR-M13 |
| IR-N15 | PROPOSE FIX | "65,536 bytes"; indicative mood; dict literals; `tuple[str, float] \| None` |
| IR-N16 | DECLINE | splitting `build(inputs)` and the instructions into sub-bullets is cosmetic; the instructions are rewritten anyway in IR-M5 |
| IR-N17 | PROPOSE FIX | drop "costs little"; `__init__` raises `ValueError` on invalid arguments |
| IR-N18 | PROPOSE FIX | test wording in item 16 (microVM claim, budget-error case, counters, which CUJ 4 branch is checked, "functional-API program") |
| IR-N19 | PROPOSE FIX | `run_rlm.py` output sentence; "cost in US dollars"; "host tools" |
| IR-N20 | PROPOSE FIX | drop "the page the jury opens first"; image tag; the pilot's spend counts toward the cap; spell out EGM in the footer |
