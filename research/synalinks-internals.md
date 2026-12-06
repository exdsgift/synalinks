# Synalinks internals that the weight-space programming pieces plug into

Research ticket: `.scratch/wsp-hackathon/issues/02-synalinks-code-research.md`
Design source: issue SynaLinks/synalinks#390.
Code read at commit `e57725a` (main). All paths are relative to the repo root.
"Verified" means a claim was checked by running code; everything else was read from source.

## 1. Optimizer lifecycle and candidate population

### Trainer → optimizer calls

`Trainer.fit` drives the optimizer in this order:

- `on_train_begin(trainable_variables)` (`synalinks/src/trainers/trainer.py:727`).
- Per epoch: `on_epoch_begin(epoch, vars)` (`trainer.py:737`).
- Per batch: `on_batch_begin(step, epoch, vars)` (`trainer.py:751`), then `train_on_batch(step, x, y, val_x, val_y)` (`trainer.py:770-777`), then `on_batch_end(step, epoch, vars)` (`trainer.py:782`).
  - `val_x`/`val_y` is a stratified minibatch of the validation set when `minibatch_size` is set (`trainer.py:759-768`).
- `on_epoch_end(epoch, vars, logs, val_size)` (`trainer.py:822`), and finally `on_train_end` (`trainer.py:841`).

`train_on_batch` calls `optimizer.optimize(step, trainable_variables, x, y, val_x, val_y)` inside `op_scope("optimizer")` (`trainer.py:1093-1104`). The program is attached to the optimizer at compile time with `set_program` (`trainer.py:244`; `optimizer.py:158-175`).

### `Optimizer.optimize` (`synalinks/src/optimizers/optimizer.py:588-707`)

1. `build(trainable_variables)` runs once if `not self.built` (`:608-609`).
2. Predicts on the **training** batch with `training=True` and computes per-sample rewards (`:611-620`). Those rewards are folded into the variables' `predictions` (`:622-625`). The `observe_training_batch` hook is called (`:627`, no-op base `:709-714`).
3. **Parent scoring.** It takes the variables' current content with `Trainable` keys and reward metadata masked (`:631-642`). If that content is already a stored candidate (`find_candidate`), it predicts on `val_x` and folds the scalar reward into that candidate's running mean (`:643-661`).
4. **Proposal.** `await self.propose_new_candidates(step, vars, x=x, y=y, y_pred=y_pred, rewards=train_rewards, training=True)` (`:663-671`). **`val_x`/`val_y` are not passed to it.**
5. **Child scoring.** If the variable content changed (`children != parents`), it predicts on `val_x` and calls `maybe_add_candidate(step, var, reward=..., weight=len(val_x))` for every variable (`:676-697`). Without a change, the parent's measurement stands.
6. The reward tracker is updated and program metrics on the validation batch are returned (`:705-707`).

So "score the parent on the validation batch, propose, score the child on the same batch" is inherited for free. A subclass only overrides `propose_new_candidates`, which must leave the new candidate **assigned in the variable**.

### Population primitives

- `candidate_score(c)` = `reward - reward_uncertainty / sqrt(reward_count)` (`optimizer.py:274-289`).
- `find_candidate(var, content=None)`: linear scan of `candidates + best_candidates`. It compares the content of each, masked with `out_mask_json`, by dict equality (`optimizer.py:291-302`).
- `fold_reward(c, reward, weight)`: sample-weighted running mean, updated in place (`optimizer.py:304-313`).
- `assign_candidate(var, new_candidate=None, examples=None)`: `var.update({**new_candidate.get_json(), ...})` (`optimizer.py:777-815`). `new_candidate` must have `.get_json()` (a `JsonDataModel`/`DataModel`), not a plain dict.
- `maybe_add_candidate(step, var, new_candidate=None, examples=None, reward=None, weight=1)` (`optimizer.py:817-871`). It masks the candidate (or the variable's current content) and folds into a known equal candidate. Otherwise it appends `{**content, examples, reward, reward_count}` to `candidates`.
- `on_train_begin`: seeds `seed_candidates` with the variable's current content when none were given, and clears `candidates`/`best_candidates` (`optimizer.py:370-399`).
- `on_epoch_begin`: clears `predictions` and `candidates` (`optimizer.py:430-447`).
- `on_batch_begin` (base): epoch 0 writes a random seed candidate into the variable. Later epochs write a random `best_candidate`. It also resets `nb_visit`/`cumulative_reward` (`optimizer.py:501-551`).
- `on_batch_end`: writes the best (`candidate_score`) of `candidates + best_candidates` into the variable and increments iterations (`optimizer.py:553-586`).
- `on_epoch_end`: folds `val_reward` into the promoted candidate and keeps the top `population_size` as `best_candidates`. It writes the best into the variable and appends it to `history` (`optimizer.py:449-499`).
- `on_train_end`: writes the highest-reward candidate into the variable (`optimizer.py:401-428`).
- `select_variable_name_to_update`: softmax over the inverted per-batch mean reward. `nb_visit == 0` scores 100000, i.e. always picked (`optimizer.py:336-357`).

### How existing optimizers implement `propose_new_candidates`

- **`EvolutionaryOptimizer.propose_new_candidates`** (`synalinks/src/optimizers/evolutionary_optimizer.py:188-278`):
  1. Picks one variable via `select_variable_name_to_update` (`:212-214`).
  2. Picks mutation vs crossover (`select_evolving_strategy`, crossover with probability `merging_rate`, `:344-357`).
  3. Selects a parent from `best_candidates`, falling back to a seed on the very first step (`:220-231`).
  4. Calls `mutate_candidate` / `merge_candidate` (`:233-273`) and then `assign_candidate(var, new_candidate=...)` (`:275-278`).
  5. Its `on_batch_begin` swaps the random pick for `select_candidate` (random/best/softmax, `:122-174`).
- **`OMEGA`** (`synalinks/src/optimizers/omega.py`):
  - `build()` creates, per variable schema, a mutation `Program` and a crossover `Program`. Each is `Input(MutationInputs) → ChainOfThought|Generator(data_model=<variable schema minus Trainable keys>)` (`omega.py:489-580`).
  - `mutate_candidate` builds `MutationInputs(program_description, good_predictions, bad_predictions, variable_description, current_variable)` from `split_predictions` (`omega.py:704-747`) and runs the program. On any exception it warns and returns `None`, keeping the current candidate (`omega.py:748-760`). `assign_candidate` treats `None` as a no-op (`optimizer.py:793`).
  - `on_epoch_end` with `algorithm="dns"` ranks by Dominated Novelty Search. Distances come from `similarity_distance`, which **embeds every string leaf of the candidate** (`candidate_content_texts` = `tree.flatten(content)`, `omega.py:231-255`) unless `distance_function=` is given (`omega.py:843-845`, `:895-935`).
- **`GreedyOptimizer`/`RandomFewShot`** only touch `examples`. `RandomFewShot` is not usable with code/data variables (`synthesis/python_synthesis.py:179-180`).

## 2. Trainable variables: schema, storage, serialization

- **`Trainable`** (`synalinks/src/backend/pydantic/base.py:273-318`) is a pydantic `DataModel` with optimizer bookkeeping fields: `examples, current_predictions, predictions, seed_candidates, candidates, best_candidates, history` (lists) and `nb_visit, cumulative_reward`. A trainable variable type subclasses it and adds its content fields:
  - `Instructions(instructions: Optional[str])` (`base.py:348-353`).
  - `PythonScript(python_script: str)` (`synthesis/python_synthesis.py:21-58`).
  - `SequentialPlan(steps: List[str])` (`synthesis/sequential_plan_synthesis.py:23-28`).

  **No existing variable has a dict-valued content field.** `KerasNetwork` would be the first.
- A variable is trainable only if its schema contains `Trainable`'s schema: `is_trainable` uses `contains_schema` (`base.py:327-339`), and `add_variable` sets `trainable = trainable and is_trainable(data_model)` (`synalinks/src/modules/module.py:413`).
- **`Variable`** (`synalinks/src/backend/common/variables.py`):
  - It holds a JSON dict (`_json`) plus a standardized schema from `data_model.get_schema()` (`:110-181`).
  - Its description comes from the schema's `description`, i.e. the class docstring, unless passed (`:175-181`).
  - `get(key)` returns the **live object** (`:377-384`). `update(kv)` is a shallow `dict.update` with **no schema validation** (`:406-412`). `assign` also does no validation (`:242-271`).
- Module side: `self.state = self.add_variable(initializer=<DataModel>(...).get_json(), data_model=<DataModel>, name="state_" + self.name)` (`python_synthesis.py:339-346`; `add_variable` at `module.py:383-423`).
- **Serialization.**
  - `Program.save` writes the config plus `get_state_tree()` as JSON with orjson (`programs/program.py:468-493`). `get_state_tree` nests each variable's full `get_json()` under its `/`-split path (`program.py:611-674`). The full JSON includes `candidates`, `best_candidates`, `history` and `seed_candidates`, so a network is stored up to roughly `1 + population_size + len(history) + seeds` times.
  - Loading (`set_state_tree` → `_assign_program_variables` → `_fields_by_variable` → `_flatten_nested_dict`, `program.py:676-767`) **recurses into every dict value**, then splits variable path and field name at the last `/`. This is used by `load_variables` (`:792-808`), `Program.load` (`:892`), `ProgramCheckpoint` (`callbacks/program_checkpoint.py:92`) and `BackupAndRestore` (`callbacks/backup_and_restore.py:155`).
  - **Verified** with a verbatim copy of those functions: a variable with `architecture: {...}` and `weights: {"dense/kernel": [...]}` produces pseudo-variable paths `.../state_x/architecture`, `.../architecture/config` and `.../weights/dense`. `_assign_program_variables` then hits `by_path[own_path]` (`program.py:737-739`) → **KeyError**. Saving works; loading back does not. Repro (the logic of `program.py:756-767` + `:741-746`):

  ```python
  def flatten(d, prefix=""):
      out = {}
      for k, v in d.items():
          out.update(flatten(v, prefix + k + "/") if isinstance(v, dict) else {prefix + k: v})
      return out
  tree = {"p": {"nn": {"state_nn": {"examples": [], "architecture": {"class_name": "Sequential",
          "config": {"layers": []}}, "weights": {"dense/kernel": [[0.1]]}}}}}
  print({p.rpartition("/")[0] for p in flatten(tree)})
  # {'p/nn/state_nn', 'p/nn/state_nn/architecture', 'p/nn/state_nn/architecture/config',
  #  'p/nn/state_nn/weights/dense'}  -> only the first is a real variable path
  ```
- **`out_mask_json`** (`backend/common/json_utils.py:177-264`) is applied to every candidate on every comparison (`find_candidate`, `maybe_add_candidate`, `optimize`):
  - It `deepcopy`s the whole JSON (`:195`).
  - It **recurses** into nested dicts and lists of dicts (`:220-226`).
  - It drops any key whose *singularized, numeric-suffix-stripped* form is in the mask (`:202`, `:213-216`). The mask is `Trainable` keys plus `reward`, `reward_count` (`optimizer.py:34`, `:294`).

## 3. `RecursiveLanguageModelAgent` API (`synalinks/src/modules/agents/rlm_agent.py`)

- **Constructor** (`:901-1091`). It takes the `FunctionCallingAgent` arguments plus:
  - `sub_language_model` (defaults to `language_model`, `:962-966`)
  - `tools`/`sandbox_tools` (in-sandbox functions), `native_tools` (LM-callable, `:1062-1091`)
  - `max_iterations=20`, `timeout=60` (per snippet), `recursive=True`, `max_llm_calls=50`, `max_output_chars=10_000`
  - `sandbox`/`sandbox_type` (default `MirageSandbox`, `:973-977`), `workdir`, `max_subagent_depth`
- **Reserved names:** `submit, llm_query, llm_query_batched, run_python_code, spawn_subagents, merge_subagent, discard_subagent` (`:1104-1124`).
- **The only native tool is `run_python_code(code)`** (`:1152-1206`). It runs the snippet in the persistent sandbox and returns `{stdout, stderr?, error?, images?}` clipped to `max_output_chars`.
- **Sandbox functions** (`submit`, `llm_query[_batched]`, user `tools`) are host callables. They are bound into the sandbox with `sandbox.bind_functions` and called from snippet code as plain sync functions (`:1436-1439`). The prompt lists them as `def` stubs built at **construction** time from `tools` (`:1008-1021`, `get_sandbox_functions_guidance` `:243-300`).
- **Per-call wiring (`_begin_call`, `:1386-1487`).**
  - `call_tools = dict(self.tools)` + a fresh `submit` bound to a private holder + `self._build_extra_call_tools()` (fresh `llm_query` budget counter and lock per call, `:1126-1150`).
  - The input JSON is bound once as `inputs` (pinned, so a snippet cannot clobber it) via `sandbox.run_code(..., inputs={"_rlm_inputs": inputs_json})` (`:1446-1459`).
  - The LM prompt only sees an `InputsSummary` (previews and sizes), never the full input (`:1401-1410`).
  - Sandbox resolution is `call(..., sandbox=)` kwarg > constructor `sandbox` > a fresh `sandbox_type(timeout=self.timeout)` (`:1417-1423`). `call(**kwargs)` forwards to `_begin_call` (`function_calling_agent.py:688`, `:722`).
- **Termination.**
  - `submit(result=...)` in a snippet writes to the holder. If the agent has a schema, the payload is `jsonschema`-validated; on failure the error is fed back and the loop continues (`:1554-1573`). An accepted payload short-circuits the final LM call (`:1609-1626`).
  - If `max_iterations` runs out without `submit`, a **final generator formats the trajectory into the schema** (`:1627-1634`).
- **Host tool marshalling.**
  - `_adapt_tool_for_sandbox` maps positional args to kwargs and awaits the `Tool` on the host (`:564-595`).
  - A `Tool` needs an `async def` with a docstring and an `Args:` entry plus a type hint for every parameter (`modules/core/tool.py:194-216`, `:84-94`). A non-dict return is wrapped as `{"result": ...}` (`tool.py:354-378`).
- **Tests** mock `litellm.acompletion` with `side_effect` lists of `run_python_code` tool calls (`_exec_tool_call`, `rlm_agent_test.py:47-70`). Example: a user tool called through the sandbox and `submit` (`rlm_agent_test.py:558-577`). The tests use a real `MirageSandbox`.

## 4. Sandbox (`MirageSandbox`)

- **Execution model** (`sandboxes/mirage_sandbox.py:819-827`; bootstrap `utils/sandbox_bootstrap_utils.py`). Each `run_code` spawns a **fresh `python3`**. The namespace is restored from a dill state file before the snippet and saved after (`bootstrap.py:263-269`, `:402-433`). If the whole namespace cannot be pickled, unpicklable values are **silently dropped** per key (`:412-428`). Modules are re-imported on every run.
- **Inputs** are dill-pickled host-side and loaded into the namespace (`mirage_sandbox.py:1870-1873`; `bootstrap.py:286-291`), so `run_code(inputs=...)` can carry numpy arrays. The RLM, however, passes `inputs.get_json()` (`rlm_agent.py:1401`, `:1449`), so the agent sees nested lists.
- **Bound functions use JSON RPC.**
  - The in-sandbox stub does `json.dumps({"name", "args", "kwargs"})` with no `default=` (`bootstrap.py:344-358`). **Passing a numpy array (or any non-JSON value) to a host tool raises in the snippet.**
  - Host-side results are `json.dumps`-checked, and a non-JSON result falls back to `get_json()` or `str()` (`mirage_sandbox.py:1886-1929`).
  - Tool exceptions come back to the snippet as `RuntimeError("<Type>: <msg>")` (`bootstrap.py:356-357`).
  - Stubs are synchronous, so one snippet's tool calls run sequentially (`bootstrap.py:359-373`).
- **Timeout:** `run_code` raises `TimeoutException` past `timeout`. The RLM passes `timeout=60` per snippet (`rlm_agent.py:1423`). Host tool time (e.g. an `evaluate` that runs the program) counts against the snippet's budget, because the stub blocks.
- **Environment variables:** `sandbox.envs` (`sandbox.py:1605-1606`) is applied with `os.environ.update` before the snippet runs (`mirage_sandbox.py:1861`; `bootstrap.py:59`). Setting `sandbox.envs["KERAS_BACKEND"] = "numpy"` therefore takes effect before any `import keras` in the snippet.
- **Which packages are importable:**
  - **Linux namespaces and macOS Seatbelt:** the host Python install, site-packages and `PYTHONPATH` are bound read-only into the confined root, "which already make host-installed libraries importable" (`mirage_sandbox.py:1052-1060`, `:1079-1095`). **Keras is importable iff it is installed in the host environment.**
  - **macOS microVM (Apple silicon with libkrun):** the guest is a pinned `python:3.12-slim` arm64 image (`utils/microvm_utils.py:63-75`) with a fixed wheel list (`microvm_utils.py:97-196`; installed at `:664-667`): numpy, scipy, pandas, polars, matplotlib (+ deps), pillow, pydantic, e2b-charts, plus dill (`:653-663`). Host macOS binaries cannot run in the guest (`mirage_sandbox.py:865-867`). **Keras, h5py, ml-dtypes, optree, absl-py, namex and rich are not in the guest, so `import keras` fails there today.**
  - **Intel Macs** use Seatbelt (`mirage_sandbox.py:869-870`). The development machine for this work is Intel (`platform.machine() == x86_64`). There, `uv sync` currently fails because lancedb ships no macOS x86_64 wheel (observed during this research), so the test suite could not be run locally.
- **Confinement** is on by default and fails closed (`mirage_sandbox.py:829-851`, `:1167-1182`). Network is cut by default.

## 5. Keras today

- Keras is **not** a dependency. `keras-tuner>=1.4` is a dev dependency (`pyproject.toml:174-183`), which locks `keras 3.15.1` with deps `absl-py, h5py, ml-dtypes, namex, numpy, optree, packaging, rich` (`uv.lock:2432-2448`). **h5py comes with keras as a hard dependency.** The issue's "No h5py" point only means the variable format does not use HDF5.
- The tuner integration does **not** set `KERAS_BACKEND`. `disable_keras_backend()` installs **stub modules** in `sys.modules["keras"]` so `keras_tuner` imports without a backend (`utils/keras_backend.py:3-38`). It is a no-op if `keras` is already in `sys.modules` (`keras_backend.py:185-198`).

## 6. Operational and cost metrics

- Every `LanguageModel` keeps all-time counters (`cumulated_cost`, `cumulated_tokens`, ...) and per-phase counters `{inference,reward,optimizer}_cumulated_{calls,prompt_tokens,completion_tokens,tokens,elapsed_s,cost,...}` (`modules/language_models/language_model.py:741-814`).
- The phase comes from the `op_scope` contextvar:
  - `predict_on_batch` sets `inference` (`trainer.py:1197`).
  - `compute_reward` sets `reward` (`trainer.py:386`).
  - `optimize` runs under `optimizer` (`trainer.py:1096`).
  - The scopes nest, so program LM calls made *inside* the optimizer through `predict_on_batch` are booked as `inference`.
- Metrics:
  - `LMOperationalMetric` subclasses read `<phase>_cumulated_<suffix>` summed over the bound LMs (`metrics/lm_metrics.py:100-176`; optimizer family `:1392-1411`, e.g. `OptimizerCost` `:1705`).
  - `ProgramOperationalMetric` (`ProgramCalls`, `ProgramCost`, ..., `metrics/program_metrics.py:33-235`).
  - Binding happens at `compile()` (`trainer.py:260-272`) to the LMs found by `_collect_language_models` (`lm_metrics.py:47-86`). That function walks `model_holders(program)`, i.e. the program's modules plus the reward's (`metrics/metrics_utils.py:21-42`), and reads `language_model`, `sub_language_model` and `decision_model`.
  - **The optimizer's own LMs are not walked.** An optimizer LM is counted only if it is the same instance as a program/reward LM. For a program made only of a `NeuralNetwork` (no LM), `Optimizer*` metrics would report 0, as far as the code shows (not verified by running).

## 7. Closest module-with-trainable-variable example: `PythonSynthesis`

`synalinks/src/modules/synthesis/python_synthesis.py` is a non-LM module whose state is a code/data variable:

- **Constructor.** Validates arguments, builds `seed_candidates`, and calls `add_variable(initializer=PythonScript(...).get_json(), data_model=PythonScript, name="state_"+name)` (`:271-346`).
- **`call`.**
  - Reads `self.state.get("python_script")`, executes it and returns a `JsonDataModel(json=..., schema=self.schema, name=self.name)` (`:360-475`).
  - When `training=True` it **appends a prediction** `{"inputs", "outputs", "reward": None}` to `state["current_predictions"]` (`:372-431`). This feeds `assign_reward_to_predictions` and the per-variable struggle signal (`optimizer.py:730-775`).
  - On failure it returns `default_return_value` (`:454-475`).
- **`compute_output_spec`** returns a `SymbolicDataModel(schema=self.schema)` (concatenated with logs, `:477-497`).
- **`get_config`/`from_config`** serialize `sandbox_type` by registered name and tools via `serialization_lib` (`:499-549`).
- **Tests** (`python_synthesis_test.py`) cover: a functional `Program` build and run (`:42`), timeout (`:74`), happy path, syntax/runtime/missing-result/schema-failure fallback to the default (`:120-158`), stdout capture, argument validation (`:177-197`), tools bound by name (`:199-256`) and sandbox injection and state persistence (`:258-358`).

Registration: optimizers go in `ALL_OBJECTS` of `synalinks/src/optimizers/__init__.py:10-21`. Public names come from `@synalinks_export(...)` and are generated into `synalinks/api` with `api_gen.py` (CLAUDE.md).

## Implications for our design

### Extension points

- **`RLMOptimizer(Optimizer)`.** Override:
  - `__init__` (call `super().__init__` first; `_check_super_called`, `optimizer.py:265-272`)
  - `build(trainable_variables)` (create the agent once; set `self.built = True`)
  - `propose_new_candidates(step, vars, x, y, y_pred, rewards, training)`
  - `get_config`/`from_config` (LM via `serialization_lib`, like `evolutionary_optimizer.py:359-380`)

  Keep the base `optimize`, `on_batch_*` and `on_epoch_*`. Subclass `Optimizer` directly, not `EvolutionaryOptimizer`: there is no crossover, and `mutate_candidate` is the only shape we would reuse. Optionally override `observe_training_batch` to keep hard examples, the way OMEGA does (`omega.py:590-619`).
- **Inside `propose_new_candidates`:**
  1. Pick the variable (`select_variable_name_to_update`), or only `KerasNetwork` variables.
  2. Split best/worst predictions (copy OMEGA's `split_predictions`, `omega.py:652-702`).
  3. Run the agent.
  4. Assign the result with `assign_candidate(var, new_candidate=JsonDataModel(json=..., schema=var.get_schema()))` or with `var.update({...})`.
  5. On agent failure, warn and leave the variable unchanged. `optimize` then treats the step as a no-op (`optimizer.py:676-680`).
- **The validation batch never reaches `evaluate` by construction:** `propose_new_candidates` does not receive `val_x` (`optimizer.py:663-671`). Our `evaluate` should close only over the `x, y` it is given. A test can assert that `evaluate` was called with the training inputs only.
- **`evaluate(candidate)` as a host tool:**
  - Build it as a `Tool(async def evaluate(candidate: dict) -> dict)` with a docstring and `Args:`.
  - It must swap the candidate into the variable, run `self.program.predict_on_batch(x, training=False)` and `self.program.compute_reward(x=x, y=y, y_pred=...)`, then restore the old JSON in `finally` under an `asyncio.Lock`.
  - Use `training=False` so the evaluation does not append to `current_predictions`, which would corrupt the struggle signal (`python_synthesis.py:372`; `optimizer.py:749-775`).
  - The per-proposal budget counter and lock follow `_build_llm_query_tool` (`rlm_agent.py:479-509`).
- **Per-call tools are not a public RLM API.** `self.tools` is fixed at construction (`rlm_agent.py:1392`), and the `def` stubs in the prompt are rendered at construction (`:1008-1021`). Options:
  - **(a, recommended)** Construct the agent once with a stable `evaluate` `Tool` whose body delegates to per-proposal state held on the optimizer: training `x/y`, budget counter, lock, best-so-far. Reset that state at the start of each proposal. Concurrent proposals cannot happen within one `optimize` call, which runs propose sequentially.
  - **(b)** Subclass the RLM and override `_build_extra_call_tools` (`rlm_agent.py:1126-1150`). Its tools are bound per call but **not advertised**, so document them in `instructions`.
  - **(c)** Build a new agent per proposal (simple, but discards the agent's trainable instructions between proposals).

### Constraints

- **Do not make the agent's output schema the `KerasNetwork` itself.** If `max_iterations` runs out without `submit`, the final generator would ask the LM to type the whole network as JSON (`rlm_agent.py:1627-1634`). The submit payload is also validated against that schema (`:1560-1567`). Use a small output model instead (e.g. `{"summary": str}`), and capture the candidate host-side:
  - either through `submit(result={"candidate": ...})` validated by our own checks,
  - or more robustly by having the optimizer keep the **best valid candidate seen by `evaluate`**, or the one passed to a dedicated host tool. Then fall back to it when the agent does not submit.
- **The RPC is JSON only.** Candidates passed from the snippet to `evaluate` must be lists, not numpy arrays (`bootstrap.py:346-348`). Provide in-sandbox helpers that convert numpy to lists, defined by a pre-run snippet on a sandbox we own and pass via `agent(inputs, sandbox=sb)` (`rlm_agent.py:1417-1423`). Expect `RuntimeError` text for tool errors (`bootstrap.py:356-357`). Return compact dicts, e.g. mean reward, budget left and a few worst samples, because the result lands in stdout and is clipped to `max_output_chars` (`rlm_agent.py:1168-1204`).
- **Loading the weights into the REPL.** Agent `inputs` reach the sandbox as JSON (nested lists), and the prompt only gets an `InputsSummary`, so the weights stay out of the prompt (`rlm_agent.py:1401-1410`). To hand over numpy arrays directly, pre-run `sandbox.run_code(setup, inputs={"weights": {k: np.array(v)}})`. That path is dill, not JSON (`mirage_sandbox.py:1870-1873`). Also assign the result to a pinned or ordinary variable, because `inputs=` bindings do not persist across runs (`rlm_agent.py:1440-1445`).
- **Keras in the sandbox:**
  - On Linux and Seatbelt it works once keras is a host dependency (`mirage_sandbox.py:1052-1060`).
  - On the Apple-silicon microVM it needs keras and its deps added to `GUEST_WHEELS` (`microvm_utils.py:103-196`, `:664-667`). That is a real code change, and ticket 03 should confirm which deps the numpy backend actually imports at runtime (h5py is imported lazily or not at all? unverified).
  - Set `sandbox.envs["KERAS_BACKEND"] = "numpy"` (`bootstrap.py:59`), because the microVM inherits no host environment (`mirage_sandbox.py:862-863`).
  - Every snippet is a fresh process, so `import keras` is paid on every `run_python_code` turn, and a `keras.Model` in the namespace may be dropped silently if dill cannot pickle it (`bootstrap.py:412-428`). The instructions should tell the agent to keep weights as numpy arrays and the config as a dict, and to rebuild the model inside each snippet that needs it.
- **Size and cost of JSON weights:**
  - Every comparison deep-copies the full candidate (`json_utils.py:195`). `find_candidate` scans the whole population (`optimizer.py:299-301`).
  - The saved program carries the network in `candidates`, `best_candidates`, `history` and `seed_candidates` (section 2). `max_params` caps all of these.
- **Mutation discipline.** `Variable.get` returns live objects (`variables.py:377-384`), and `on_batch_begin`/`on_batch_end` do shallow `update({**candidate})` (`optimizer.py:520-535`, `:581-585`). The variable's `weights` dict can therefore be **the same object** as a stored candidate's. Never mutate `state.get("weights")` in place, in the module, in `evaluate` or in the restore path. Always `update()` with fresh objects. Restore by re-assigning the saved references.
- **Module side (`NeuralNetwork`).** Follow `PythonSynthesis`:
  - `add_variable(initializer=KerasNetwork(...).get_json(), data_model=KerasNetwork, name="state_"+name)`
  - return a `JsonDataModel` of `self.schema`
  - append to `current_predictions` when `training=True`
  - `compute_output_spec` returns `SymbolicDataModel(schema=self.schema)`
  - the cache key is a hash of `architecture`

  `update()` does no schema validation (`variables.py:406-412`), so candidate validation is entirely ours.
- **Operational metrics.**
  - The agent's LM calls happen under `op_scope("optimizer")` and are written to the LM's `optimizer_cumulated_*` counters (`language_model.py:797-814`). The `Optimizer*` metrics only see LMs reachable from the program or reward (`metrics_utils.py:21-42`; `lm_metrics.py:80-85`).
  - To "report the agent's LM usage through the existing operational metrics", extend `_collect_language_models`/`model_holders` to include `program.optimizer`'s modules, and test it. Alternatively, document that the optimizer LM must be shared.
  - Program inference inside `evaluate` is booked as `inference` (nested `op_scope`, `trainer.py:1197`).

### Gotchas

1. **Saving works, but loading a dict-valued variable breaks.** `Program.load`, `load_variables`, `ProgramCheckpoint` and `BackupAndRestore` all go through `_flatten_nested_dict`, which recurses into `architecture`/`weights` and then fails with a KeyError (verified, `program.py:737-767`). Weight keys containing `/` make it worse. Fix one of two ways:
   - make `_fields_by_variable` stop at variable paths (match known variable paths instead of flattening every dict),
   - or store `architecture`/`weights` as JSON-encoded **strings** or as a **list** of `{"path", "shape", "values"}` records.

   This is a design decision for ticket 05. The round-trip test the issue's plan demands would catch it.
2. **`out_mask_json` is recursive and plural-insensitive.** A nested key in `architecture`, or a weights dict keyed by layer name, that singularizes to `example`, `prediction`, `candidate`, `history`, `reward`, ... would be silently stripped from candidates (`json_utils.py:202-226`). A layer named `predictions` is safe only while weights use flat `"predictions/kernel"` keys. Never nest weights by layer name.
3. **OMEGA as a baseline on `KerasNetwork`:**
   - DNS embeds every float leaf as a separate text (`omega.py:231-241`), so use `algorithm="ga"` or a custom `distance_function`.
   - Its Generator must emit the full variable schema as structured output, and `Dict[str, ...]` (`additionalProperties`) schemas may be refused by strict structured-output providers. This is unverified.
4. **The `description` field on `KerasNetwork` is candidate content** (only `Trainable` keys are masked). The agent can rewrite it, and it takes part in candidate equality. Either keep it out of the variable (pass it on the module or optimizer) or re-impose it on every submitted candidate.
5. **Host tool time counts against the snippet timeout** (RLM `timeout=60`, `rlm_agent.py:927`, `:1423`). Running the program on a training batch inside `evaluate` must fit in that budget, or the optimizer should raise `timeout`.
6. **The issue's claim that the tuner integration sets `KERAS_BACKEND` is wrong.** `disable_keras_backend` stubs keras instead (`keras_backend.py:3-38`). Removing it means keras must be importable for real. In a single pytest process, any test that calls `disable_keras_backend()` before real keras is imported will leave stubs in `sys.modules`. Importing keras in `synalinks/__init__.py` makes that function a no-op (`keras_backend.py:185-198`).
7. **`nb_visit == 0` makes a variable always selected** (`optimizer.py:341-342`). If `NeuralNetwork` does not record predictions when `training=True`, the selection signal is meaningless in multi-variable programs.
8. **Local test runs.** On this Intel Mac `uv sync` fails (lancedb has no x86_64 macOS wheel), so tests need Linux/CI or an arm64 Mac.
