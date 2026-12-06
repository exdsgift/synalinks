# Weight-Space Programming in Synalinks

*   **Author:** Gabriele Durante
*   **Status:** Draft
*   **Date:** 2026-12-06

--------------------------------------------------------------------------------

## Overview

This design adds weight-space programming to Synalinks. In weight-space
programming, a language model (LM) reads the raw weights of a small neural
network and writes new weights, and possibly a new architecture, from a
plain-language goal. No gradients are computed. The design adds three pieces:

1.  A `NeuralNetwork` module that runs a small Keras network on the NumPy
    backend inside a Synalinks program. It only runs inference.
2.  A `KerasNetwork` trainable variable that stores the network as JSON: its
    architecture, its named weights and a task description written by the user.
3.  A `WeightSpaceProgrammer` optimizer. For each proposal it runs a Recursive
    Language Model (RLM) agent that writes and runs Python against the network
    in a sandbox, asks the host to score candidates within a fixed evaluation
    budget, and submits one candidate.

The design also covers the tests for these pieces and a reproducible experiment
that measures whether the evaluation budget helps. The work answers the
proposal in [SynaLinks/synalinks#390](https://github.com/SynaLinks/synalinks/issues/390)
and is built for the Synalinks Weight Space Programming Hackathon.

## The Problem

Every trainable variable in Synalinks today holds text: instructions, few-shot
examples or Python scripts. Optimizers such as OMEGA improve a program by
having an LM rewrite that text. Synalinks has no variable that holds numbers
and a network structure, so it cannot train even a small neural network, and
it cannot compare LM-driven training with backpropagation on the same task.

Recent work shows that a general-purpose LM can write useful network weights.
The original report ("Sparks of Weight-Space Programming", November 2026) had
an LM write Python against network weights in a locked sandbox, with forward
passes counted against a host-side budget of 0, 10, 25 or 50 passes. It removed
planted faults and wrote structured game policies from scratch. A published
critique (arXiv 2611.08070) argues that much of the LM's "reading" of weights
comes from memorized dataset priors, and that editing gains may come from
search rather than understanding. Any new implementation must therefore
measure the effect of the evaluation budget under conditions where memorized
priors cannot help.

This fits Synalinks' scope: learning without gradients, with an LM as the
optimizer, judged by rewards and metrics. The proposal makes the network a
trainable variable like any other, so the existing training loop
(`compile()`, `fit()`, candidate populations, validation-based selection,
saving and loading) applies to it unchanged.

Two facts found while preparing this design shape the solution:

*   **The evaluation budget is easy to void.** If the sandbox holds Keras and
    labelled training rows, the agent can run as many forward passes as it
    likes outside the count, and the budget no longer measures anything.
*   **Keras safe mode does not block what this design needs blocked.**
    `keras.Model.from_config` has no `safe_mode` argument, and safe mode only
    refuses bytecode lambdas: `Lambda(keras.activations.relu)` still loads.
    Rebuilding networks written by an LM needs an explicit allowlist of layer
    types.

## Goals

*   **G1 — Run a network inside a program.** A `NeuralNetwork` module turns the
    `int`, `float` and `bool` fields of its input data model, in schema order,
    into a feature vector, runs a Keras network on the NumPy backend, and
    decodes the output into its output data model (a label for classification,
    numeric fields for regression).
*   **G2 — Store the network as a trainable variable.** A `KerasNetwork`
    variable holds the architecture as a serialized Keras config string, the
    weights as a list of `{path, shape, values}` records, and a user-written
    description. A program that contains it saves and loads with the current
    Synalinks loader, and float32 weights survive the round trip bit for bit.
*   **G3 — Reject unsafe or broken networks before they cost anything.** One
    validation function rebuilds a candidate under a fixed layer allowlist and
    checks weight paths, weight shapes, input and output shapes, a NumPy
    forward pass and a parameter limit. An invalid candidate returns a readable
    error and consumes no evaluation.
*   **G4 — Train the network with an LM agent under a host-enforced budget.**
    The `WeightSpaceProgrammer` optimizer gives the agent four host tools:
    `propose` (free), `probe` (free, unlabelled inputs only), `evaluate`
    (costs one unit of `max_evaluations`, training batch only) and `submit`.
    The host enforces the budget. The sandbox never holds labelled data, and
    the agent never sees validation data.
*   **G5 — Report the cost of training.** Each run reports agent turns, code
    executions, evaluations used, invalid proposals, and the LM tokens and cost
    of the optimizer's own LM.
*   **G6 — Test every property above.** Unit tests with mocks and a functional
    `compile()`/`fit()` test with a scripted mocked LM run in CI. A smoke test
    with a real LM runs outside CI when an API key is present.
*   **G7 — Publish a reproducible experiment.** On a synthetic task that no LM
    can know from memory, compare the optimizer at budgets 0, 10 and 25 (3 seeds
    each), an ablation without `probe` at budget 10 (3 seeds), random search at
    equal budget, and backpropagation on the same architecture. The success
    criterion is fixed before the runs, and the LM spend stays within €30.

## Non-Goals

*   **Training with gradients inside Synalinks.** The NumPy backend has no
    autodiff. Backpropagation appears only as an experiment baseline, run with
    Keras on the JAX backend in a separate process.
*   **Editing large pretrained models.** The design targets small networks
    (the experiment uses fewer than 300 parameters). Targeted editing of a
    trained network is possible with the same tools but is not measured.
*   **A Keras-free implementation.** A pure NumPy variable behind an abstract
    interface is left for later. This design keeps every Keras call in one
    internal file so that a second implementation can be added there.
*   **Generalizing the optimizer to other variables.** Using the RLM agent on
    `Instructions` or `PythonScript` variables, and benchmarking it against
    OMEGA, is out of scope.
*   **Input types other than `int`, `float` and `bool`.** No adapter translates
    strings, enums or nested objects into features or labels.
*   **Memory across proposals.** No agent-written text (notes, rationale,
    rewritten descriptions) passes from one proposal to the next, and the agent
    is not told how many evaluations remain. Whether to add a host-generated
    history of attempts is decided after the pilot run.
*   **Changing `disable_keras_backend()`.** The existing keras-tuner stub stays
    as it is. `NeuralNetwork` only detects it and raises a clear error.
*   **Networks replacing existing modules** such as `Decision`, `Generator` or
    `ChainOfThought`.

## Open Questions

*   **`probe` on wide inputs**: a grid over the feature plane is informative
    with two or three features. With wider inputs the agent must choose probe
    points itself, and it is not known whether `probe` still helps. The
    experiment only covers the low-dimensional case.
*   **Statistical power**: three seeds per condition may not separate a real
    10-point gain from run-to-run variance. The report must show per-seed
    results and call an inconclusive outcome inconclusive.
*   **Cost and feasibility**: the €30 estimate is an order of magnitude only.
    It must be checked with one pilot run once an API key (most likely
    OpenRouter) and the exact cheap and strong model pair are chosen.
*   **Pull request timing**: the Detailed Implementation Plan groups the work
    into four pull requests. When each is opened upstream, and whether the
    experiment (PR 4) goes upstream or stays in the hackathon repository, is
    not decided. The loader fix for dict-valued variable fields is a further
    independent pull request outside this design.
*   **Memory across proposals after the pilot**: whether to test a
    host-generated history of attempts (change, parameter count, reward) or
    agent-written notes as an ablation.

## Critical User Journeys (CUJs)

### CUJ 1: Put a small network inside a program

*   **Given**: a user has a small `keras.Model` (for example an MLP with 2
    inputs, 8 hidden units and 2 outputs), an input data model with two `float`
    fields and an output data model with one enum field `label`.
*   **When**: they build `Input(Features) → NeuralNetwork(model=mlp,
    data_model=Label, max_params=1_000, description="...")` and call the
    program on one input.
*   **Then**: the program returns a `Label` whose value is the argmax of the
    network output. The network's architecture, weights and description are
    stored in a `KerasNetwork` variable, and saving and loading the program
    restores the same weights bit for bit.

### CUJ 2: Train the network with the LM agent

*   **Given**: the program from CUJ 1, a reward such as `ExactMatch`, training
    and validation data, and an LM reachable through litellm.
*   **When**: they compile with `WeightSpaceProgrammer(language_model=lm,
    max_evaluations=10)` and call `fit()`.
*   **Then**: for each training step the agent proposes candidate networks,
    scores some of them on the training batch within the budget of 10, and
    submits one. The base optimizer scores the submitted candidate on the
    validation batch and keeps it only if it competes in the population. The
    training logs show the reward and the cost counters.

### CUJ 3: The agent proposes an invalid network

*   **Given**: training is running as in CUJ 2.
*   **When**: the agent proposes a network with a `Lambda` layer, a weight of
    the wrong shape, or more parameters than `max_params`.
*   **Then**: `propose` returns an error message that names the problem. No
    evaluation is consumed, the variable is unchanged, and the agent can fix the
    candidate and propose again.

### CUJ 4: The agent never submits

*   **Given**: training is running as in CUJ 2.
*   **When**: the agent runs out of iterations or fails before calling
    `submit`.
*   **Then**: the optimizer assigns the best evaluated candidate of that
    proposal. If none was evaluated it assigns the last valid proposed
    candidate. If there is none, the variable is left unchanged and the step
    counts as a failed proposal.

### CUJ 5: Reproduce the experiment

*   **Given**: a clone of the repository with locked dependencies and, for the
    LM conditions only, an `OPENROUTER_API_KEY`.
*   **When**: the user runs the commands listed in the experiment's README.
*   **Then**: the baselines run without any key. The LM conditions write their
    results as JSON, and one script turns all results into the table and plots
    used in the report.

## Technical Plan (Architecture)

### Components

The design adds four modules of code and changes three existing files.

```mermaid
flowchart TD
  subgraph neural ["synalinks/src/modules/neural/"]
    nn["NeuralNetwork module + KerasNetwork variable"]
    ka["keras_adapter (the only file that imports Keras)"]
  end
  wsp["WeightSpaceProgrammer optimizer"]
  rlm["RecursiveLanguageModelAgent (existing)"]
  sb["MirageSandbox (existing), KERAS_BACKEND=numpy"]
  base["Optimizer base class (existing)"]
  nn -->|"build_network, predict, records"| ka
  wsp -->|"build_network, predict, activations"| ka
  wsp -->|"subclasses"| base
  wsp -->|"runs one agent per proposal"| rlm
  rlm -->|"run_python_code"| sb
  sb -->|"propose / probe / evaluate (host calls, JSON)"| wsp
```

1.  **`keras_adapter`** (internal). The only place in Synalinks that imports
    Keras, and it imports it lazily, on first use. It owns:
    *   `ALLOWED_LAYERS`: a fixed set of layer class names (for example
        `InputLayer`, `Dense`, `Conv1D`, `Flatten`, `Dropout`,
        `BatchNormalization`, `LayerNormalization`, `Activation`, `ReLU`).
        Anything else, including `Lambda` and `TFSMLayer`, is refused. Layers
        with file-path arguments (`StringLookup` and similar) and the Torch,
        JAX and Flax wrapper layers are not in the set.
    *   `build_network(architecture, weights, input_size, output_size,
        max_params) -> keras.Model`: rebuilds the network with
        `deserialize_keras_object` inside `SafeModeScope(True)`, after
        checking every layer's class against `ALLOWED_LAYERS`. It then checks
        that the set of weight paths equals the network's set of paths, that
        each shape matches, that the input and output sizes match the data
        models, that a forward pass on zeros runs, and that `count_params()`
        is at most `max_params`. Any failure raises `InvalidNetworkError` with
        a sentence that names the field and the problem.
    *   `to_variable(keras_model) -> (architecture, weights)`: canonicalizes a
        user's model by one serialize → deserialize pass, so that weight paths
        no longer depend on how the model was constructed (auto-generated names
        such as `dense_2`, and Sequential prefixes that `from_config` drops),
        then returns the config as a JSON string and the weights as records.
    *   `predict(model, features) -> numpy.ndarray` and
        `activations(model, features) -> dict[str, list]` for `probe`.
    *   Detection of the keras-tuner stub: if `sys.modules["keras"]` is the
        stub installed by `disable_keras_backend()`, it raises an error that
        names that function.
2.  **`KerasNetwork`** (trainable variable). A `Trainable` data model with three
    content fields:
    *   `architecture: str` — the serialized Keras config.
    *   `weights: list[WeightRecord]` — one record per weight, with `path: str`
        (for example `"hidden/kernel"`), `shape: list[int]` and
        `values: list[float]` (row-major, float32 values written as JSON
        numbers).
    *   `description: str` — written by the user when the module is created.
        The agent reads it but cannot change it: the optimizer copies it from
        the current variable into every candidate.

    All three fields are strings or lists, never dicts. The current loader
    (`_flatten_nested_dict` in `synalinks/src/programs/program.py`) recurses into
    dict values and fails with a `KeyError` on any variable with a dict field,
    so this shape lets save and load work without changing the loader. Flat
    records also keep weight paths out of the key-matching that
    `out_mask_json` applies to every candidate.
3.  **`NeuralNetwork`** (module). Follows the structure of `PythonSynthesis`:
    *   At construction it converts the given `keras.Model` with
        `to_variable` and stores the result in a `KerasNetwork` variable named
        `state_<name>`.
    *   At `build` it reads the input schema. Each `int`, `float` or `bool`
        field (in schema order) becomes one feature; any other field type
        raises an error naming the field. It picks an output decoder from the
        output data model: one enum or `Literal` field → classification (the
        output size is the number of allowed values, and the prediction is the
        value at the argmax); only `int`/`float` fields → regression (one
        output per field). Any other output schema raises an error. It then
        validates the stored network with `build_network`.
    *   At `call` it rebuilds the Keras model only when the hash of
        `architecture` changes; when only the weights list changes it reloads
        the weights. Variables are always updated with fresh objects, never
        mutated in place, so a changed list is detected by identity. With
        `training=True` it appends `{inputs, outputs, reward: None}` to
        `current_predictions`, like `PythonSynthesis`, so the base optimizer's
        reward bookkeeping works.
4.  **`WeightSpaceProgrammer`** (optimizer). Subclasses `Optimizer` and
    overrides only `__init__`, `build`, `propose_new_candidates`, `get_config`
    and `from_config`. The base class keeps the rest of the training loop:
    scoring the parent and the child on the validation batch, the candidate
    population, and promotion at the end of each batch and epoch.

Changed existing files:

*   `synalinks/src/__init__.py`: adds
    `os.environ.setdefault("KERAS_BACKEND", "numpy")` as its first statement.
    The issue proposes `synalinks/__init__.py`, but that file is generated by
    `api_gen.py` and marked "DO NOT EDIT"; `synalinks/src/__init__.py` runs
    before any Synalinks code that could import Keras. `setdefault` keeps a
    backend the user chose explicitly.
*   `pyproject.toml`: adds `keras>=3.16.0,<4` to the runtime dependencies.
    The NumPy backend imports `jax` and `scipy` at module load, so these come
    with it. Versions before 3.11.3 carry known safe-mode CVEs.
*   `synalinks/src/metrics/metrics_utils.py`: the language-model discovery
    used by the `Optimizer*` operational metrics also collects the language
    models held by `program.optimizer`. Without this, the agent's token use is
    never counted. This change is independent and can ship as its own pull
    request.

### One proposal, step by step

```mermaid
sequenceDiagram
  participant B as Optimizer.optimize (base)
  participant W as WeightSpaceProgrammer
  participant A as RLM agent (sandbox)
  participant P as Program
  B->>B: predict + reward on training batch
  B->>W: propose_new_candidates(x, y, rewards)
  W->>W: reset proposal state (budget, store, best)
  W->>A: run(task, network, schemas, parent reward)
  loop until submit or max_iterations
    A->>W: propose(network or patch)
    W-->>A: candidate_id, or a readable error (free)
    A->>W: probe(candidate_id, unlabelled inputs)
    W-->>A: outputs and hidden activations (free)
    A->>W: evaluate(candidate_id)
    W->>P: predict_on_batch(x) with candidate swapped in
    W-->>A: mean reward and reward per target class (costs 1)
  end
  A->>W: submit(candidate_id)
  W->>B: candidate assigned to the variable
  B->>B: score child on validation batch, keep or discard
```

1.  **Proposal state.** At the start of `propose_new_candidates` the optimizer
    picks one `KerasNetwork` variable (with the base class's
    `select_variable_name_to_update`, restricted to `KerasNetwork` variables;
    `build` raises if the program has none). It resets a per-proposal state
    object: the training batch `x, y`, an evaluation counter, a candidate store
    keyed by `candidate_id`, the best evaluated candidate and the last valid
    proposed candidate. Only `x, y` from the training batch enter this state.
    The base class never passes validation data to `propose_new_candidates`.
2.  **Agent input.** The agent receives, as JSON: the user's description, the
    current architecture string, the current weight records, the input and
    output field names and types, the parent's mean reward on the training
    batch, and the total evaluation budget. It receives no data rows and no
    per-sample predictions. The prompt sees only a summary of these inputs; the
    full values are bound in the sandbox as `inputs`.
3.  **Host tools.** The RLM agent is built once in `build` with three host
    tools bound into the sandbox, plus the RLM's own `submit`. Each tool reads
    the current proposal state from the optimizer, because the RLM fixes its
    tools at construction. Arguments and results are JSON only.
    *   `propose(architecture=None, weights=[], base=None) -> {candidate_id}` or
        `{error}`. With `base`, the call is a **patch**: the given records
        replace the base candidate's records with the same path, and a missing
        `architecture` means the base's architecture. Without `base`,
        `architecture` and every weight record are required. The host copies
        the user's description into the candidate, runs `build_network`, and
        stores the candidate if it is valid. Free.
    *   `probe(candidate_id, inputs) -> {outputs, activations}` for at most a
        fixed number of input rows chosen by the agent (for example a grid
        over the feature plane). No labels are involved, so it yields no score.
        Free.
    *   `evaluate(candidate_id) -> {reward, reward_by_class}` costs one unit of
        `max_evaluations`. Under an `asyncio.Lock` it keeps references to the
        variable's current content, updates the variable with the candidate,
        runs `program.predict_on_batch(x, training=False)` and
        `program.compute_reward(x, y, y_pred)`, and restores the saved content in
        a `finally` block. `training=False` keeps the evaluation out of
        `current_predictions`. `reward_by_class` is the mean reward grouped by
        the target value in `y` when the target has one enum field; it is
        omitted otherwise. Per-sample predictions are never returned, because
        with binary labels they would reveal the labels. Past the budget it
        returns the error "evaluation budget exhausted" and does not run the
        program. With `max_evaluations=0` every call returns that error.
    *   `submit(result={"candidate_id": ...})` is the RLM's built-in
        termination. The agent's output schema is only `{candidate_id: str}`,
        so an agent that runs out of iterations is never asked to type a whole
        network.
4.  **Choosing the result.** After the agent returns, the optimizer looks up
    the submitted `candidate_id`. If there is none or it is unknown, it falls
    back to the best evaluated candidate, then to the last valid proposed
    candidate. It assigns the chosen candidate with `assign_candidate`. If
    nothing is valid, the variable stays unchanged and the base class records
    a failed proposal without scoring it twice.
5.  **Sandbox.** The optimizer owns one `MirageSandbox` with
    `envs["KERAS_BACKEND"] = "numpy"`. Each snippet runs in a fresh Python
    process, so the agent's instructions tell it to keep weights as NumPy
    arrays and the config as a dict, and to rebuild a Keras model inside each
    snippet that needs one. The sandbox never holds labelled rows, so a forward
    pass inside it cannot produce a score: the only scored feedback is
    `evaluate`. This also enforces the original report's rule against fitting
    weights to data. The instructions also describe function-preserving growth
    (widening a hidden layer by copying units and splitting their outgoing
    weights, as in Net2Net) as a way to add capacity without losing what the
    network already computes. This is a prompt hint only; no helper function is
    provided in the sandbox.
6.  **Cost counters.** The optimizer counts, per run, agent turns and code
    executions (from the agent's trajectory), evaluations used and invalid
    proposals (from the host tools), and reports them with its operational
    metrics. LM tokens and cost come from the `metrics_utils` change above.

### What crosses from one proposal to the next

Only three things: the network itself (architecture and weights, through the
variable and the candidate population), rewards measured by the host, and the
user's description. No text written by the agent is kept: each proposal starts
a fresh agent call, the description is read-only, and `evaluate` does not tell
the agent how many evaluations remain (the total budget is stated once in the
agent's input).

### Risks found while planning

*   **Snippet timeout.** Host-tool time counts against the RLM's 60-second
    timeout for each snippet. An `evaluate` that runs the whole program on a
    training batch must fit in that time. For networks under the experiment's
    size this is expected to be small, but it is not measured yet.
*   **Keras stub in tests.** A test that calls `disable_keras_backend()` before
    real Keras is imported leaves the stub in `sys.modules` for the rest of
    the pytest process. Tests of the new code must import real Keras first, or
    run in a separate process.
*   **Storage size.** A saved program stores the network once per candidate in
    the population and in `history`, at about 15 bytes of JSON per parameter.
    `max_params` bounds this.
*   **Apple-silicon microVM sandbox.** Keras is importable in the sandbox on
    Linux and on macOS Seatbelt when it is installed on the host. The
    Apple-silicon microVM guest has a fixed wheel list without Keras, so the
    agent cannot import Keras there until those wheels are added. The agent can
    still work with NumPy alone, but this limitation must be documented.

## Alternatives Considered

### Alternative A: Store architecture and weights as dicts and fix the loader first

*   **Pros**: the natural JSON shape (`architecture` as an object, `weights`
    keyed by path); no string encoding.
*   **Cons**: the program loader fails with a `KeyError` on any variable with a
    dict field. The feature would depend on a change to core loading code
    (`program.py`), used by `Program.load`, `load_variables`,
    `ProgramCheckpoint` and `BackupAndRestore`. Weights keyed by layer name
    could also be stripped by `out_mask_json`, which drops keys such as
    `predictions` or `history` at any depth.
*   **Reason for Rejection**: Rejected by author: the feature must not depend on
    a change to core loading. The loader fix is still worth making and is
    planned as a separate, independent pull request.

### Alternative B: Store weights as one JSON string

*   **Pros**: works with today's loader; one field.
*   **Cons**: the agent and the schema see an opaque blob. Paths and shapes are
    no longer visible, and a patch must rewrite the whole string.
*   **Reason for Rejection**: Rejected by author: records with `path`, `shape`
    and `values` keep the same loader compatibility while making patches and
    per-path validation possible.

### Alternative C: Keras as an optional extra with a lazy import

*   **Pros**: users who never use neural networks do not install Keras, JAX
    and SciPy (jaxlib alone is about 430 MB).
*   **Cons**: diverges from the settled decision in the proposal; adds an
    install path to document and test.
*   **Reason for Rejection**: Keras as a hard dependency is listed as a settled
    decision in [SynaLinks/synalinks#390](https://github.com/SynaLinks/synalinks/issues/390).
    The design keeps every Keras import in `keras_adapter`, and Keras is
    imported lazily anyway, so moving to an optional extra later only changes
    `pyproject.toml` and one import guard.

### Alternative D: Separate modules for classification and regression

*   **Pros**: each module has a narrower purpose.
*   **Cons**: two interfaces with the same constructor, validation, caching and
    variable; every fix is made twice.
*   **Reason for Rejection**: Rejected by author: one `NeuralNetwork` module with
    an internal decoder chosen from the output data model. A new output kind is
    a new decoder, and the module's interface does not change.

### Alternative E: Count forward passes inside the sandbox

*   **Pros**: keeps Keras and the data in the sandbox, closer to the issue's
    wording.
*   **Cons**: cannot be enforced. The agent can rewrite a forward pass of a
    small MLP in a few lines of NumPy, which no counter sees.
*   **Reason for Rejection**: Rejected by author: the only guarantee that does not
    depend on the agent's cooperation is to keep labelled data out of the
    sandbox.

### Alternative F: Keep labelled data in the sandbox and report "search allowed"

*   **Pros**: simplest to build; gives the agent the most information.
*   **Cons**: `max_evaluations` measures nothing, and the experiment cannot
    answer the critique that gains come from search.
*   **Reason for Rejection**: Rejected by author: the budget comparison is the
    experiment's main question.

### Alternative G: Return per-sample predictions from `evaluate`

*   **Pros**: tells the agent exactly which rows fail.
*   **Cons**: with binary labels, per-sample correctness reveals every label,
    which turns one evaluation into a copy of the training data.
*   **Reason for Rejection**: Rejected by author: `evaluate` returns the mean
    reward and the mean reward per target class only.

### Alternative H: Make the agent's output schema the `KerasNetwork` itself

*   **Pros**: the submitted value is the candidate; no candidate store.
*   **Cons**: when the agent runs out of iterations, the RLM asks the LM to
    format its trajectory into the output schema, which here means typing the
    whole network as JSON. Every submission is also validated against that
    large schema.
*   **Reason for Rejection**: Rejected by author: candidates live host-side behind
    `propose`, and the output schema is only `{candidate_id}`.

### Alternative I: Build a new agent per proposal, or subclass the RLM to add per-call tools

*   **Pros**: per-proposal state is held by the agent itself; no shared state
    object on the optimizer.
*   **Cons**: a new agent per proposal rebuilds prompts and discards the
    agent's configuration each time. Per-call tools need the private
    `_build_extra_call_tools` method of the RLM, and those tools are not listed
    in the agent's prompt.
*   **Reason for Rejection**: Rejected by author: one agent built in `build`,
    with stable tools that read the proposal state from the optimizer.

### Alternative J: Memory across proposals and a remaining-budget hint

*   **Pros**: an agent-written notebook (for example in `description`) and a
    countdown of remaining evaluations could help the agent plan.
*   **Cons**: text written by the agent and fed back into later calls can carry
    a wrong hypothesis forward and amplify it, and it makes it unclear whether
    a gain comes from reading weights or from a chain of notes.
*   **Reason for Rejection**: Rejected by author: no agent-written text crosses
    proposals and the description is read-only. A host-generated history of
    attempts may be tested after the pilot run.

### Alternative K: Rely on Keras safe mode alone

*   **Pros**: no allowlist to maintain.
*   **Cons**: `Model.from_config` has no `safe_mode` argument; a process-wide
    `enable_unsafe_deserialization()` overrides an explicit `safe_mode=True`;
    and safe mode only refuses bytecode lambdas, so
    `Lambda(keras.activations.relu)` still loads.
*   **Reason for Rejection**: Rejected by author: rebuild under
    `SafeModeScope(True)` and check every layer against `ALLOWED_LAYERS`.

### Alternative L: Experiment on iris or on an RL policy

*   **Pros**: iris is familiar to readers; an RL policy (for example CartPole)
    is closer to the original report's strongest result.
*   **Cons**: an LM has likely memorized iris, which is the critique's main
    objection. An RL policy needs a simulation dependency and costs more per
    evaluation, which does not fit a €30 budget with 3 seeds.
*   **Reason for Rejection**: Rejected by author: the main task is a synthetic
    dataset with unnamed features. Iris with named versus anonymized features
    stays an optional second task if time and budget remain.

### Alternative M: OMEGA as the search baseline

*   **Pros**: compares against an existing Synalinks optimizer.
*   **Cons**: OMEGA's default novelty ranking embeds every string leaf of a
    candidate, which here means every weight; it needs an LM, so it costs
    budget; and it generates whole variables as structured output.
*   **Reason for Rejection**: Rejected by author: random search on the weights at
    the same evaluation budget isolates the effect of the LM's reasoning at no
    LM cost.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security**: networks written by an LM are untrusted input. They are
    rebuilt only under `SafeModeScope(True)` and only from layers in
    `ALLOWED_LAYERS`. The agent's code runs in `MirageSandbox` with network
    access cut, as for every RLM agent. Host tools accept and return JSON only.
*   **Install size**: making Keras a runtime dependency also installs JAX and
    SciPy for every Synalinks user (jaxlib is about 430 MB). This is accepted
    because the proposal settles Keras as a hard dependency.
*   **Python versions**: CI runs Python 3.12, 3.13 and 3.14 on Linux and
    macOS. Wheels for `jaxlib` on Python 3.14, and on the macOS x86_64 runner if
    one is used, must be confirmed before the dependency is added; if a wheel
    is missing, the pull request must say which combination fails.
*   **Latency**: each `evaluate` runs the program on the training batch inside
    one 60-second snippet. Networks are capped by `max_params`, and the
    experiment uses fewer than 300 parameters and 200 training rows.
*   **Cost**: LM spend for the full experiment must stay within €30; one pilot
    run measures the real cost before the full set of runs.
*   **Rollout**: the change is additive. No existing public API changes
    behaviour. The only effect on existing users is the new dependency and
    the `KERAS_BACKEND` default, which `setdefault` applies only when the user
    has not set it.

--------------------------------------------------------------------------------

### Additional Resources

*   Proposal: [SynaLinks/synalinks#390](https://github.com/SynaLinks/synalinks/issues/390)
*   Hackathon subject: <https://synalinks.com/en/hackathon/subject>
*   Original report: "Sparks of Weight-Space Programming" (rikiyat.github.io,
    2 November 2026) and its logs: <https://github.com/RikiyaT/lm_understand-logs>
*   Critique: <https://arxiv.org/abs/2611.08070>; follow-ups:
    <https://arxiv.org/abs/2611.12066>, <https://arxiv.org/abs/2611.13758>,
    <https://arxiv.org/abs/2611.11604>
*   Closest existing module: `synalinks/src/modules/synthesis/python_synthesis.py`
*   Optimizer loop: `synalinks/src/optimizers/optimizer.py` (`optimize`,
    lines 588–707)

### Future Improvements

*   **Keras-free implementation**: a pure NumPy adapter next to
    `keras_adapter`, at which point the two would share a real interface.
*   **Fix the loader for dict-valued fields**: lets future variables use nested
    JSON. Independent of this design.
*   **Keras in the Apple-silicon microVM sandbox**: add Keras and its
    dependencies to the guest wheel list.
*   **Memory across proposals**: a host-generated history of attempts, tested
    as an ablation after the pilot run.
*   **Optional extra**: move Keras, JAX and SciPy to `synalinks[keras]` if the
    install size becomes a problem; only `pyproject.toml` and the adapter's
    import guard would change.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Files are grouped by pull request in the order they can land. Each group
passes its own tests. Pull requests 1 and 2 are independent of each other and
of the rest.

### Target Files to Create/Modify

#### PR 1 — Count the optimizer's language models in operational metrics

##### 1. `synalinks/src/metrics/metrics_utils.py` (Modify)

*   **Type / Scope**: Python library.
*   **Proposed Changes**: `model_holders(program)` also walks
    `program.optimizer` when it is set: for every module the optimizer tracks
    (`optimizer._modules`, filled by its existing `Tracker`), it extends the
    holder list with `module._flatten_modules(include_self=True,
    recursive=True)`, each holder at most once. The docstring states that an
    optimizer's own models (for example the RLM agent of
    `WeightSpaceProgrammer`) are counted.

##### 2. `synalinks/src/metrics/metrics_utils_test.py` (Create)

*   **Type / Scope**: unit test.
*   **Proposed Changes**: a program compiled with an optimizer that holds a
    module with a language model returns that module in `model_holders`; a
    program without an optimizer returns the same list as before; a module
    shared by the program and the optimizer appears once.

#### PR 2 — Keras adapter, `KerasNetwork` and `NeuralNetwork`

##### 3. `pyproject.toml` (Modify)

*   **Type / Scope**: build configuration.
*   **Proposed Changes**: add `"keras>=3.16.0,<4"` to `[project]
    dependencies`, with a comment that the NumPy backend imports JAX and SciPy
    and that versions before 3.11.3 have safe-mode CVEs.

##### 4. `uv.lock` (Modify)

*   **Type / Scope**: lock file, regenerated with `uv lock`.
*   **Proposed Changes**: Keras moves from a dev-only transitive dependency to a
    runtime dependency at 3.16.x or later; JAX, jaxlib and SciPy are locked.

##### 5. `synalinks/src/__init__.py` (Modify)

*   **Type / Scope**: package initialization.
*   **Proposed Changes**: first statements: `import os` and
    `os.environ.setdefault("KERAS_BACKEND", "numpy")`, with a comment that
    Keras reads the variable once at its first import and that
    `synalinks/__init__.py` is generated.

##### 6. `synalinks/src/modules/neural/__init__.py` (Create)

*   **Type / Scope**: package.
*   **Proposed Changes**: imports `NeuralNetwork` and `KerasNetwork` from
    `neural_network`.

##### 7. `synalinks/src/modules/neural/keras_adapter.py` (Create)

*   **Type / Scope**: internal Python module; the only Synalinks file that
    imports Keras.
*   **Proposed Changes**:
    *   `class InvalidNetworkError(ValueError)`.
    *   `ALLOWED_LAYERS: frozenset[str]` = `InputLayer`, `Dense`, `Conv1D`,
        `MaxPooling1D`, `AveragePooling1D`, `GlobalAveragePooling1D`,
        `Flatten`, `Reshape`, `Dropout`, `BatchNormalization`,
        `LayerNormalization`, `Activation`, `ReLU`, `LeakyReLU`, `Softmax`,
        plus the container classes `Functional`, `Sequential` and `Model`.
    *   `_keras()`: imports Keras on first call and caches the module. Raises
        `InvalidNetworkError` naming `disable_keras_backend()` when
        `sys.modules["keras"]` is the stub (detected by the marker attribute
        the stub sets, or by the missing `keras.Model`).
    *   `to_variable(model) -> tuple[str, list[dict]]`: serialize the model
        with `serialize_keras_object`, deserialize it once under
        `SafeModeScope(True)`, read `variable.path`, shape and float32 values
        of every weight from the rebuilt model, return
        `(json.dumps(config), records)` where each record is
        `{"path", "shape", "values"}` with `values` flattened row-major.
    *   `build_network(architecture, weights, input_size, output_size,
        max_params) -> keras.Model`, checks in this order, each failing with
        one sentence:
        1.  `architecture` parses as JSON;
        2.  every `class_name` found while walking the config is in
            `ALLOWED_LAYERS`;
        3.  `deserialize_keras_object(config)` under `SafeModeScope(True)`
            succeeds;
        4.  the set of record paths equals the set of the model's weight
            paths (name the missing and the extra paths);
        5.  each record's `shape` equals the model weight's shape, and
            `len(values)` equals the product of the shape;
        6.  the model's input size equals `input_size` and its output size
            equals `output_size`;
        7.  `count_params()` is at most `max_params`;
        8.  after assigning the weights, a forward pass on one row of zeros
            returns finite numbers.
    *   `set_weights(model, weights)`: assigns records by path (used when only
        the weights change).
    *   `predict(model, features: numpy.ndarray) -> numpy.ndarray`: runs the
        model and converts the result with `keras.ops.convert_to_numpy`.
    *   `activations(model, features) -> dict[str, list]`: output of every
        layer for the given rows, built with a functional sub-model over the
        layer outputs; values rounded to 4 decimals to keep results small.

##### 8. `synalinks/src/modules/neural/neural_network.py` (Create)

*   **Type / Scope**: Python library module.
*   **Proposed Changes**:
    *   `class WeightRecord(DataModel)`: `path: str`, `shape: list[int]`,
        `values: list[float]`.
    *   `class KerasNetwork(Trainable)`: `architecture: str`,
        `weights: list[WeightRecord]`, `description: str`. The docstring
        explains each field to the LM.
    *   `@synalinks_export(["synalinks.modules.NeuralNetwork",
        "synalinks.NeuralNetwork"])` `class NeuralNetwork(Module)` with
        `__init__(self, *, model=None, architecture=None, weights=None,
        data_model=None, schema=None, max_params=10_000, description="",
        name=None, trainable=True)`. Exactly one of `model` or
        (`architecture`, `weights`) is required; a `model` is converted with
        `to_variable`. Creates `self.state = self.add_variable(initializer=
        KerasNetwork(...).get_json(), data_model=KerasNetwork,
        name="state_" + self.name)`.
    *   `build(inputs)`: computes the feature field list from the input
        schema (`int`, `float`, `bool` only, in schema order; any other type
        raises `ValueError` naming the field); picks the decoder from the
        output schema (one enum or `Literal` field → classification; only
        `int`/`float` fields → regression; otherwise `ValueError`); calls
        `build_network` once to validate the stored network.
    *   `call(inputs, training=False)`: converts the input JSON to a
        `(1, n)` float32 array; rebuilds the Keras model when
        `hash(architecture)` differs from the cached hash, otherwise calls
        `set_weights` when the `weights` list object differs from the cached
        one; runs `predict`; decodes; returns
        `JsonDataModel(json=..., schema=self.schema, name=self.name)`. With
        `training=True` appends `{"inputs", "outputs", "reward": None}` to
        `current_predictions`, as `PythonSynthesis` does.
    *   `compute_output_spec`: `SymbolicDataModel(schema=self.schema)`.
    *   `get_config` / `from_config`: architecture, weights, schema,
        `max_params`, description, name, trainable.

##### 9. `synalinks/src/modules/__init__.py` (Modify)

*   **Type / Scope**: package exports.
*   **Proposed Changes**: import `NeuralNetwork` from
    `synalinks.src.modules.neural`.

##### 10. `synalinks/src/modules/neural/keras_adapter_test.py` (Create)

*   **Type / Scope**: unit tests.
*   **Proposed Changes**: valid MLP → model; `Lambda` and `TFSMLayer` configs →
    `InvalidNetworkError` naming the layer; non-JSON architecture → error;
    missing path and extra path → error naming both; wrong shape → error;
    `len(values)` mismatch → error; input or output size mismatch → error;
    over `max_params` → error; non-finite forward pass → error;
    `to_variable` gives the same paths for a Sequential built with `Input`
    and for the same model rebuilt from config; records → model → records is
    bit-exact for float32; stub detection, run in a subprocess so the stub
    does not leak into other tests.

##### 11. `synalinks/src/modules/neural/neural_network_test.py` (Create)

*   **Type / Scope**: unit tests.
*   **Proposed Changes**: functional program build and call (CUJ 1);
    `int`/`float`/`bool` fields → feature order; unsupported input field →
    `ValueError` at build; classification decoder returns the argmax label;
    regression decoder returns one value per field; weights-only change does
    not rebuild (spy on the adapter), architecture change does; program
    `save`/`load` round trip restores identical records; `get_config` /
    `from_config` round trip; `training=True` appends one prediction.

##### 12. `docs/Synalinks API/Modules API/Neural Modules/index.md` and `docs/Synalinks API/Modules API/Neural Modules/NeuralNetwork module.md` (Create)

*   **Type / Scope**: documentation.
*   **Proposed Changes**: section index and the mkdocstrings page for
    `synalinks.NeuralNetwork`, following the existing Synthesis Modules pages.

##### 13. `mkdocs.yml` (Modify)

*   **Type / Scope**: documentation navigation.
*   **Proposed Changes**: add the Neural Modules section under Modules API (PR
    2) and the `WeightSpaceProgrammer` page under Optimizers API (PR 3).

##### 14. `synalinks/api/**` and `synalinks/__init__.py` (Regenerate)

*   **Type / Scope**: generated public API.
*   **Proposed Changes**: run `./shell/api_gen.sh` after adding the exports in
    PR 2 and PR 3. Never edited by hand.

#### PR 3 — `WeightSpaceProgrammer`

##### 15. `synalinks/src/optimizers/weight_space_programmer.py` (Create)

*   **Type / Scope**: Python library module.
*   **Proposed Changes**:
    *   `class AgentInputs(DataModel)`: `description`, `architecture`,
        `weights`, `input_fields`, `output_fields`, `parent_reward`,
        `max_evaluations`.
    *   `class AgentOutput(DataModel)`: `candidate_id: str`.
    *   `class _ProposalState`: `x`, `y`, `variable`, `evaluations_used`,
        `candidates: dict[str, dict]`, `best_evaluated: (id, reward) | None`,
        `last_valid: str | None`, `lock: asyncio.Lock`; created fresh at the
        start of every proposal.
    *   `@synalinks_export(["synalinks.WeightSpaceProgrammer",
        "synalinks.optimizers.WeightSpaceProgrammer"])`
        `class WeightSpaceProgrammer(Optimizer)` with `__init__(self, *,
        language_model, sub_language_model=None, max_evaluations=10,
        max_iterations=30, max_probe_rows=256, sandbox=None, name=None,
        description=None, **kwargs)` passing `kwargs` to `Optimizer`.
        `max_evaluations` and `max_iterations` must be non-negative integers.
    *   `build(trainable_variables)`: raises `ValueError` if none of the
        variables has the `KerasNetwork` schema; creates the sandbox if none
        was given (`MirageSandbox` with `envs["KERAS_BACKEND"] = "numpy"`);
        creates one `RecursiveLanguageModelAgent(data_model=AgentOutput,
        language_model=..., sub_language_model=..., tools=[propose, probe,
        evaluate], instructions=..., max_iterations=..., sandbox=...)`; sets
        `self.built = True`.
    *   Agent instructions: the task (write weights for the network that
        maximize the reward), the tool contracts, the budget rules, that each
        snippet is a fresh process (keep weights as NumPy arrays and rebuild
        Keras models per snippet), the Net2Net growth hint, and that
        `submit(result={"candidate_id": ...})` ends the proposal.
    *   Host tools, each an `async def` wrapped in `Tool`, reading
        `self._proposal`:
        *   `propose(architecture: str = "", weights: list = [], base: str =
            "") -> dict`: builds the full candidate (patch on `base` when
            given), copies `description` from the variable, calls
            `build_network`; returns `{"candidate_id"}` or `{"error"}`; counts
            invalid proposals.
        *   `probe(candidate_id: str, inputs: list) -> dict`: rejects more than
            `max_probe_rows` rows or rows of the wrong width; returns
            `{"outputs", "activations"}` from the adapter.
        *   `evaluate(candidate_id: str) -> dict`: budget check first; then
            under the lock, save references to the variable's content fields,
            `variable.update(candidate)`, `predict_on_batch(x,
            training=False)`, `compute_reward(x, y, y_pred)`, restore in
            `finally`; updates `best_evaluated`; returns `{"reward",
            "reward_by_class"}`.
    *   `propose_new_candidates(step, trainable_variables, x, y, y_pred,
        rewards, training)`: select a `KerasNetwork` variable with
        `select_variable_name_to_update`; create `_ProposalState`; build
        `AgentInputs` with the parent's mean training reward; run the agent;
        resolve the candidate (submitted id → best evaluated → last valid);
        `assign_candidate(variable, JsonDataModel(json=..., schema=...))` or
        warn and leave the variable unchanged; update the cost counters.
    *   Cost counters: `agent_turns`, `code_executions`, `evaluations_used`,
        `invalid_proposals`, exposed through the optimizer's metrics. They are
        run state, not configuration, so `get_config` does not include them.
    *   `get_config` / `from_config`: language models via `serialization_lib`
        (as `EvolutionaryOptimizer` does), `max_evaluations`,
        `max_iterations`, `max_probe_rows`, base kwargs.

##### 16. `synalinks/src/optimizers/__init__.py` (Modify)

*   **Type / Scope**: optimizer registry.
*   **Proposed Changes**: import `WeightSpaceProgrammer` and add it to
    `ALL_OBJECTS`.

##### 17. `synalinks/src/optimizers/weight_space_programmer_test.py` (Create)

*   **Type / Scope**: unit and functional tests with a scripted mocked LM.
*   **Proposed Changes**:
    *   Helper `scripted_agent(snippets: list[str])` in the test file: turns
        a list of Python snippets into the `side_effect` list of
        `litellm.acompletion` responses (one `run_python_code` tool call per
        snippet), following `rlm_agent_test.py`. Snippets call only the host
        tools and `submit`, never `import keras`, so they also pass on the
        Apple-silicon microVM.
    *   Unit: evaluation number `max_evaluations + 1` returns the budget
        error without running the program; `max_evaluations=0` rejects every
        `evaluate`; an invalid candidate leaves `evaluations_used` at 0;
        the variable is restored when `predict_on_batch` raises inside
        `evaluate`; `evaluate` runs on the training `x` only (assert on the
        mocked `predict_on_batch` arguments); the agent inputs contain no data
        rows and no labels; a patch replaces only the given paths;
        `probe` leaves `evaluations_used` unchanged and returns no reward;
        `propose` ignores a changed description; fallback chain (no submit →
        best evaluated → last valid → unchanged); counters; `get_config` /
        `from_config` round trip; `build` raises without a `KerasNetwork`
        variable.
    *   Functional: CUJ 2 on XOR data with `compile()` → `fit()` and a
        scripted agent (`propose` a hand-written XOR network → `evaluate` →
        `submit`): the variable changed, the candidate population grew, the
        reward and cost metrics are present. A second run whose script never
        calls `submit` checks CUJ 4.

##### 18. `docs/Synalinks API/Optimizers API/WeightSpaceProgrammer.md` (Create)

*   **Type / Scope**: documentation.
*   **Proposed Changes**: mkdocstrings page for
    `synalinks.WeightSpaceProgrammer`, plus a short note on the
    Apple-silicon microVM limitation.

#### PR 4 (or the hackathon repository only) — Experiment

##### 19. `examples/weight_space_programming/README.md` (Create)

*   **Type / Scope**: experiment report.
*   **Proposed Changes**: approach, the pre-registered success criterion
    (budget 25 beats budget 0 by at least 10 test-accuracy points, mean over
    3 seeds, and beats random search at equal budget), results table, plots,
    per-seed results, cost per run, how the LM was used, the exact model ids,
    and the commands to rerun every condition.

##### 20. `examples/weight_space_programming/task.py` (Create)

*   **Type / Scope**: experiment code shared by every script.
*   **Proposed Changes**: seeded generator for two noisy concentric rings
    with two unnamed features `x0`, `x1` and labels `"a"`/`"b"`; splits of 200
    train, 200 validation and 1,000 test rows; the data models; the starting
    network (MLP 2 → 8 → 2, Keras default initialization with the run's seed,
    under 300 parameters); the program and reward (`ExactMatch`); the
    training settings (batch size 40, 1 epoch, so 5 proposals per run).

##### 21. `examples/weight_space_programming/run_rlm.py` (Create)

*   **Type / Scope**: experiment script.
*   **Proposed Changes**: arguments `--budget {0,10,25}`, `--seed`,
    `--no-probe`, `--model`; trains with `WeightSpaceProgrammer`; writes
    `results/rlm_b<budget>_s<seed>[_noprobe].json` with test accuracy, cost
    counters, tokens, cost, wall time and the model id. Reads
    `OPENROUTER_API_KEY` from the environment.

##### 22. `examples/weight_space_programming/run_random_search.py` (Create)

*   **Type / Scope**: experiment script and baseline optimizer.
*   **Proposed Changes**: a small `Optimizer` subclass defined in this file
    whose `propose_new_candidates` samples `budget` Gaussian perturbations of
    the current weights, evaluates each on the training batch, and assigns the
    best; same splits, proposals and budgets as the LM runs; writes
    `results/random_b<budget>_s<seed>.json`.

##### 23. `examples/weight_space_programming/run_backprop.py` (Create)

*   **Type / Scope**: experiment script, separate process.
*   **Proposed Changes**: sets `KERAS_BACKEND=jax` before importing Keras;
    trains the same architecture with Adam on the same training rows for
    learning rates 1e-3, 3e-3 and 1e-2, picks the one with the best
    validation accuracy, and writes `results/backprop_s<seed>.json`.

##### 24. `examples/weight_space_programming/report.py` (Create)

*   **Type / Scope**: experiment script.
*   **Proposed Changes**: reads every `results/*.json`, writes
    `results/summary.md` (mean ± standard deviation and per-seed values) and
    `results/*.png` plots with matplotlib.

##### 25. `examples/weight_space_programming/results/` (Create)

*   **Type / Scope**: committed experiment outputs.
*   **Proposed Changes**: the JSON files, `summary.md` and plots produced by the
    runs above.

##### 26. `examples/weight_space_programming/smoke_test.py` (Create)

*   **Type / Scope**: smoke test with a real LM.
*   **Proposed Changes**: decorated with
    `@pytest.mark.skipif(not os.getenv("OPENROUTER_API_KEY"), ...)`; runs one
    short `run_rlm` training (budget 10, 1 proposal) with the cheap model and
    asserts that it completes and that test accuracy is above 0.5.

### Verification Plan

*   **Local environment**: a Linux container from the official Python image
    with the repository mounted, because `uv sync` fails on the Intel Mac
    (lancedb has no macOS x86_64 wheel).
*   **Unit and functional tests**: `uv run pytest synalinks/src/metrics
    synalinks/src/modules/neural synalinks/src/optimizers -v`, then the full
    `./shell/test.sh` before each pull request.
*   **Warnings**: pytest turns unexpected warnings into errors
    (`filterwarnings = "error"`); any warning Keras emits during the new tests
    must be fixed or filtered explicitly in the test, not globally.
*   **Static analysis and formatting**: `./shell/lint.sh` and
    `./shell/format.sh`.
*   **Public API**: `./shell/api_gen.sh` leaves no diff after the generated
    files are committed.
*   **Documentation**: `./shell/doc.sh` builds with the new pages.
*   **CI**: the fork's GitHub Actions run on every pull request before it is
    opened upstream; the Python 3.14 jobs confirm that JAX installs.
*   **Smoke test**: `OPENROUTER_API_KEY=... uv run pytest
    examples/weight_space_programming/smoke_test.py -v`.
*   **Experiment**: one pilot run (`run_rlm.py --budget 10 --seed 0`) to
    measure cost; then the 12 LM runs, the random-search and backprop
    baselines, and `report.py`.

--------------------------------------------------------------------------------

*Drafted with EGM*
