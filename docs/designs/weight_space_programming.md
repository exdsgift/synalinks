# Weight-Space Programming in Synalinks

*   **Author:** Gabriele Durante
*   **Status:** Reviewed on 2026-12-06
*   **Date:** 2026-12-06

--------------------------------------------------------------------------------

## Overview

This design adds weight-space programming to Synalinks. In weight-space
programming, a language model (LM) reads the raw weights of a small neural
network and writes new weights, and possibly a new architecture, from a
plain-language goal. No gradients are computed. The design adds three
public components, plus an internal Keras adapter that all three use:

1.  A `NeuralNetwork` module that runs a small Keras network inside a
    Synalinks program. It only runs inference.
2.  A `KerasNetwork` trainable variable that stores the network as JSON: its
    architecture, its named weights and a task description written by the user.
3.  A `WeightSpaceProgrammer` optimizer. For each proposal (one training step)
    it runs a Recursive Language Model (RLM) agent that writes and runs Python
    against the network in a sandbox, asks the host to score candidates within
    a fixed evaluation budget, and submits one candidate.

The design also covers the tests for these components and a reproducible
experiment that measures whether the evaluation budget raises test accuracy.
The work answers issue
[SynaLinks/synalinks#390](https://github.com/SynaLinks/synalinks/issues/390)
and is built for the Synalinks Weight Space Programming Hackathon.

For readers new to Synalinks: a *program* chains *modules*, as a Keras model
chains layers. A module keeps its learnable state in *trainable variables*,
which are JSON data models. During `fit()`, an *optimizer* proposes new values
for those variables and keeps the ones that earn the best rewards.

## The Problem

Every trainable variable in Synalinks today holds text: instructions, few-shot
examples or Python scripts. Optimizers such as OMEGA improve a program by
having an LM rewrite that text. Synalinks has no variable that holds numbers
and a network structure, so it cannot train even a small neural network, and
it cannot compare LM-driven training with backpropagation on the same task.

The original report ("Sparks of Weight-Space Programming", a blog post of
2 November 2026) presents early evidence that a general-purpose LM can read
and write network weights. Its budgeted result is a 9x9 Go policy written from
scratch: the LM wrote Python in a sandbox without network access, and forward
passes were counted against a host-side budget of 0, 10, 25 or 50 per run.
Other results, such as repairing a failing Kinetix policy and writing MinAtar
policies from zero, used no tools and a single reply. A critique published as
an arXiv preprint ([arXiv 2611.08070](https://arxiv.org/abs/2611.08070))
argues that much of the LM's "reading" of weights comes from memorized dataset
priors, and that editing gains may come from search rather than understanding.
This design must therefore measure the effect of the evaluation budget on a
task generated for this experiment, whose description names neither the
features nor the rule.

This fits Synalinks' scope: learning without gradients, with an LM as the
optimizer, judged by rewards and metrics. Issue #390 makes the network a
trainable variable like any other, so the existing training loop
(`compile()`, `fit()`, candidate populations, validation-based selection,
saving and loading) applies to it unchanged.

Two facts found while preparing this design shape the solution:

*   **Labelled data in the sandbox voids the budget.** If the sandbox holds
    Keras and labelled training rows, the agent can run as many scored forward
    passes as it likes outside the count, and the budget no longer bounds the
    scored feedback the agent receives.
*   **Keras safe mode only refuses bytecode lambdas.**
    `keras.Model.from_config` has no `safe_mode` argument, and
    `Lambda(keras.activations.relu)` still loads under safe mode. Rebuilding
    networks written by an LM needs explicit allowlists.

## Goals

*   **G1 — Run a network inside a program.** A `NeuralNetwork` module turns the
    `int`, `float` and `bool` fields of its input data model, in schema order,
    into a feature vector, runs a Keras network for inference, and decodes the
    output into its output data model (a label for classification, numeric
    fields for regression).
*   **G2 — Store the network as a trainable variable.** A `KerasNetwork`
    variable holds the architecture as a serialized Keras config string, the
    weights as a list of `{path, shape, values}` records, and a user-written
    description. A program that contains it saves and loads with the current
    Synalinks loader, and float32 weights survive the round trip bit for bit.
*   **G3 — Reject unsafe or broken networks before they consume an evaluation
    or build a Keras object.** One validation function checks the config against
    fixed allowlists and computes the parameter count from the config before
    building anything. It then rebuilds the candidate and checks weight paths,
    weight shapes, input and output sizes and a forward pass. An invalid
    candidate returns an error that names the field and the problem, and
    consumes no evaluation.
*   **G4 — Train the network with an LM agent under a host-enforced budget.**
    The `WeightSpaceProgrammer` optimizer gives the agent two host tools,
    `propose` (free) and `evaluate` (costs one unit of `max_evaluations`,
    training batch only), plus the RLM's built-in `submit`. `max_evaluations`
    is a per-proposal budget: it resets at every training step. The sandbox
    never holds labelled data, so the agent can run the network there on
    inputs it chooses but gets no score from it. The agent never sees
    validation data.
*   **G5 — Report the cost of training.** The training logs show, per run,
    `agent_turns`, `code_executions`, `evaluations_used`,
    `rejected_candidates` and `failed_proposals`. The existing `Optimizer*`
    operational metrics count the tokens and cost of the optimizer's LM.
*   **G6 — Test G1 to G5.** Unit tests with mocks and a functional
    `compile()`/`fit()` test with a scripted mocked LM run in CI. The
    experiment's pilot run, with a real LM, is the smoke test outside CI.
*   **G7 — Publish a reproducible experiment.** On a synthetic task generated
    for this experiment, whose description names neither the features nor the
    rule, compare the optimizer at budgets 0 and 25 (3 seeds each), random
    search with 25 evaluations (3 seeds), and backpropagation on the same
    architecture. Each run is one proposal, so the per-proposal budget is also
    the per-run budget, as in the original report, and budget 0 is a zero-shot
    write. Budget 10 (3 seeds) is added after the pilot run only if the cost
    cap allows. The description given to the agent is fixed before the runs
    and published with the results. The success criterion is fixed in this
    design before the runs: the mean test accuracy of budget 25 over 3 seeds
    is at least 10 points above that of budget 0, and above that of random
    search with the same number of evaluations. Any other outcome is reported
    as negative or inconclusive, with per-seed results. LM spend is capped at
    €30, checked before each run.

## Non-Goals

*   **Training with gradients inside Synalinks.** The NumPy backend has no
    autodiff. Backpropagation appears only as an experiment baseline, run with
    Keras on the JAX backend in a separate process.
*   **Editing large pretrained models.** The design targets small networks
    (the experiment starts from 42 parameters and caps candidates at 1,000).
    The tools accept a trained
    network as the starting point, but editing one is not measured.
*   **A Keras-free implementation.** See Future Improvements.
*   **Generalizing the optimizer to other variables.** Using the RLM agent on
    `Instructions` or `PythonScript` variables, and benchmarking it against
    OMEGA, is out of scope.
*   **Mixed programs.** Programs that combine a `NeuralNetwork` with other
    trainable variables or with LM modules are not a target. The optimizer only
    updates `KerasNetwork` variables, and the inference cost of LM modules
    during `evaluate` is counted as inference, not against the budget.
*   **Input types other than `int`, `float` and `bool`.** No adapter translates
    strings, enums or nested objects into features or labels.
*   **Memory across proposals.** The rule is stated once, in
    [What crosses from one proposal to the next](#what-crosses-from-one-proposal-to-the-next).
*   **Changing `disable_keras_backend()`.** This existing helper replaces
    `sys.modules["keras"]` with a stub for the keras-tuner integration. It stays
    as it is. `NeuralNetwork` detects the stub and raises an error that names
    `disable_keras_backend()`.
*   **Networks replacing existing modules** such as `Decision`, `Generator` or
    `ChainOfThought`.

## Scope, Deliverables and Constraints

This design is built for the Synalinks Weight Space Programming Hackathon,
which fixes the deliverables and the time:

*   **Constraints**: one author, about 6 hours a week until the submission
    deadline of 2027-01-15 23:59 (Paris), so about 34 hours in total; €30 of
    LM spend.
*   **Deliverables**, as the hackathon requires:
    *   **Repository**: the public fork `exdsgift/synalinks` (Apache-2.0,
        inherited from Synalinks), on a hackathon branch that is the fork's
        default branch during judging.
    *   **Disclosure**: Synalinks itself is the prior open-source building
        block. The jury section of the README lists the files and pull
        requests this work adds.
    *   **Implementation and tests**: the four components and the tests of G6.
        Together they cover the test families the hackathon lists:
        configuration and save/load round trips, rejection of unsafe
        configurations, path, shape and `max_params` checks, budget
        enforcement, restoring the variable after a failure, and no
        validation data in `evaluate`.
    *   **Experiment**: G7, with budget 25 against the zero-evaluation
        setting.
    *   **README**: a section at the top of the root README for the jury, with
        the approach, the results, and how language models were used: the LM
        the optimizer calls, and the AI assistance used during development.
        It links the experiment README.
*   **Priorities**:
    *   **Must**: the `lm_metrics` change, the four components with their
        unit and functional tests, budgets 0 and 25 × 3 seeds, random search
        with 25 evaluations × 3 seeds, and the README.
    *   **Should**: the backpropagation baseline, the `lm_metrics` change
        opened upstream before the deadline, the API documentation pages.
    *   **Could**: budget 10, the other pull requests opened upstream, a
        second task (iris with named versus anonymized features).
*   **Pull requests**: the `lm_metrics` change is opened upstream first: it
    is small, needs no Keras, and makes the optimizer's LM count in the
    operational metrics that report cost (G5). The other library pull
    requests are opened when they are ready; the experiment stays in the
    hackathon branch.

## Open Questions

*   **Statistical power**: three seeds per condition may not separate a real
    10-point accuracy gain from run-to-run variance. G7 requires per-seed
    results and an explicit inconclusive verdict when that happens.
*   **Cost per run**: the cost of one LM run is not known. One pilot run
    measures it once an API key (most likely OpenRouter) is available. The
    fallback if the projection exceeds the cap is fixed under Non-Functional
    Requirements.
*   **Model pair**: a cheap model for development and the pilot run, and a
    strong model for the final runs; each run uses one LM. The exact model ids
    are chosen once the API key is available.
*   **Two settled decisions of issue #390**: Keras as a hard dependency, and
    no restriction to a known-good layer set. This design ships Keras, jax and
    scipy as an optional extra (Alternative C) and refuses layers outside an
    allowlist (rows 1 and 5 of
    [Deviations from issue #390](#deviations-from-issue-390)). Decided on
    2026-12-06: the optional extra and `disable_keras_backend()` stay, because
    Synalinks is not built on Keras; the maintainers put approaches without
    Keras out of scope. The allowlist stays unless the maintainers object.

## Critical User Journeys (CUJs)

### CUJ 1: Put a small network inside a program

*   **Given**: a user has installed `synalinks[neural]` and has a small
    `keras.Model` (for example an MLP with 2 inputs, 8 hidden units and
    2 outputs), an input data model with two `float` fields and an output data
    model with one enum field `label`.
*   **When**: they build `Input(Features) → NeuralNetwork(model=mlp,
    data_model=Label, max_params=1_000, description="...")` and call the
    program on one input.
*   **Then**: the program returns a `Label` whose value is the allowed value at
    the argmax of the network output. The network's architecture, weights and
    description are stored in a `KerasNetwork` variable, and saving and loading
    the program restores the same weights bit for bit.

### CUJ 2: Train the network with the LM agent

*   **Given**: the program from CUJ 1, a reward such as `ExactMatch`, training
    and validation data, and an LM reachable through litellm.
*   **When**: they compile with `WeightSpaceProgrammer(language_model=lm,
    max_evaluations=10)` and call `fit()`.
*   **Then**: at each training step the agent proposes candidate networks,
    scores some of them on the training batch within the budget of 10, and
    submits one. The base optimizer scores
    the submitted candidate on the validation batch and adds it to the
    candidate population with that reward. The training logs show the reward
    and the cost counters.

### CUJ 3: The agent proposes an invalid network

*   **Given**: training is running as in CUJ 2.
*   **When**: the agent proposes a network with a `Lambda` layer, a weight of
    the wrong shape, or more parameters than `max_params`.
*   **Then**: `propose` returns an error message that names the problem. No
    evaluation is consumed, `rejected_candidates` grows by one, the variable is
    unchanged, and the agent can fix the candidate and propose again.

### CUJ 4: The agent never submits

*   **Given**: training is running as in CUJ 2.
*   **When**: the agent runs out of iterations or fails before calling
    `submit`.
*   **Then**: when the agent runs out of iterations, the RLM makes one
    closing call that writes a `candidate_id`; if it names a stored
    candidate, the optimizer assigns it. Otherwise, and when the agent raised
    an error, it assigns the best evaluated candidate of that proposal, then
    the last valid proposed candidate. If there is none, the variable is left
    unchanged and the step counts in `failed_proposals`.

### CUJ 5: Reproduce the experiment

*   **Given**: a clone of the repository that holds the experiment, with
    locked dependencies and, for the LM conditions only, an API key for the
    chosen provider (the experiment's README names the variable).
*   **When**: the user runs the commands listed in the experiment's README.
*   **Then**: the baselines run without any key. Before each LM run the
    script adds up the spend already recorded and refuses a run that would
    exceed the €30 cap. Each run writes its results as JSON, and one script
    turns all results into the table and plots used in the report.

## Technical Plan (Architecture)

### Components

The design adds four components and changes a few existing files; the
Detailed Implementation Plan lists every file.

```mermaid
flowchart TD
  subgraph neural ["synalinks/src/modules/neural_networks/"]
    nn["NeuralNetwork module"]
    kn["KerasNetwork variable"]
    ka["keras_adapter (imports Keras on first use)"]
  end
  wsp["WeightSpaceProgrammer optimizer"]
  rlm["RecursiveLanguageModelAgent (existing)"]
  sb["MirageSandbox, one per proposal (existing)"]
  base["Optimizer base class (existing)"]
  nn -->|"keeps its state in"| kn
  nn -->|"to_variable, build_network, predict"| ka
  wsp -->|"build_network"| ka
  wsp -->|"assigns candidates to"| kn
  wsp -->|"subclasses"| base
  wsp -->|"one agent call per proposal"| rlm
  rlm -->|"run_python_code"| sb
  sb -->|"propose / evaluate (host calls, JSON)"| wsp
```

1.  **`keras_adapter`** (internal). The only library file added by this design
    that imports Keras. It imports Keras on first use. Just before that import,
    if Keras is not yet in `sys.modules`, it calls
    `os.environ.setdefault("KERAS_BACKEND", "numpy")`, so a backend the user
    set in the environment wins. If Keras is already loaded with another
    backend, the adapter uses it: everything the adapter does is inference,
    which every backend supports. If Keras is not installed, it raises an
    `ImportError` that names `synalinks[neural]`. It owns:
    *   **Allowlists.** The validator walks the config recursively. Every
        object with a `class_name` must be in the allowlist for its kind, and
        its `module`, when present, must be `keras` or start with `keras.`:
        *   layers: `InputLayer`, `Dense`, `Dropout`, `Activation`, `ReLU`
            (inputs are flat feature vectors, so convolution, pooling,
            reshaping and normalization layers have no use here);
        *   containers: `Functional`, `Sequential`;
        *   dtype policies: `DTypePolicy`;
        *   initializers: a fixed list of built-in Keras initializer names;
        *   activations: a fixed list of built-in activation names, as strings.

        Each layer may carry only the config keys Keras writes for its class.
        Regularizers and constraints must be null, and keys that add weights
        at build time (`lora_rank`, quantization) must be absent or null,
        because the parameter count does not include them. Dtype policies must
        be `float32`.

        A `"function"` or `"__lambda__"` reference is refused, and so is any
        layer not listed, including `Lambda`, `TFSMLayer`, `StringLookup` and
        the Torch, JAX and Flax wrapper layers. The `__keras_tensor__` entries
        that describe how a Functional config connects its layers are
        structure, and the walk reads them as such.
    *   `build_network(architecture, weights, input_size, output_size,
        max_params) -> keras.Model` runs these checks in order and stops at
        the first failure:
        1.  `architecture` is at most 65,536 bytes (UTF-8) and parses as JSON;
        2.  the allowlist walk passes;
        3.  the parameter count computed from the config is at most
            `max_params`: each `Dense` layer adds inputs × units, plus units
            when it has a bias, and the other allowed layers add nothing;
        4.  the weight records hold at most `max_params` values, and all of
            them are finite;
        5.  the network is rebuilt with `deserialize_keras_object` inside
            `SafeModeScope(True)`;
        6.  the set of weight paths equals the network's set of paths, and
            each shape matches;
        7.  the input and output sizes match the data models;
        8.  a forward pass on zeros returns finite values.

        No Keras object is created before step 5. Any failure raises
        `InvalidNetworkError` with a sentence that names the field and the
        problem. `SafeModeScope` is private Keras API
        (`keras.src.saving.serialization_lib`), so the adapter asserts
        `in_safe_mode()` inside the scope, and a test pins this behaviour to
        the supported Keras versions.
    *   `to_variable(keras_model) -> (architecture, weights)`: canonicalizes a
        user's model by one serialize → deserialize pass, so that weight paths
        no longer depend on how the model was constructed (auto-generated names
        such as `dense_2`, and Sequential prefixes that `from_config` drops).
        The config holds no weight values, so the user's weights are copied
        into the rebuilt model before they are read. It returns the config
        produced by `serialize_keras_object` as a JSON string with sorted keys,
        so identical networks give identical strings, and the weights as
        float32 records.
    *   `predict(model, features) -> numpy.ndarray`: the network's outputs.
    *   Detection of the keras-tuner stub: if `sys.modules["keras"]` has no
        `Model` attribute, it is the stub installed by
        `disable_keras_backend()`, and the adapter raises an error that names
        that function.
2.  **`KerasNetwork`** (trainable variable). A `Trainable` data model with
    two content fields, next to the bookkeeping fields every `Trainable` has
    (candidates, history):
    *   `architecture: str`: the serialized Keras config, with sorted keys.
    *   `weights: list[WeightRecord]`: one record per weight, with `path: str`
        (for example `"hidden/kernel"`), `shape: list[int]` and
        `values: list[float]` (row-major float32 values written as JSON
        numbers). Weights are float32 whatever `floatx` the user's Keras
        configuration sets.

    The user's task description is the variable's own description
    (`add_variable(description=...)`), outside the content fields. Candidates
    never carry it, so the agent reads it but cannot change it.

    No field is dict-valued: `weights` is a list of records. The current
    loader (`_flatten_nested_dict` in `synalinks/src/programs/program.py`)
    fails with a `KeyError` on any variable with a dict-valued field, so this
    shape lets save and load work without changing the loader. Flat records
    also keep weight paths away from `out_mask_json`, which the optimizer
    applies to every candidate and which removes keys such as `predictions`
    and `history` at any depth.
3.  **`NeuralNetwork`** (module). Follows the structure of `PythonSynthesis`,
    the existing module that holds a trainable Python script:
    *   At construction it converts the given `keras.Model` with
        `to_variable` and stores the result in a `KerasNetwork` variable named
        `state_<name>`.
    *   At `build` it reads the input schema. Each `int`, `float` or `bool`
        field (in schema order) becomes one feature; any other field type
        raises an error naming the field. It picks an output decoder from the
        output data model: one enum or `Literal` field → classification (the
        output size is the number of allowed values; output index i is the
        i-th allowed value in schema order, so reordering the enum invalidates
        a trained network); only `int`/`float` fields → regression (one
        output per field). Any other output schema raises an error. It then
        validates the stored network with `build_network`.
    *   It exposes `input_size`, `output_size`, `max_params` and its input and
        output schemas as read-only properties. The optimizer reads them.
    *   At `call` it rebuilds the Keras model through `build_network` whenever
        the `architecture` string differs from the one it last built, which
        includes the first call after `Program.load`, and assigns the weights
        on every call, so a weights-only change takes effect at once. With
        `training=True` it appends `{inputs, outputs, reward: None}` to
        `current_predictions`, like `PythonSynthesis`, so the base optimizer's
        reward bookkeeping works.
4.  **`WeightSpaceProgrammer`** (optimizer). Its constructor takes
    `language_model` (default: the configured default LM),
    `max_evaluations=10`, `max_iterations=30` and `timeout=60` (seconds per
    sandbox snippet). It has no
    `sub_language_model`: the agent runs with `recursive=False`, so every LM
    call is a turn of the one agent. It subclasses `Optimizer` and overrides:
    *   `__init__`, `build`, `propose_new_candidates`, `get_config` and
        `from_config`;
    *   `optimize`, which calls the base method and adds the cost counters to
        the metrics dict it returns. This is how the counters reach the
        training logs.

    The agent call sits in one method, `_search(state) -> candidate_id`,
    which builds the agent the first time it runs. The experiment's
    random-search baseline overrides only this method, so validation, the
    budget, scoring and the fallback are the same code for both, and the
    baseline needs no LM.

    The base class keeps the rest of the training loop: scoring the parent and
    the child on the validation batch, the candidate population, and promotion
    at the end of each batch and epoch.

Changed existing files:

*   `pyproject.toml`: adds a `neural` optional extra with `keras>=3.16.0,<4`,
    `jax` and `scipy` (why an extra: Alternative C). Keras does not declare
    jax or scipy, but its NumPy backend imports both at module level, so
    `import keras` fails without them. Tests of the new code skip where the
    extra cannot be installed. Keras 3.16.0 includes the fixes
    for the config and `.h5` advisories up to 3.11.3. The open `TFSMLayer` and
    `StringLookup` advisories are covered by the allowlists, not by the version
    pin.
*   `synalinks/src/metrics/lm_metrics.py`: `_collect_language_models` also
    reads the compiled optimizer's `language_model` and `sub_language_model`,
    so every optimizer's LM is counted from `compile()` onwards (the
    optimizer is set before the metrics are bound). The
    `WeightSpaceProgrammer` builds its agent with that same LM instance.
    Today an optimizer's LM is counted only when the program holds the same
    instance. `model_holders` does not change, so embedding-model accounting
    stays as it is. This change ships first, as its own pull request, because
    it is small and needs no Keras.

### One proposal, step by step

```mermaid
sequenceDiagram
  participant B as Optimizer.optimize (base)
  participant W as WeightSpaceProgrammer
  participant A as RLM agent (new sandbox)
  participant P as Program
  B->>P: predict + reward on training batch
  B->>P: score the parent on the validation batch (if known)
  B->>W: propose_new_candidates(x, y, y_pred, rewards)
  W->>W: reset proposal state, register the parent
  W->>A: call(description, network, schemas, parent reward, budget)
  loop until submit or max_iterations
    A->>W: propose(architecture, weights)
    W-->>A: candidate_id, or an error (free)
    opt evaluate
      A->>W: evaluate(candidate_id)
      W->>P: predict_on_batch(x) with the candidate swapped in
      W-->>A: mean reward and reward per class (costs 1)
    end
  end
  Note over A: submit(candidate_id), the RLM's built-in
  W->>W: assign the chosen candidate under the evaluation lock
  B->>P: score the child on the validation batch
  B->>B: add the child to the population
```

1.  **Proposal state.** In `build` the optimizer maps each `KerasNetwork`
    variable to the `NeuralNetwork` module that holds it, by walking the
    program's modules for the one whose state variable it is. `build` raises if
    the program has no `KerasNetwork` variable, or if one has no owning
    module. At the start of `propose_new_candidates` the optimizer picks
    one `KerasNetwork` variable (with the base class's
    `select_variable_name_to_update`, restricted to `KerasNetwork` variables)
    and reads `input_size`, `output_size`, `max_params` and the schemas from
    its module. It resets a per-proposal state object: the training batch
    `x, y`, an evaluation counter, a candidate store keyed by `candidate_id`
    (at most 64 candidates), the best evaluated candidate and the last valid
    proposed candidate. The parent, which is the variable's content at the
    start of the step, is registered in the store as `candidate_id="parent"`,
    so the agent can evaluate it without proposing it again. Only `x, y` from
    the training batch enter this state. The base class never passes
    validation data to `propose_new_candidates`.
2.  **Agent input.** The agent receives, as JSON: the variable's description,
    the current architecture string, the current weight records, the input and
    output field names and types, the parent's mean reward on the training
    batch, and the per-proposal evaluation budget. It receives no data rows,
    not even the unlabelled training inputs: with known inputs, the aggregate
    scores of `evaluate` on crafted candidates could reveal individual labels.
    It receives no per-sample predictions either. The prompt sees only a
    summary of these inputs; the full values are bound in the sandbox as the
    variable `inputs`.
3.  **Host tools.** The RLM agent is built once, on the first `_search`, with
    `recursive=False`, two host tools, and the RLM's own `submit`. Sandbox
    code calls the tools as ordinary Python functions; the RLM forwards each
    call to the host and returns its JSON result. Each tool reads the current
    proposal state from the optimizer, because the RLM fixes its tools at
    construction. Arguments and results are JSON only.
    *   `propose(architecture, weights) -> {candidate_id}` or `{error}`. Both
        arguments are required: the agent builds the full record list in
        code, so sending it whole costs no LM tokens. The host runs
        `build_network` with the module's limits and stores the candidate if
        it is valid. An invalid call counts in `rejected_candidates`. Free.
    *   `evaluate(candidate_id) -> {reward, reward_by_class}` costs one unit of
        `max_evaluations`. Under an `asyncio.Lock` it keeps references to the
        variable's current content, updates the variable with the candidate,
        runs `program.predict_on_batch(x, training=False)` and
        `program.compute_reward(x, y, y_pred)`, and restores the saved content
        in a `finally` block. `training=False` keeps the evaluation out of
        `current_predictions`. `reward_by_class` is the mean reward grouped by
        the target value in `y` when the target has one enum field; it is
        omitted otherwise. Per-sample rewards are never returned, because with
        binary labels they would reveal the labels. Past the budget it returns
        the error "evaluation budget exhausted" and does not run the program.
        With `max_evaluations=0` every call returns that error.
    *   `submit(result={"candidate_id": ...})` is the RLM's built-in
        termination. The agent's output schema is only `{candidate_id: str}`,
        so an agent that runs out of iterations is never asked to type a whole
        network.
4.  **Choosing the result.** `_search` returns the agent's `candidate_id`:
    the one passed to `submit`, or, when iterations run out, the one the
    RLM's closing call writes. If there is none or it is unknown (also when
    the agent raised an error), the optimizer falls back to the best
    evaluated candidate, then to the last valid proposed candidate. It takes
    the evaluation lock, so that an `evaluate` still running after a snippet
    timeout has restored the variable first, and assigns the chosen candidate
    with `assign_candidate`. If the choice is the parent, the variable stays
    unchanged and the base class does not score it a second time. If nothing
    is valid, the variable stays unchanged and the optimizer counts the step
    in `failed_proposals`.
5.  **Sandbox.** For each proposal the optimizer creates a new `MirageSandbox`
    and passes it to the agent call. The RLM would create a fresh sandbox per
    call anyway; the optimizer creates it only to set
    `envs["KERAS_BACKEND"] = "numpy"` and its `timeout`. The agent is built
    without a sandbox of its own, so the RLM's file tools stay off. Within one
    proposal the REPL namespace persists from one snippet to the next, so the
    agent can keep weights as NumPy arrays and the config as a dict, and run
    the network in the sandbox on inputs it chooses, for example a grid over
    the feature plane. Nothing persists from one proposal to the next.

    The sandbox never holds labelled rows, so a forward pass inside it cannot
    produce a score. This prevents fitting weights to the labelled training
    rows, but it cannot stop the agent from fitting weights to data it makes
    up. The agent's instructions therefore forbid gradient descent and any
    iterative or least-squares fitting, including fitting to made-up data, as
    the original report's rules do. The experiment saves every trajectory, and
    its report lists each snippet that contains `grad`, `lstsq`, `optimize`,
    `fit(` or `epoch`, for manual review. The sandbox binds the
    host's site-packages and `PYTHONPATH` read-only; the experiment generates
    its data in the host process, from a module outside those paths, and a
    test checks that the sandbox cannot read the dataset.

    The instructions also describe function-preserving growth (widening a
    hidden layer by copying units and splitting their outgoing weights, as in
    [Net2Net](https://arxiv.org/abs/1511.05641)) as a way to add capacity
    without losing what the network already computes. This is a prompt hint
    only; no helper function is provided in the sandbox.
6.  **Cost counters.** The optimizer counts, per run, `agent_turns` and
    `code_executions` (from the agent's trajectory), `evaluations_used` and
    `rejected_candidates` (from the host tools) and `failed_proposals` (from
    step 4). `optimize` adds them to the metrics it returns, so they appear in
    the training logs next to the reward. LM tokens and cost come from the
    `Optimizer*` operational metrics, through the `lm_metrics` change above.

### What crosses from one proposal to the next

This section is the one statement of the memory rule; other sections refer to
it.

Only three things cross: the network itself (architecture and weights, through
the variable and the candidate population), rewards measured by the host, and
the user's description.

*   **Where a proposal starts.** The base class decides: in epoch 0 every
    proposal starts from a seed candidate, and in later epochs from a random
    member of `best_candidates`. The experiment runs one proposal per run, so
    this does not affect it. A user who wants step-by-step improvement trains
    for several epochs, for example with one batch per epoch and
    `population_size=1`.
*   **No agent-written text.** Each proposal is a fresh agent call in a new
    sandbox, the description is read-only, and `evaluate` does not tell the
    agent how many evaluations remain (the per-proposal budget is stated once
    in the agent's input). Agent-written notes are ruled out, because they can
    carry a wrong hypothesis forward and hide whether a gain comes from reading
    weights or from a chain of notes.
*   **Scored feedback.** Inside a proposal the only scored feedback is
    `evaluate`. Across proposals, the outer loop keeps candidates by
    validation reward. In the experiment, budget 0 is therefore a zero-shot
    write: one proposal, no evaluations, and the only score the agent sees is
    the training reward of the randomly initialized starting network.

### Deviations from issue #390

| # | Issue #390 says | This design does | Why |
| :--- | :--- | :--- | :--- |
| 1 | "No restriction to a known-good layer set" | Allowlists of layers, containers, dtype policies, initializers and activations | Safe mode refuses only bytecode lambdas, and the `TFSMLayer` and `StringLookup` advisories are open |
| 2 | `evaluate` returns the mean reward and the worst samples | Mean reward and mean reward per class | With binary labels, per-sample rewards reveal the labels |
| 3 | Best and worst training predictions are loaded into the sandbox | No labelled data in the sandbox | Keeps the evaluation budget meaningful |
| 4 | A missing weight path means "initialize this new layer" | Path sets must be equal | Every weight is explicit; the agent initializes new layers itself, for example by Net2Net growth |
| 5 | Keras as a hard dependency; remove `disable_keras_backend()` | Optional extra `synalinks[neural]`; the stub is kept and detected | Alternative C; changing the keras-tuner integration is outside the four components |
| 6 | `KERAS_BACKEND` set in `synalinks/__init__.py` at import | Set by `keras_adapter` just before its first Keras import, only if Keras is not loaded yet | Users who never build a network keep their Keras backend |
| 7 | `architecture` as a dict, `weights` as nested lists keyed by path, a `description` field | `architecture` as a JSON string with sorted keys, `weights` as records of `path`, `shape` and `values`; the description is the variable's own | Alternatives A and B |
| 8 | Keras is importable in the sandbox | Not in the Apple-silicon microVM sandbox; the agent uses NumPy and the host tools | The microVM guest has a fixed wheel list without Keras |

## Risks and Mitigations

*   **Snippet timeout.** Host-tool time, and the Keras and JAX imports that
    each snippet process repeats, count against the snippet timeout. A
    supplied sandbox keeps its own timeout (300 s by default), so the
    optimizer sets `timeout` explicitly on every sandbox it creates.
    Mitigation: the pilot run records the wall time of `evaluate` and of the
    imports; above 30 s, raise `timeout`.
*   **jaxlib wheels.** Some supported (Python, platform) pairs have no jaxlib
    wheel. Mitigation: the extra keeps the base install working everywhere,
    the pull request lists the missing pairs, and the new tests skip where the
    extra cannot be installed.
*   **Keras stub in tests.** A test that calls `disable_keras_backend()` before
    real Keras is imported leaves the stub in `sys.modules` for the rest of
    the pytest process. Mitigation: tests of the new code import real Keras
    first, or run in a separate process.
*   **Storage size.** A saved program stores the network once per candidate in
    the population and in `history`, at about 15 bytes of JSON per parameter.
    Mitigation: `max_params` bounds it.
*   **Apple-silicon microVM sandbox.** Keras is importable in the sandbox on
    Linux and on macOS Seatbelt when it is installed on the host. The
    Apple-silicon microVM guest has a fixed wheel list without Keras, so the
    agent cannot import Keras there. Mitigation: the agent can still work with
    NumPy alone; the limit is stated on the `WeightSpaceProgrammer`
    documentation page and in the experiment README, and the experiment runs
    on Linux.
*   **Cost overrun.** Mitigation: the cap check and fallback under
    Non-Functional Requirements.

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
    a change to core loading. The loader fix is planned as a separate pull
    request.

### Alternative B: Store weights as one JSON string

*   **Pros**: works with today's loader; one field.
*   **Cons**: the agent and the schema see an opaque blob, and paths and shapes
    are no longer visible.
*   **Reason for Rejection**: Rejected by author: records with `path`, `shape`
    and `values` keep the same loader compatibility while allowing per-path
    validation and error messages that name the path.

### Alternative C: Keras, jax and scipy as hard dependencies

*   **Pros**: one install path, as issue #390 settles; no import guard and no
    skipped tests.
*   **Cons**: every Synalinks user installs about 510 MB (jaxlib about
    427 MB, scipy 75 MB, keras 8 MB), and `pip install synalinks` fails on any
    supported pair without a jaxlib wheel, such as Intel macOS on Python 3.14,
    even for users who never build a network.
*   **Reason for Rejection**: Rejected by author: the cost falls on every user,
    and the premise in issue #390 (Keras without other backends is small) does
    not hold for the NumPy backend. Moving to a hard dependency later changes
    only `pyproject.toml`; the maintainers are asked to confirm (see Open
    Questions).

### Alternative D: Separate modules for classification and regression

*   **Pros**: each module has a narrower purpose.
*   **Cons**: two interfaces with the same constructor, validation, caching and
    variable; every fix is made twice.
*   **Reason for Rejection**: Rejected by author: one `NeuralNetwork` module with
    an internal decoder chosen from the output data model. A new output kind is
    a new decoder, and the module's interface does not change.

### Alternative E: Count forward passes inside the sandbox

*   **Pros**: closer to the issue's wording; the agent can run the network on
    labelled rows itself.
*   **Cons**: cannot be enforced. The agent can rewrite a forward pass of a
    small MLP in a few lines of NumPy, which no counter sees.
*   **Reason for Rejection**: Rejected by author: the only guarantee that does not
    depend on the agent's cooperation is to keep labelled data out of the
    sandbox.

### Alternative F: Keep labelled data in the sandbox and report "search allowed"

*   **Pros**: simplest to build; gives the agent the most information.
*   **Cons**: `max_evaluations` no longer bounds the scored feedback, and the
    experiment cannot answer the critique that gains come from search.
*   **Reason for Rejection**: Rejected by author: the budget comparison is the
    experiment's main question.

### Alternative G: Return per-sample rewards from `evaluate`

*   **Pros**: tells the agent exactly which rows fail.
*   **Cons**: with binary labels, per-sample rewards reveal every label, which
    turns one evaluation into a copy of the training data.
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
    agent's trainable instructions each time. Per-call tools need the private
    `_build_extra_call_tools` method of the RLM, and those tools are not listed
    in the agent's prompt.
*   **Reason for Rejection**: Rejected by author: one agent built in `build`,
    with stable tools that read the proposal state from the optimizer.

### Alternative J: Agent-written memory across proposals and a remaining-budget hint

*   **Pros**: an agent-written notebook (for example in `description`) and a
    countdown of remaining evaluations could help the agent plan.
*   **Cons**: text written by the agent and fed back into later calls can carry
    a wrong hypothesis forward and amplify it, and it makes it unclear whether
    a gain comes from reading weights or from a chain of notes.
*   **Reason for Rejection**: Rejected by author: see
    [What crosses from one proposal to the next](#what-crosses-from-one-proposal-to-the-next).

### Alternative K: Rely on Keras safe mode alone

*   **Pros**: no allowlist to maintain.
*   **Cons**: `Model.from_config` has no `safe_mode` argument; a process-wide
    `enable_unsafe_deserialization()` overrides an explicit `safe_mode=True`;
    and safe mode only refuses bytecode lambdas, so
    `Lambda(keras.activations.relu)` still loads.
*   **Reason for Rejection**: Rejected by author: rebuild under
    `SafeModeScope(True)` after the allowlist walk (see
    [Deviations from issue #390](#deviations-from-issue-390), row 1).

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
*   **Cons**: OMEGA's default novelty ranking embeds every leaf of a
    candidate, which here means every weight; it needs an LM, so it costs
    budget; and it generates whole variables as structured output.
*   **Reason for Rejection**: Rejected by author: random search on the weights
    gives a no-LM search baseline with the same number of evaluations, at no
    LM cost. It subclasses `WeightSpaceProgrammer` and replaces only
    `_search`.

### Alternative N: One structured Generator call per proposal

*   **Pros**: the pattern OMEGA uses; no sandbox and no agent loop.
*   **Cons**: the LM cannot run code against the weights or evaluate
    candidates before it commits to one.
*   **Reason for Rejection**: Rejected by author: issue #390 chose an RLM agent,
    and evaluating within a budget is the experiment's main variable.

### Alternative O: A free host-side `probe` tool, with an ablation

*   **Pros**: returns outputs and hidden activations for inputs the agent
    chooses, without the agent writing a forward pass.
*   **Cons**: it duplicates the sandbox. Keras is importable there and the
    sandbox holds no labels, so a forward pass in the sandbox returns the same
    thing with no score. An ablation without it cannot measure anything,
    because the agent keeps the same capability. It costs a tool, an adapter
    function, two parameters, conditional instructions, tests and a quarter of
    the LM runs.
*   **Reason for Rejection**: Rejected by author: the sandbox already gives
    the same capability at no cost.

### Alternative P: Patch proposals that send only changed weight records

*   **Pros**: smaller `propose` calls when only a few weights change.
*   **Cons**: the agent builds the records in code, so a full list costs no LM
    tokens. Patches add merge rules (a new architecture that drops a layer)
    and tests.
*   **Reason for Rejection**: Rejected by author: it saves no LM tokens and
    adds rules to test.

### Alternative Q: Several proposals per run, each starting from the best candidate

*   **Pros**: shows step-by-step improvement inside one run.
*   **Cons**: budget 0 then gets several proposals, warm starts and outer
    selection, so search is present in both arms of the main comparison. It
    multiplies LM cost by the number of proposals and needs an
    `on_batch_begin` override, because the base class restarts from the seed
    in epoch 0.
*   **Reason for Rejection**: Rejected by author: one proposal per run keeps
    budget 0 a zero-shot write and needs no override. Users who want several
    steps can train for several epochs with the base behaviour.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security**: networks written by an LM are untrusted input. They are
    checked against the allowlists and the parameter cap before anything is
    built, and rebuilt only under `SafeModeScope(True)`. The agent's code runs
    in `MirageSandbox` with network access cut, as for every RLM agent. Host
    tools accept and return JSON only.
*   **Install size**: the base install does not change; `synalinks[neural]`
    adds about 510 MB (Alternative C).
*   **Python versions**: CI runs Python 3.12, 3.13 and 3.14 on Linux and
    macOS. The pull request lists the pairs without a jaxlib wheel (see Risks
    and Mitigations).
*   **Latency**: each `evaluate` runs the program on the training batch inside
    one snippet, bounded by the optimizer's `timeout` (60 s by default).
    Networks are capped by `max_params`; in the experiment, candidates have
    at most 1,000 parameters and the batch has 200 training rows.
*   **Cost**: €30 caps the experiment's LM spend, including the pilot run.
    One proposal costs at most `max_iterations` agent turns plus one closing
    call, with no sub-LM calls, and a run is one proposal. `BudgetStopping`
    cannot stop a run of one batch, because it checks only at the end of a
    batch or an epoch. The experiment script therefore checks the cap before
    each run: it adds up the cost recorded by earlier runs and refuses a run
    whose projected cost would exceed the cap. Costs are recorded in US
    dollars and the cap is converted at a rate stated in the experiment
    README. If the pilot run projects more than €30 for the full set, the
    full set runs on the cheap model. Budget 10 is added only if the cap
    still allows it.
*   **Rollout**: the change is additive. The base install and every existing
    public API behave as before: Keras, jax and scipy arrive only with the
    extra, and `KERAS_BACKEND` is set only when `keras_adapter` imports Keras
    and the user has not set it. The one change visible to existing users is
    that the `Optimizer*` metrics, and therefore `BudgetStopping`, now count
    the LM of every compiled optimizer, OMEGA's and the evolutionary
    optimizers' included.

--------------------------------------------------------------------------------

### Additional Resources

*   Issue: [SynaLinks/synalinks#390](https://github.com/SynaLinks/synalinks/issues/390)
*   Hackathon subject: <https://synalinks.com/en/hackathon/subject>
*   Original report: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
    (blog post, 2 November 2026) and its logs:
    <https://github.com/RikiyaT/lm_understand-logs>
*   Critique: <https://arxiv.org/abs/2611.08070>; follow-ups:
    <https://arxiv.org/abs/2611.12066>, <https://arxiv.org/abs/2611.13758>,
    <https://arxiv.org/abs/2611.11604>
*   Net2Net: <https://arxiv.org/abs/1511.05641>
*   Closest existing module: `synalinks/src/modules/synthesis/python_synthesis.py`
*   Optimizer loop: `synalinks/src/optimizers/optimizer.py` (`optimize`,
    lines 588–707 at commit `e57725a`)

### Future Improvements

*   **Keras-free implementation**: a pure NumPy adapter next to
    `keras_adapter`, at which point the two would share an interface.
*   **Fix the loader for dict-valued fields**: lets future variables use nested
    JSON. Independent of this design.
*   **Keras in the Apple-silicon microVM sandbox**: add Keras and its
    dependencies to the guest wheel list.
*   **Wider layer set**: convolution, pooling and normalization layers, each
    with its parameter formula, once inputs other than flat feature vectors
    are supported.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Files are grouped by pull request, in the order they merge into the
hackathon branch. Each pull request passes `./shell/test.sh` on its own.
PR 1 merges first. PR 2 does not depend on PR 1; PR 3 depends on PR 1 and
PR 2; PR 4 depends on PR 3 and is never opened upstream. Opening a pull
request upstream never blocks PR 4. Items are Must unless their heading says
Should, following [Scope, Deliverables and
Constraints](#scope-deliverables-and-constraints); PR 4 does not wait for
the Should items. Items 12 and 13 have parts in PR 2 and in PR 3.

### Target Files to Create/Modify

#### PR 1 — Count the optimizer's language models in operational metrics

##### 1. `synalinks/src/metrics/lm_metrics.py` (Modify)

*   **Type / Scope**: Python library.
*   **Proposed Changes**: after the loop over `model_holders(program)`,
    `_collect_language_models(program)` reads
    `optimizer = getattr(program, "optimizer", None)` and, when it is set,
    calls `_add_chain` on its `language_model` and `sub_language_model`.
    `getattr` is needed because `bind_program` also receives plain modules
    and test fakes. The existing `seen` set keeps an LM shared by the program
    and the optimizer once. The trainer sets the optimizer before it binds
    the metrics, so the optimizer's LM is collected at `compile()`; for that,
    `WeightSpaceProgrammer` keeps the resolved LM on `self.language_model`
    from `__init__`, and builds its agent later with that same instance.
    `model_holders` does not change, so embedding-model accounting is
    unchanged. The module docstring and the docstring of
    `_collect_language_models` state that the compiled optimizer's
    `language_model` and `sub_language_model` are counted, and that
    `BudgetStopping` sees them too.

##### 2. `synalinks/src/metrics/lm_metrics_test.py` (Modify)

*   **Type / Scope**: unit tests, reusing `_stub_lm`, `_record`,
    `_FakeModule` and `_FakeProgram` from this file.
*   **Proposed Changes**: a program whose `optimizer` holds an LM collects
    it; an optimizer's `sub_language_model` is collected; a program without
    an `optimizer` attribute, and one whose optimizer is `None`, collect only
    the LMs of their modules and reward; an LM shared by the program and the
    optimizer is collected once; `OptimizerTotalTokens` bound to the program
    counts the tokens of a call recorded on the optimizer's LM in the
    optimizer phase; `BudgetStopping.spent_cost` includes that call's
    cost.

#### PR 2 — Keras adapter, `KerasNetwork` and `NeuralNetwork`

##### 3. `pyproject.toml` (Modify)

*   **Type / Scope**: build configuration.
*   **Proposed Changes**: add `neural = ["keras>=3.16.0,<4", "jax",
    "scipy"]` under `[project.optional-dependencies]`, with a comment that
    Keras does not declare jax or scipy although its NumPy backend imports
    both. Add the same three packages to the `dev` dependency group, so CI
    runs the new tests. In both places `jax` carries the marker
    `platform_system != 'Darwin' or platform_machine != 'x86_64'`, which
    excludes Intel macOS, the one platform without a current jaxlib wheel;
    there the new tests skip. The pull request states this.

##### 4. `uv.lock` (Modify)

*   **Type / Scope**: lock file, regenerated with `uv lock`.
*   **Proposed Changes**: the `neural` extra and the `dev` group lock one
    Keras version within `>=3.16.0,<4`, plus jax, jaxlib and scipy. The base
    dependencies do not change.

##### 5. `synalinks/src/modules/neural_networks/__init__.py` (Create)

*   **Type / Scope**: package.
*   **Proposed Changes**: imports `NeuralNetwork` and `KerasNetwork` from
    `neural_network`.

##### 6. `synalinks/src/modules/neural_networks/keras_adapter.py` (Create)

*   **Type / Scope**: internal Python module; the only library file added by
    this design that imports Keras.
*   **Proposed Changes**:
    *   `class InvalidNetworkError(ValueError)`.
    *   Allowlists, written out as literals in the file, because the module
        does not import Keras when it loads:
        *   `ALLOWED_LAYERS`: a table with one entry per layer class
            (`InputLayer`, `Dense`, `Dropout`, `Activation`, `ReLU`). Each
            entry holds the config keys the pinned Keras writes for that
            class, its parameter count and its output width, both computed
            from its config and its input width. `_check_config` reads
            layers only through this table, so adding a layer is one entry
            and its tests (decided on 2026-12-06: start with these five, and
            add an entry when the trajectories show the agent asking for a
            refused layer);
        *   `ALLOWED_CONTAINERS` = `Functional`, `Sequential`;
        *   `ALLOWED_POLICIES` = `DTypePolicy`, whose `name` must be
            `"float32"`;
        *   `ALLOWED_INITIALIZERS`: the class names of the built-in
            initializers of the pinned Keras version;
        *   `ALLOWED_ACTIVATIONS`: the names of the built-in activations of
            the pinned Keras version, except `glu`, which halves the width,
            and `threshold`, which needs arguments;
    *   `_keras()`: on the first call, if `"keras"` is not in `sys.modules`,
        calls `os.environ.setdefault("KERAS_BACKEND", "numpy")`; then imports
        Keras and caches the module. Any `ImportError` from `import keras`,
        including a missing jax or scipy, is re-raised as an `ImportError`
        naming `synalinks[neural]`. If the module has no `Model` attribute,
        it is the stub installed by `disable_keras_backend()` (the stub
        defines none), and `_keras()` raises `RuntimeError` naming that
        function.
    *   `_check_config(config) -> int`: walks the config, applies these
        rules (each failing with `InvalidNetworkError`) and returns the
        parameter count:
        *   **Positions**: the top-level object is a container; each entry of
            its `layers` is a layer, and a container there is refused; the
            `dtype` value of any object is a float32 policy, or the bare
            string `"float32"` where Keras writes one (`InputLayer`,
            `__keras_tensor__`); the value of a key ending
            in `_initializer` is an initializer; any other object with a
            `class_name` is refused.
        *   **Names**: every `class_name` is in the allowlist for its
            position; `module` is required and equals the value the pinned
            Keras writes for that class (kept in the class's `ALLOWED_LAYERS`
            entry, or a constant for the other kinds), because Keras imports
            any `keras.*` module it is given and loads an object without
            `module` through its legacy path; `registered_name`, when
            present, is null or equals `class_name`.
        *   **Layer keys**: a layer's config keys are a subset of the keys
            in its `ALLOWED_LAYERS` entry; keys ending in `_regularizer` or
            `_constraint` are null; `lora_rank` and any quantization key are
            absent or null, because they add weights the count does not
            include.
        *   **Activations**: every `activation` value is a string in
            `ALLOWED_ACTIVATIONS`; `"function"` and `"__lambda__"`
            references are refused.
        *   **Graph**: exactly one `InputLayer`, whose `batch_shape` is
            `[null, n]` with `n` a positive int; one model output; every
            `units` is a positive int and not a bool. A `Sequential` connects
            its layers in order; a `Functional` through its
            `__keras_tensor__` entries. A reference to an unknown layer, or a
            layer whose input width cannot be determined, is refused. Every
            `build_config`, of a layer or of the container, is absent or has
            only an `input_shape`, null (as a stock `Functional` container
            writes it) or equal to `[null, w]`, where `w` is the input
            width the walk computed for that object, and every
            `__keras_tensor__` shape equals `[null, w]` for the tensor it
            names: Keras builds weights from these shapes, so a shape that
            disagrees would let a small parameter count allocate a large
            kernel.
        *   **Count**: each layer adds the parameters its table entry
            computes and passes on the width it computes: a `Dense` adds
            input width × `units`, plus `units` when `use_bias`, and outputs
            `units`; the other four add nothing and keep the width.
    *   `to_variable(model) -> tuple[str, list[dict]]`: serializes the model
        with `serialize_keras_object`, drops `compile_config` and writes the
        architecture string `json.dumps(config, sort_keys=True)` first,
        because Keras consumes the config it deserializes (a `Functional`'s
        is emptied); deserializes a copy parsed from that string once under
        `SafeModeScope(True)`; copies the user's weights with
        `rebuilt.set_weights(model.get_weights())` (same config, so the same
        order), because the config holds no weight values; reads
        `variable.path`, shape and float32 values of every weight in
        `rebuilt.weights`. Returns `(architecture, records)`, where each
        record is `{"path": ..., "shape": ..., "values": ...}` with `values`
        flattened row-major.
    *   `build_network(architecture, weights, input_size, output_size,
        max_params) -> keras.Model` runs these checks in order. A failed
        check raises `InvalidNetworkError` with a one-sentence message. No
        Keras object is created before check 5 (`deserialize_keras_object`
        is not called):
        1.  `architecture` is at most 65,536 bytes (UTF-8) and parses as JSON;
        2.  `_check_config` passes;
        3.  the parameter count it returns is at most `max_params`;
        4.  every record has a string `path`, a `shape` of positive ints and
            numeric `values`; the records hold at most `max_params` values in
            total; every value is finite; each record's `len(values)` equals
            the product of its `shape`;
        5.  `deserialize_keras_object(config)` under `SafeModeScope(True)`
            succeeds, with an assertion that `in_safe_mode()` is true inside
            the scope (`SafeModeScope` is private Keras API, imported from
            `keras.src.saving.serialization_lib`);
        6.  no record path appears twice; the set of record paths equals the
            set of paths in `model.weights` (name the missing and the extra
            paths), and each record's `shape` equals that weight's shape;
        7.  the model's input size equals `input_size` and its output size
            equals `output_size`;
        8.  after assigning the weights as float32, a forward pass on one row
            of zeros returns finite numbers.

        Any exception Keras raises in checks 5-8 is wrapped in
        `InvalidNetworkError`.
    *   `set_weights(model, weights)`: assigns records by path as float32.
    *   `predict(model, features: numpy.ndarray) -> numpy.ndarray`: calls
        `model(features, training=False)` and converts the result with
        `keras.ops.convert_to_numpy`.

##### 7. `synalinks/src/modules/neural_networks/neural_network.py` (Create)

*   **Type / Scope**: Python library module.
*   **Proposed Changes**:
    *   `class WeightRecord(DataModel)`: `path: str`, `shape: list[int]`,
        `values: list[float]`.
    *   `class KerasNetwork(Trainable)`: `architecture: str`,
        `weights: list[WeightRecord]`. The docstring explains each field to
        the LM.
    *   `@synalinks_export(["synalinks.modules.NeuralNetwork",
        "synalinks.NeuralNetwork"])` `class NeuralNetwork(Module)` with
        `__init__(self, *, model=None, architecture=None, weights=None,
        data_model=None, schema=None, max_params=10_000, description="",
        name=None, trainable=True)`. Exactly one of `model` or
        (`architecture`, `weights`) is required; a `model` is converted with
        `to_variable`. Creates `self.state = self.add_variable(initializer=
        KerasNetwork(...).get_json(), data_model=KerasNetwork,
        name="state_" + self.name, description=description)`, so the
        description is the variable's own and no candidate carries it. With
        an empty `description`, `Variable` falls back to the `KerasNetwork`
        docstring (`synalinks/src/backend/common/variables.py:175-181`), and
        the agent receives that text.
    *   `build(inputs)`: computes the feature field list from the input
        schema (`int`, `float`, `bool` only, in schema order; any other type
        raises `ValueError` naming the field); picks the decoder from the
        output schema, resolving `$ref` with `_resolve_ref` from
        `synalinks/src/modules/decision_models/decision_model.py` (one enum or
        `Literal` field → classification, output index i = i-th allowed value
        in schema order; only `int`/`float`
        fields → regression; otherwise `ValueError`); calls `build_network`
        once to validate the stored network; sets `self.built = True`.
    *   Read-only properties, read by `WeightSpaceProgrammer`: `input_size`
        (number of feature fields), `output_size` (number of allowed values
        for classification, number of fields for regression), `max_params`,
        `input_schema` and `output_schema`.
    *   `call(inputs, training=False)`: converts the input JSON to a
        `(1, n)` float32 array; rebuilds the Keras model through
        `build_network` when the `architecture` string differs from the one it
        last built (always true on the first call, including after
        `Program.load`); calls `set_weights` on every call, so a weights-only
        change from `evaluate` or `assign_candidate` takes effect on the next
        call; runs `predict`; decodes (an `int` regression field is rounded to
        the nearest integer); returns
        `JsonDataModel(json=..., schema=self.schema, name=self.name)`. Returns
        `None`, a missing prediction that scores 0, when the input is missing
        or an output is not finite: finite weights can still overflow on an
        input. A missing input that comes before the build returns `None` from
        `__call__` and leaves the build to the next input. With
        `training=True` appends
        `{"inputs", "outputs", "reward": None, "sample"}` to
        `current_predictions`, as `PythonSynthesis` does.
    *   `compute_output_spec`: `SymbolicDataModel(schema=self.schema)`.
    *   `get_config` / `from_config`: architecture and weights read from the
        current variable content, schema, `max_params`, description, name,
        trainable.

##### 8. `synalinks/src/modules/__init__.py` (Modify)

*   **Type / Scope**: package exports.
*   **Proposed Changes**: import `NeuralNetwork` from
    `synalinks.src.modules.neural_networks`.

##### 9. `synalinks/src/modules/neural_networks/keras_adapter_test.py` (Create)

*   **Type / Scope**: unit tests.
*   **Proposed Changes**:
    *   **Skip guard**, used by every test module that needs Keras (items 9,
        10 and 16): before anything imports Keras, the module calls
        `os.environ.setdefault("KERAS_BACKEND", "numpy")`, then
        `pytest.importorskip("jax")` and `pytest.importorskip("scipy")`, then
        calls `keras_adapter._keras()` inside `try/except ImportError:
        pytest.skip(..., allow_module_level=True)`. Without the first line,
        Keras would default to the TensorFlow backend, fail to import, and
        every file would skip silently. The guard runs inside
        `mock.patch.dict(os.environ)`, so `KERAS_BACKEND` does not stay set
        for test modules that expect no real Keras (`keras_tuner_utils_test`).
        Tests name every layer and every `Input`: Keras numbers
        auto-generated names across the models of one process, so two
        unnamed identical networks give different strings and paths.
    *   **Valid input**: a valid MLP returns a model; a stock `Dense` config
        with its default initializers and `DTypePolicy` passes the walk; so
        does a `Functional` config with the same layers.
    *   **Literal lists**: every name in `ALLOWED_INITIALIZERS` resolves with
        `keras.initializers.get`, every name in `ALLOWED_ACTIVATIONS` with
        `keras.activations.get`, and the `get_config()` keys of a default
        instance of each allowlisted layer are in its `ALLOWED_LAYERS` entry.
    *   **Check 1**: a non-JSON architecture and one over 65,536 bytes raise
        `InvalidNetworkError`.
    *   **Check 2**, one test per rule: `Lambda`, `TFSMLayer`, `Conv1D` and
        `BatchNormalization` layers, and a container inside `layers`, raise
        an error naming the class; a `"function"` activation reference, an
        activation outside the list, a `keras_hub` module, a
        `registered_name` that differs from `class_name`, a non-null
        regularizer, a `lora_rank`, a `float16` policy, an unknown config
        key, a second `InputLayer`, a `batch_shape` that is not `[null, n]`,
        `units` that is zero, negative or a bool, a dangling
        `__keras_tensor__` reference, and a `build_config` or
        `__keras_tensor__` shape that disagrees with the computed width (for
        example a `Dense` whose `build_config.input_shape` is
        `[null, 5000000]` behind a 3-feature `InputLayer`) each raise an
        error.
    *   **Check 3**: a `Dense(units=2**31)` config raises an error from the
        parameter count, and `deserialize_keras_object` is never called
        (spy). For MLPs of several depths and widths, with and without bias,
        and with `Dropout`, `Activation` and `ReLU` between the `Dense`
        layers, the computed count equals `count_params()` of the built
        model.
    *   **Check 4**: records holding more than `max_params` values in total,
        a NaN value, a non-numeric value, a negative shape and a
        `len(values)` that differs from the product of `shape` each raise an
        error.
    *   **Check 5**: in a subprocess, after
        `keras.config.enable_unsafe_deserialization()`, `build_network` still
        deserializes with `in_safe_mode()` true (spy on
        `deserialize_keras_object`). This pins the private `SafeModeScope`
        behaviour to the locked Keras version.
    *   **Check 6**: a missing path and an extra path raise one error naming
        both; a duplicate path raises an error; a wrong shape raises an
        error.
    *   **Checks 7 and 8**: an input or output size mismatch, and a forward
        pass with non-finite output, each raise an error.
    *   **`to_variable`**: a Sequential built with `Input` and the same model
        rebuilt from config give the same paths; two identical networks built
        separately, with the same names, give the same architecture string; a
        `Functional` converts and rebuilds from its string; for a model whose
        weights were set to non-default values, the record values equal the
        flattened `model.get_weights()` bit for bit; a compiled model
        converts (its `compile_config` is dropped).
    *   **Round trip**: records → model → records is bit-exact for float32.
    *   **In subprocesses**, so that no state leaks into other tests: stub
        detection raises `RuntimeError`; `_keras()` sets `KERAS_BACKEND` to
        `numpy` when unset, keeps a preset value, and leaves an already
        imported Keras untouched; a missing Keras raises `ImportError` naming
        `synalinks[neural]`.

##### 10. `synalinks/src/modules/neural_networks/neural_network_test.py` (Create)

*   **Type / Scope**: unit tests.
*   **Proposed Changes**: starts with the skip guard of item 9. A program
    built with the functional API builds and runs (CUJ 1);
    `int`/`float`/`bool` fields → feature order; unsupported input field → `ValueError` at build;
    classification decoder returns the allowed value at the argmax;
    regression decoder returns one value per field, rounding `int` fields;
    an enum output given
    through `$ref` decodes; a weights-only change is used on the next call
    without a rebuild (spy on the adapter), an architecture change rebuilds;
    the description is the state variable's description; program
    `save`/`load` round trip restores identical records, and the first call
    after `load` validates through `build_network` (spy); `get_config` /
    `from_config` round trip; `training=True` appends one prediction, with
    the index of its sample; a missing input and an output that overflows
    each give `None` and append nothing.

##### 11. `docs/Synalinks API/Modules API/Neural Modules/index.md` and `docs/Synalinks API/Modules API/Neural Modules/NeuralNetwork module.md` (Create), `docs/Synalinks API/Modules API/index.md` (Modify) — Should

*   **Type / Scope**: documentation.
*   **Proposed Changes**: section index and the mkdocstrings page, whose
    directive is `::: synalinks.src.modules.neural_networks.neural_network`, following
    the existing Synthesis Modules pages; the Modules API index lists the new
    section.

##### 12. `mkdocs.yml` (Modify) — Should

*   **Type / Scope**: documentation navigation.
*   **Proposed Changes**: add the Neural Modules section under Modules API (PR
    2) and the `WeightSpaceProgrammer` page under Optimizers API (PR 3).

##### 13. `synalinks/api/**` and `synalinks/__init__.py` (Regenerate)

*   **Type / Scope**: generated public API.
*   **Proposed Changes**: run `./shell/api_gen.sh` after adding the exports in
    PR 2 and PR 3. Never edited by hand.

#### PR 3 — `WeightSpaceProgrammer`

##### 14. `synalinks/src/optimizers/weight_space_programmer.py` (Create)

*   **Type / Scope**: Python library module.
*   **Proposed Changes**:
    *   Data models exchanged with the agent:
        *   `FieldSpec(DataModel)`: `name: str`,
            `type: Literal["int", "float", "bool"]`.
        *   `OutputSpec(DataModel)`: `name: str`, `type: str`,
            `allowed_values: list | None`.
        *   `AgentInputs(DataModel)`: `description: str`,
            `architecture: str`, `weights: list[WeightRecord]`,
            `input_fields: list[FieldSpec]` in feature order,
            `output_fields: list[OutputSpec]` in output-index order (for
            classification, output unit i is `allowed_values[i]`),
            `parent_reward: float`, `max_evaluations: int`, `max_params: int`
            (the module's parameter limit).
        *   `AgentOutput(DataModel)`: `candidate_id: str`.
    *   `class _ProposalState`, created fresh at the start of every proposal:
        `x`, `y`, `variable`, `module`, `parent_reward: float`,
        `evaluation_count: int`, `candidates: dict[str, dict]`,
        `best_evaluated: tuple[str, float] | None`, `last_valid: str | None`,
        `lock: asyncio.Lock`.
    *   `@synalinks_export(["synalinks.WeightSpaceProgrammer",
        "synalinks.optimizers.WeightSpaceProgrammer"])`
        `class WeightSpaceProgrammer(Optimizer)` with `__init__(self, *,
        language_model=None, max_evaluations=10, max_iterations=30,
        timeout=60, name=None, description=None, **kwargs)`, passing `kwargs`
        to `Optimizer`. A given `language_model` is resolved with
        `synalinks.src.modules.language_models.get` and kept on
        `self.language_model`, so PR 1 counts it from `compile()`; `None` is
        kept as is, so `optimizers.get("weight_space_programmer")` can
        construct the class. Raises `ValueError` unless `max_evaluations` and
        `max_iterations` are non-negative ints and `timeout` is a positive
        number.
    *   `build(trainable_variables)`: maps each `KerasNetwork` variable
        (detected with `contains_schema` against the `KerasNetwork` schema)
        to the module in `self.program._flatten_modules()` whose `state` is
        that variable. The map is keyed by variable name and built under
        `tracking.no_automatic_dependency_tracking`, so the optimizer does
        not track program objects. Raises `ValueError` when there is no
        `KerasNetwork` variable, or when one has no owning module. Sets
        `self.built = True`. It builds no agent.
    *   `WSP_INSTRUCTIONS`, a module constant. The agent gets
        `get_default_instructions() + "\n\n" + WSP_INSTRUCTIONS`, because a
        non-empty `instructions` replaces the RLM's protocol text
        (`rlm_agent.py:987-993`). It states:
        *   the task: write weights for the network that maximize the
            reward;
        *   the contracts of `propose`, `evaluate` and `submit`, with the
            allowed layers read from `ALLOWED_LAYERS` and the parameter limit
            `inputs["max_params"]`;
        *   the per-proposal evaluation budget and the error `evaluate`
            returns once it is spent;
        *   that the REPL namespace persists between the snippets of one
            proposal but not between proposals (keep weights as NumPy arrays
            and the config as a dict);
        *   that tool arguments and results are JSON only (convert arrays
            with `.tolist()`);
        *   the ban on gradient descent and on any iterative or least-squares
            fitting, including fitting to made-up data;
        *   the Net2Net growth hint;
        *   that `submit(result={"candidate_id": ...})` ends the proposal.

        The text is frozen in this pull request and quoted in the experiment
        README.
    *   Host tools: two methods that read `self._proposal`, catch every
        exception and return `{"error": "<Type>: <message>"}` instead of
        raising, because `Tool.call` retries any exception three times
        (`tool.py:335-340`). The agent reaches them through two closures
        named `propose` and `evaluate`, created with the agent, each with a
        docstring that has an `Args:` entry and type hints, as `Tool`
        requires. Subclasses and tests call the methods.
        *   `async def _propose(self, architecture: str, weights: list[dict])
            -> dict`: calls `build_network` with the module's `input_size`,
            `output_size` and `max_params`. A valid candidate is stored with
            its architecture as `json.dumps(json.loads(architecture),
            sort_keys=True)` and its values rounded to float32, under the
            next id from `"c1"` to `"c64"` (a duplicate gets a new id); it
            becomes `last_valid`, and the method returns
            `{"candidate_id": ...}`. Once 64 candidates are stored (`"parent"`
            excluded) it refuses. Each failed validation and each refusal
            increments `rejected_candidates` and returns `{"error": ...}`.
        *   `async def _evaluate(self, candidate_id: str) -> dict`, in this
            order: an unknown id returns an error and costs nothing; a spent
            budget returns `{"error": "evaluation budget exhausted"}` and
            costs nothing; otherwise it increments `evaluation_count` and
            `evaluations_used`, then, under the lock, saves references to the
            variable's content fields, calls `variable.update(candidate)`,
            `predict_on_batch(x, training=False)` and `compute_reward(x, y,
            y_pred)`, and restores the saved content in `finally`. It appends
            the duration to `evaluate_seconds`, updates `best_evaluated`, and
            returns `{"reward": ..., "reward_by_class": ...}`, where
            `reward_by_class` groups the per-sample rewards by target with
            `_target_key` (`trainer.py:98`), keyed by the target's whole JSON
            (`'{"label": "low"}'`), and is omitted unless the module's output
            has one enum field. If the program raises, the
            variable is restored, the unit stays spent, and an error is
            returned.
    *   `propose_new_candidates(step, trainable_variables, x, y, y_pred,
        rewards, training)`: filters `trainable_variables` to the
        `KerasNetwork` ones, awaits `select_variable_name_to_update` on that
        list and maps the name back to its variable; creates `_ProposalState`
        with the parent's mean training reward and registers the parent as
        `candidate_id="parent"`; calls `_search(state)`; resolves the
        candidate (the returned id if it is stored → best evaluated → last
        valid); under the evaluation lock, calls `assign_candidate(variable,
        JsonDataModel(json=..., schema=...))`. When the choice is the parent
        the variable stays unchanged; when nothing is valid it stays
        unchanged and `failed_proposals` is incremented.
    *   `_search(state) -> str | None`: the only method that calls the LM.
        *   On its first call it builds the agent:
            `RecursiveLanguageModelAgent(data_model=AgentOutput,
            language_model=language_models.get(self.language_model),
            recursive=False, tools=[propose, evaluate], instructions=...,
            max_iterations=self.max_iterations, timeout=self.timeout)`, with
            no sandbox of its own, so its file tools stay off. `get(None)`
            falls back to the configured default LM and raises `ValueError`
            when there is none.
        *   It builds `AgentInputs`, creates
            `sandbox = MirageSandbox(timeout=self.timeout)` and sets
            `sandbox.envs["KERAS_BACKEND"] = "numpy"` (the constructor has no
            `envs` parameter), calls the agent with `sandbox=sandbox` and
            `training=False`, and closes the sandbox with
            `await sandbox.aclose()` in `finally`.
        *   It stores the trajectory in `self.last_trajectory`, adds the
            increase of the agent LM's `cumulated_calls` to `agent_turns`
            (this includes the RLM's closing call; counted in `finally`, so a
            failed agent call counts its turns too), and adds the number of
            `run_python_code` calls in the trajectory to `code_executions`.
        *   It returns the agent's `candidate_id`: the one passed to `submit`,
            or the one the RLM's closing call writes when iterations run out.
            If the agent call raises, it logs a warning, sets
            `last_trajectory` to `None` and returns `None`.
    *   Run state, reset in an overridden `on_train_begin` (which awaits the
        base method) and left out of `get_config`: the five cost counters
        `agent_turns`, `code_executions`, `evaluations_used`,
        `rejected_candidates` and `failed_proposals` (ints, reported as
        running totals), `last_trajectory` (the RLM messages of the last
        proposal only) and `evaluate_seconds` (the duration of each
        `evaluate` that ran the program).
    *   `optimize(...)`: `metrics = await super().optimize(...)`, then returns
        the metrics with the five cost counters added.
    *   `get_config` / `from_config`: the language model via
        `serialization_lib` (as `EvolutionaryOptimizer` does), or `None`,
        `max_evaluations`, `max_iterations`, `timeout`, base kwargs.

##### 15. `synalinks/src/optimizers/__init__.py` (Modify)

*   **Type / Scope**: optimizer registry.
*   **Proposed Changes**: import `WeightSpaceProgrammer` and add it to
    `ALL_OBJECTS`.

##### 16. `synalinks/src/optimizers/weight_space_programmer_test.py` (Create)

*   **Type / Scope**: unit and functional tests with a scripted mocked LM.
*   **Proposed Changes**:
    *   The module starts with the skip guard of item 9.
    *   Helper `scripted_agent(snippets: list[str], final_candidate_id=None)`
        in the test file: turns the snippets into the `side_effect` list of
        `litellm.acompletion` responses (one `run_python_code` tool call per
        snippet), following `rlm_agent_test.py`. Every response carries
        `"usage": {"prompt_tokens": 10, "completion_tokens": 5,
        "total_tokens": 15}`, without which no token metric moves. When
        `final_candidate_id` is given, the helper appends the structured
        response of the RLM's closing call. Snippets call only the host tools
        and `submit`, never `import keras`, so they do not need Keras inside
        the sandbox (the Apple-silicon microVM guest has none).
    *   Unit tests:
        *   **`evaluate`**: once `max_evaluations` calls have run the program,
            the next one returns the budget error without running it;
            `max_evaluations=0` rejects every call; an unknown id costs
            nothing; when `predict_on_batch` raises, the variable is
            restored, the unit stays spent and an error is returned;
            `evaluate` runs on the training `x` only (assert on the mocked
            `predict_on_batch` arguments); the parent can be evaluated as
            `"parent"` without being proposed.
        *   **`propose`**: a rejected call leaves `evaluations_used` at 0 and
            increments `rejected_candidates` (CUJ 3); a 65th candidate is
            refused and counted; a duplicate gets a new id; an exception
            raised inside `build_network` comes back as an error.
        *   **Agent inputs**: they contain no data rows and no labels, and
            list the output fields with their allowed values in output-index
            order.
        *   **Choosing the result**: a stored id from the closing call is
            assigned; an unknown one falls back to the best evaluated, then
            to the last valid candidate; with nothing valid the variable is
            unchanged and `failed_proposals` is 1; choosing `"parent"` leaves
            the variable unchanged and `failed_proposals` at 0; an agent call
            that raises falls back the same way.
        *   **The `_search` seam**: a test subclass whose `_search` returns a
            fixed id gets that candidate assigned through the same lock and
            fallback, and makes no LM call.
        *   **Run state**: after a scripted proposal, each of the five
            counters has its expected value, `last_trajectory` holds the
            agent's messages, and `on_train_begin` resets them.
        *   **Construction**: `__init__` rejects a negative budget, a non-int
            `max_iterations` and a non-positive `timeout`;
            `optimizers.get("weight_space_programmer")` returns an instance;
            a model-id string is resolved to a `LanguageModel`;
            `get_config` / `from_config` round trip.
        *   **`build`**: it raises without a `KerasNetwork` variable and when a
            variable has no owning module.
    *   Sandbox tests: in proposal 1 a snippet sets a REPL variable and
        writes a file, and in proposal 2 a snippet sees neither; a snippet
        cannot read a file that the test writes to its `tmp_path`, outside
        the sandbox's binds.
    *   Functional tests: CUJ 2 on XOR data with `compile()` →
        `fit(..., validation_data=..., minibatch_size=None)` and a scripted
        agent (`propose` a hand-written XOR network → `evaluate` →
        `submit`): the variable changed, the candidate population grew, the
        logs contain the reward and the five counters, and
        `OptimizerTotalTokens` is above zero. A second run, whose script
        proposes and evaluates a candidate but never calls `submit` and whose
        closing response names an unknown id, checks that the best evaluated
        candidate is assigned (CUJ 4).

##### 17. `docs/Synalinks API/Optimizers API/WeightSpaceProgrammer.md` (Create), `docs/Synalinks API/Optimizers API/index.md` (Modify) — Should

*   **Type / Scope**: documentation.
*   **Proposed Changes**: mkdocstrings page whose directive is
    `::: synalinks.src.optimizers.weight_space_programmer`, with a note that
    the agent cannot import Keras in the Apple-silicon microVM sandbox; the
    Optimizers API index lists the new page.

#### PR 4 — Experiment (hackathon branch only)

##### 18. `examples/weight_space_programming/README.md` (Create)

*   **Type / Scope**: experiment report.
*   **Proposed Changes**: the approach; the success criterion as fixed in
    this design before the runs, with a link to the commit that fixed it
    (the mean test accuracy of budget 25 over 3 seeds is at least 10 points
    above that of budget 0, and above that of random search with 25
    evaluations); the fixed parameters of item 19; the exact description
    text and `WSP_INSTRUCTIONS` given to the agent; the results table, plots
    and per-seed results; cost per run in US dollars and the euro conversion
    rate used for the cap; the snippets flagged by `report.py` and the
    outcome of their manual review; how the LM was used; the exact model
    ids; the Apple-silicon microVM limitation; and the commands to rerun
    every condition.

##### 19. `examples/weight_space_programming/task.py` (Create)

*   **Type / Scope**: experiment code shared by every script. The data is
    generated in the host process; this directory is not among the paths
    the sandbox binds.
*   **Proposed Changes**:
    *   **Data**: two concentric rings, radius 1.0 for label `"a"` and 2.0 for
        label `"b"`, with Gaussian radial noise σ = 0.25 and uniform angles;
        balanced classes; two features with uninformative names `x0` and
        `x1`. One data seed (0) is shared by every run; the run seed sets
        only the network's initialization and the random search.
    *   **Splits**: 200 train, 200 validation and 1,000 test rows.
    *   **Data models** for the features and the label.
    *   **Description** given to the agent, which names neither the
        features' meaning nor the rule: "Binary classification of points
        with two numeric features".
    *   **Starting network**: `Sequential([Input((2,), name="features"),
        Dense(8, activation="relu", name="hidden"), Dense(2,
        name="output")], name="network")`, 42
        parameters, Keras default initialization with the run's seed; the
        output is logits, decoded by argmax. `max_params` = 1,000, so
        candidates can grow to 1,000 parameters.
    *   **Program and reward**: `NeuralNetwork` in a functional program,
        `ExactMatch`.
    *   **LM settings**: `LanguageModel(model=<id>)`, with no temperature:
        reasoning models such as GPT-5.5 accept only their default;
        `max_iterations=30`, `timeout=60`. The final runs use
        `openai/gpt-5.5`.
    *   **Training**: `fit(x_train, y_train, validation_data=(x_val, y_val),
        batch_size=200, validation_batch_size=200, minibatch_size=None,
        epochs=1)`, so each run is one proposal and each child is scored on
        the whole validation split (the defaults would hold out 10% of `x`
        and score on 4 rows).
    *   **Test accuracy**: `evaluate(x_test, y_test, batch_size=1000)`.
        `fit` and `evaluate` average the means of their batches, so a short
        last batch would weigh as much as a full one; one batch per split
        keeps the logged validation reward and the test accuracy exact.

##### 20. `examples/weight_space_programming/run_rlm.py` (Create)

*   **Type / Scope**: experiment script.
*   **Proposed Changes**:
    *   Arguments: `--budget {0,10,25}`, `--seed`, `--model`,
        `--projected-cost` (US dollars per run, from the pilot) and
        `--cap-usd` (the €30 cap converted at the rate stated in the README).
    *   Cap check before training: it adds up the `cost` fields of the
        existing `results/rlm_*.json` and refuses to start when that sum
        plus `--projected-cost` exceeds `--cap-usd`. `BudgetStopping` is not
        used, because it cannot stop a run of one batch.
    *   Trains with `WeightSpaceProgrammer` and the settings of item 19.
    *   Writes the optimizer's `last_trajectory` to
        `results/trajectories/rlm_b<budget>_s<seed>.json`, and writes test
        accuracy, the five cost counters, tokens, cost in US dollars,
        `evaluate_seconds`, wall time and the model id to
        `results/rlm_b<budget>_s<seed>.json`.
    *   Reads the provider's API key from the environment variable named in
        the README.

##### 21. `examples/weight_space_programming/run_random_search.py` (Create)

*   **Type / Scope**: experiment script and baseline optimizer.
*   **Proposed Changes**: arguments `--budget {10,25}` and `--seed`. A
    `WeightSpaceProgrammer` subclass defined in this file overrides only
    `_search`: it samples `max_evaluations` Gaussian perturbations of the
    parent's weights (standard deviation 0.1, seeded with the run's seed),
    sends each through `_propose` and `_evaluate`, and returns the id of the
    best evaluated one; the parent is not evaluated. Validation, budget,
    scoring and fallback therefore run the same code as in the LM runs. It
    passes no `language_model` and never builds the agent. It uses the same
    splits, starting network and `fit` call as the LM runs, and writes
    `results/random_b<budget>_s<seed>.json`.

##### 22. `examples/weight_space_programming/run_backprop.py` (Create) — Should

*   **Type / Scope**: experiment script, separate process.
*   **Proposed Changes**: sets `KERAS_BACKEND=jax` before importing Keras;
    builds the starting network of item 19 and sets the weights that
    `task.starting_network(seed)` draws under NumPy, taken from a NumPy
    subprocess, because the same seed initializes differently under jax; trains it
    with Adam and sparse categorical cross-entropy from logits on the same
    200 training rows, full batch, for 500 epochs with no early stopping,
    once for each learning rate 1e-3, 3e-3 and 1e-2; keeps the rate with the
    best validation accuracy, the lowest rate on a tie; writes that rate and its test accuracy to
    `results/backprop_s<seed>.json`.

##### 23. `examples/weight_space_programming/report.py` (Create)

*   **Type / Scope**: experiment script.
*   **Proposed Changes**: reads every `results/*.json` and writes
    `results/summary.md`: mean ± standard deviation (ddof = 1) and per-seed
    test accuracy for each condition, cost per run, and the verdict on the
    success criterion ("above" means a higher mean). It writes two plots
    with matplotlib: test accuracy by condition with per-seed points, and
    cost per LM run. For each file in `results/trajectories/` (the list of
    RLM messages written by `run_rlm.py`) it lists in `summary.md` the code
    snippets that contain `grad`, `lstsq`, `optimize`, `fit(` or `epoch`,
    for manual review.

##### 24. `examples/weight_space_programming/results/` (Create)

*   **Type / Scope**: committed experiment outputs.
*   **Proposed Changes**: the JSON files, trajectories, `summary.md` and plots
    produced by the runs above.

##### 25. `README.md` (Modify, hackathon branch only)

*   **Type / Scope**: root README, read by the hackathon jury.
*   **Proposed Changes**: a section at the top with a one-paragraph summary
    of the approach, the results table copied from `results/summary.md`, how
    language models were used (the LM the optimizer calls, and the AI
    assistance used during development), the disclosure that Synalinks is
    the prior open-source building block with the list of files and pull
    requests this work adds, and a link to
    `examples/weight_space_programming/README.md`.

### Verification Plan

*   **Local environment**: `uv sync` fails on the author's Intel Mac
    (lancedb has no macOS x86_64 wheel), so tests run in a Linux container:
    `docker run --rm -it --privileged -v "$PWD":/work -w /work python:3.13
    bash -c "apt-get update && apt-get install -y fuse3 && pip install uv &&
    uv sync --extra neural && uv run pytest ..."`. The repository is mounted
    at `/work`, not under `/usr`, because the sandbox binds `/usr` read-only
    and would then expose `examples/`. If the container still cannot confine
    the sandbox, the sandbox tests count as verified only in fork CI.
*   **Unit and functional tests**: `uv run pytest synalinks/src/metrics
    synalinks/src/modules/neural_networks synalinks/src/optimizers -v`, then the full
    `./shell/test.sh` before each pull request.
*   **Warnings**: pytest turns every warning outside the ignored categories
    into an error (`filterwarnings` in `pyproject.toml` starts with
    `"error"` and ignores `DeprecationWarning`, `ImportWarning`,
    `RuntimeWarning`, `PendingDeprecationWarning`, `FutureWarning` and
    `UserWarning`). A warning of another category that Keras emits during
    the new tests is fixed, or filtered in that test, not in
    `pyproject.toml`.
*   **Static analysis and formatting**: `./shell/lint.sh`, and
    `uvx black --line-length 90` and `uvx ruff format` on the touched files
    only (`./shell/format.sh` reformats the whole repository).
*   **Public API**: `./shell/api_gen.sh` leaves no diff after the generated
    files are committed.
*   **Documentation**: `uv run zensical build --clean` builds with the new
    pages (`./shell/doc.sh` also regenerates the notebooks and starts a
    server).
*   **CI**: GitHub Actions is enabled on the fork (exdsgift/synalinks), and
    each pull request is first opened against the fork's `main`, the branch
    the test workflow runs on. The jobs show which (Python, platform) pairs
    install jax and which skip the new tests.
*   **Pilot run (smoke test)**: `run_rlm.py --budget 25 --seed 0` with the
    cheap model. It must finish and write its result file and trajectory.
    Its token counts, priced at the strong model's rates, project the cost
    of the full set; if the projection exceeds the cap, the full set runs on
    the cheap model. Its cost counts toward the cap. The durations in
    `evaluate_seconds`, and the imports, set `timeout`: above 30 s, `timeout`
    is raised.
*   **Experiment**: budgets 0 and 25 × 3 seeds (6 LM runs), random search
    with 25 evaluations × 3 seeds, backpropagation × 3 seeds, then
    `report.py`. Budget 10 × 3 seeds, with random search at 10, runs only if
    the cap, minus the spend of the pilot and of the 6 LM runs, covers 3
    more LM runs.

--------------------------------------------------------------------------------

*Drafted with the Elephant-Goldfish Model (EGM) review workflow.*
