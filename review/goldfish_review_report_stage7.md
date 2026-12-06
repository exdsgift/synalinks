# Goldfish Annotated Review Report

Status: resolved (2026-12-06). Author decisions: D1 b, D2 a, D3 b, D4 a, D5 a. Every PROPOSE FIX applied to the FeatureRange; the Detailed Implementation Plan was aligned with the decisions. D3 b was implemented as "keep what the base `on_batch_end` left" (the best candidate so far), because `best_candidates` is promoted only at epoch end, so a random member of it is not available during epoch 0. Stage 6 #9 (no `--no-probe` mechanism) closed by a new `use_probe=True` parameter.

**Target:** `docs/designs/weight_space_programming.md` (lines 1-624, FeatureRange)
**Source:** `critic_report.md` (Stage 7, round 1; egm-design, egm-structural, egm-style)

Findings that make the same point are merged into one item (R1-R22). Each item lists the finding ids it covers and the Stage 5/6 findings its fix also closes. Five items change the architecture or the experiment, so their fix depends on an author decision (D1-D5, at the end). Every other PROPOSE FIX is a text edit that follows from code or research the reviewers could read.

## Prioritized Findings & AI Suggestions

### [R1] [`egm-design`, `egm-style`] - Severity: Blocker
*   **Covers:** design-1-1, style-1-1 (also Stage 6 #8)
*   **Affected Scope:** [Lines 303-305](../../../docs/designs/weight_space_programming.md#L303-L305) (Changed existing files), 459-469 (Alternative C), 577-579 (Install size), 619-621 (Future Improvements)
*   **Discrepancy Description:** the doc says JAX and SciPy "come with" Keras. Keras does not declare them, and `import keras` on the NumPy backend fails without them.
*   **Rationale:** an implementer who adds only `keras` ships a broken install.
*   ***AI Suggestion:*** PROPOSE FIX (the dependency kind depends on **D1**)
*   ***Justification:*** confirmed by `keras-facts.md` §1 (a fresh venv fails on scipy, then on jax) and by `uv.lock` (Keras 3.15.1 declares neither). The same section adds a fact the doc does not have:
    *   the newest jaxlib with an Intel macOS wheel is 0.4.38;
    *   jaxlib has no Intel macOS wheel at all for Python 3.14, which Synalinks supports.
*   ***Proposed Edit:***
    *   **Location:** the `pyproject.toml` bullet (303-305).
    *   **Change:** "`pyproject.toml`: adds `keras>=3.16.0,<4`, `jax` and `scipy` to {D1: the runtime dependencies | a `neural` extra}. Keras does not declare jax or scipy, but its NumPy backend imports both at module level, so `import keras` fails without them. jaxlib has no wheel for some supported pairs. On Intel macOS the newest wheel is 0.4.38, and there is none for Python 3.14. The pull request lists every (Python, platform) pair without a wheel."
    *   **Install size (577-579):** state the real footprint (jaxlib about 427 MB, scipy 75 MB, keras 8 MB) and who pays it under D1.
    *   **Alternative C and Future Improvements:** rewrite them to match D1, with a concrete trade-off in place of a plain deferral to #390 (see R8).

### [R2] [`egm-design`] - Severity: Major
*   **Covers:** design-1-2 (also part of Stage 6 #2)
*   **Affected Scope:** [Lines 389-400](../../../docs/designs/weight_space_programming.md#L389-L400) (Sandbox), 406-413 (What crosses), 117-120
*   **Discrepancy Description:** one optimizer-owned sandbox is reused on every call. Its REPL namespace and `/work` files persist across proposals, and a supplied sandbox also turns on the file tools.
*   **Rationale:** this breaks the decision that no agent-written text crosses proposals.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** verified in `rlm_agent.py`:
    *   `:1412-1423`: a sandbox passed to the constructor is reused, and the comment says it keeps "REPL state alive across calls";
    *   `:979-981` and `:1425-1428`: a constructor sandbox turns on the file tools;
    *   `_begin_call(..., sandbox=None)`: a per-call sandbox takes precedence over the constructor one.

    Only one design keeps the ticket 09 decision intact, so this is not an author choice.
*   ***Proposed Edit:***
    *   **Location:** step 5, Sandbox.
    *   **Change:** "For each proposal the optimizer creates a new `MirageSandbox` with `envs["KERAS_BACKEND"] = "numpy"` and `timeout=timeout`, and passes it to the agent call. The agent is built without a sandbox of its own, so the RLM's file tools stay off. Within one proposal the REPL namespace persists from one snippet to the next, so the agent can keep weights as NumPy arrays. Nothing persists from one proposal to the next."
    *   **"What crosses":** add "each proposal runs in a new sandbox".
    *   **Test (added to the plan later, in Stage 9):** proposal 1 sets a variable and writes a file, and proposal 2 sees neither.

### [R3] [`egm-design`] - Severity: Major
*   **Covers:** design-1-3 (also Stage 5 C4)
*   **Affected Scope:** [Lines 49-53](../../../docs/designs/weight_space_programming.md#L49-L53), 289-293, 406-410
*   **Discrepancy Description:** in epoch 0 the base `on_batch_begin` writes a seed candidate back into the variable at every batch. With one seed and one epoch, every proposal starts from the initial network.
*   **Rationale:** the claims "the network crosses from one proposal to the next" and "the loop applies unchanged" are false as written. The experiment would measure independent restarts with best-of-N selection.
*   ***AI Suggestion:*** PROPOSE FIX (the direction depends on **D3**)
*   ***Justification:* the finding holds, with one correction.**
    *   It holds: `optimizer.py:514-524` restarts from `random.choice(seed_candidates)` when `epoch == 0`.
    *   The correction: `EvolutionaryOptimizer` does **not** avoid this. Its override also restarts from seeds in epoch 0 (`evolutionary_optimizer.py:139-147`) and only changes how it selects in later epochs. Epoch 0 as seed exploration is therefore the framework's convention, and any fix either follows it or departs from it on purpose.
*   ***Proposed Edit:*** depends on D3. In every case, the claims at lines 50-53 and 408-410 are rewritten to say what actually happens.

### [R4] [`egm-design`, `egm-style`] - Severity: Major
*   **Covers:** design-1-4, style-1-30, and the `recursive` part of design-1-12 (also Stage 5 Z3, Z12, Z13; Stage 6 #3)
*   **Affected Scope:** [Lines 89-91](../../../docs/designs/weight_space_programming.md#L89-L91) (G5), 289-293, 306-310, 401-404
*   **Discrepancy Description:** two separate problems:
    *   (a) metrics collect their language models at `compile()`, but the agent is created later in `build()`, so the `Optimizer*` metrics would read 0;
    *   (b) `optimize()` returns only `program.compute_metrics`, so the counters have no channel to the logs.
*   **Rationale:** G5 cannot be met.
*   ***AI Suggestion:*** PROPOSE FIX. ⚠ This changes the public interface: the constructor loses `sub_language_model`.
*   ***Justification:*** verified at `trainer.py:267-272` and `lm_metrics.py:137-140`. `_collect_language_models` already reads `language_model` and `sub_language_model` on each holder.
    *   **Fix for (a):** add `program.optimizer` itself as a holder. Every optimizer's LM then counts, OMEGA's included, and the agent reuses that same LM instance.
    *   **Why drop the sub-LM:** `recursive=True` (the RLM default) adds sub-LM calls that are uncapped by the budget and resolved to a separate LM instance. `recursive=False` removes both problems. The "cheap and strong pair" from ticket 04 means development versus final runs, not agent versus sub-LM, so nothing in the design needs a second LM.
*   ***Proposed Edit:***
    *   **`metrics_utils.py` bullet:** "`model_holders` also returns `program.optimizer` when one is compiled, so every optimizer's `language_model` is counted from `compile()` onwards. The `WeightSpaceProgrammer` builds its agent with that same LM instance."
    *   **Component 4:** "overrides `__init__`, `build`, `propose_new_candidates`, `optimize` (it calls the base method and adds the cost counters to the metrics dict it returns), `get_config` and `from_config`" (plus `on_batch_begin` if D3 = b).
    *   **Constructor and step 6:** drop `sub_language_model`. The agent runs with `recursive=False`, and step 6 says the counters reach the logs through `optimize`'s return value.
    *   **"never counted" (308-309):** soften it to "not counted unless the optimizer shares an LM instance with the program".

### [R5] [`egm-design`] - Severity: Major
*   **Covers:** design-1-5 (also Stage 5 C3)
*   **Affected Scope:** [Lines 234-242](../../../docs/designs/weight_space_programming.md#L234-L242), 78-82, 573-576
*   **Discrepancy Description:** `build_network` deserializes the network, and so allocates its weights, before checking `count_params()`. A free `propose` call with `Dense(units=2**31)` can exhaust host memory.
*   **Rationale:** an untrusted input reaches allocation before the size check.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:* the parameter count can be computed from the config alone.** The allowlist is small and fixed, so every allowlisted layer can carry a parameter formula. A layer without a formula is then simply not allowlisted. This needs no subprocess or memory limit.
*   ***Proposed Edit:***
    *   **New check order for `build_network`:**
        1.  the JSON parses and is at most 64 KB;
        2.  the allowlist walk passes (R6);
        3.  the parameter count computed from the config, with per-layer formulas, is at most `max_params`;
        4.  the weight values number at most `max_params`;
        5.  only then deserialize under `SafeModeScope(True)`, and check paths, shapes, I/O sizes and a finite forward pass.
    *   **Candidate store:** cap it at 64 candidates per proposal. A `propose` call past the cap returns an error.
    *   **G3:** "before they consume an evaluation or allocate a network".

### [R6] [`egm-design`, `egm-style`] - Severity: Major
*   **Covers:** design-1-6, style-1-26 (also the allowlist bug found in Stage 5)
*   **Affected Scope:** [Lines 228-237](../../../docs/designs/weight_space_programming.md#L228-L237), 545-546
*   **Discrepancy Description:** the allowlist names only layer classes. A Keras config also nests `DTypePolicy`, initializers, regularizers, constraints and `{"class_name": "function"}` activation references. Checking only the layer entries lets those through unchecked. Checking every `class_name` against the layer list rejects every real config.
*   **Rationale:** both readings are wrong, and "for example … and similar" leaves a security list open-ended.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** this is the bug already found in Stage 5. There is one defensible fix.
*   ***Proposed Edit:*** replace the `ALLOWED_LAYERS` bullet with:
    *   "**Allowlists.** `build_network` walks the config recursively. Every object with a `class_name` must be in the allowlist for its kind, and its `module`, when present, must start with `keras`:
        *   **layers:** `InputLayer`, `Dense`, `Conv1D`, `MaxPooling1D`, `AveragePooling1D`, `GlobalAveragePooling1D`, `Flatten`, `Reshape`, `Dropout`, `BatchNormalization`, `LayerNormalization`, `Activation`, `ReLU`;
        *   **containers:** `Functional`, `Sequential`;
        *   **dtype policies:** `DTypePolicy`;
        *   **initializers:** the built-in Keras initializers;
        *   **activations:** named strings only.

        A `"function"` or `"__lambda__"` reference is refused."
    *   Mention the `__keras_tensor__` entries that Functional configs contain as structure the walk understands.
    *   **Tests (Stage 9):** a stock Dense config with its default initializers passes, and a `"function"` activation reference fails.

### [R7] [`egm-design`, `egm-style`] - Severity: Major
*   **Covers:** design-1-7, style-1-2 (also Stage 5 C2/Z14, Stage 6 #7)
*   **Affected Scope:** [Lines 297-302](../../../docs/designs/weight_space_programming.md#L297-L302), 589-592
*   **Discrepancy Description:** `setdefault("KERAS_BACKEND", "numpy")` at `import synalinks` changes Keras behaviour for existing users:
    *   it overrides the backend chosen in `~/.keras/keras.json`;
    *   Keras `fit()` then raises `NotImplementedError`;
    *   child processes inherit the variable.

    The Rollout section says nothing changes.
*   **Rationale:** an undeclared behaviour change.
*   ***AI Suggestion:*** PROPOSE FIX (the direction depends on **D2**)
*   ***Justification:*** confirmed by `keras-facts.md` §2. Without `KERAS_BACKEND`, a default `keras.json` selects TensorFlow (`backend/config.py:17`), which is why some default is needed at all.
*   ***Proposed Edit:*** depends on D2. In both cases the Rollout bullet lists the effect, and the doc says what `NeuralNetwork` does on a backend other than NumPy (inference works on any backend).

### [R8] [`egm-design`, `egm-structural`] - Severity: Major
*   **Covers:** design-1-8, structural-1-5, structural-1-18 (also Stage 5 Z7)
*   **Affected Scope:** [Lines 121-122](../../../docs/designs/weight_space_programming.md#L121-L122), 228-239, 367-378, 459-469
*   **Discrepancy Description:** Alternative C defers to a decision settled in #390, while other settled points of #390 are overridden without comment.
*   **Rationale:** the Alternatives Rule requires a traceable reason for each rejection.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** checked against `issue-390.md`: lines 37, 63, 84, 86, 108, 111, 128, 129 and 133.
*   ***Proposed Edit:*** add an H3 "Deviations from #390" at the end of the Technical Plan, as a table with columns *#390 says / this design does / why*:
    1.  **Layer set.** #390: "No restriction to a known-good layer set". This design: allowlists (R6). Why: safe mode refuses only bytecode lambdas, and the TFSMLayer and StringLookup advisories are still open.
    2.  **What `evaluate` returns.** #390: the mean reward plus the worst samples. This design: the mean reward plus the mean reward per class. Why: with binary labels, per-sample rewards reveal the labels.
    3.  **Sandbox contents.** #390: the best and worst predictions go into the sandbox. This design: no labelled data in the sandbox. Why: it keeps the budget meaningful.
    4.  **A missing weight path.** #390: it means "initialize this new layer". This design: it is rejected, because path sets must be equal. Why: every weight is explicit, and the agent initializes new layers itself (for example with Net2Net growth).
    5.  **`disable_keras_backend()`.** #390: removed. This design: kept and detected. Why: changing the keras-tuner integration is outside the three pieces.
    6.  **Where `KERAS_BACKEND` is set.** #390: `synalinks/__init__.py`. This design: per D2.
    7.  **Name.** #390: `RLMOptimizer`, open to proposals. This design: `WeightSpaceProgrammer`. Why: it names what is trained, not the scaffold.
    8.  **Experiment.** #390: fix a broken unit. This design: a synthetic task with a pre-registered criterion. Why: it answers the memorized-priors critique.
    9.  **Dependencies.** #390: Keras only. This design: Keras + jax + scipy (R1, D1).

    Also:
    *   **Alternative C:** give a concrete trade-off in place of the deferral.
    *   **Alternative N (one line):** "Single structured Generator call per proposal (OMEGA style): rejected because it cannot evaluate candidates before submitting, and #390 chose an RLM agent."

### [R9] [`egm-design`, `egm-style`] - Severity: Major
*   **Covers:** design-1-9, style-1-6
*   **Affected Scope:** [Lines 83-88](../../../docs/designs/weight_space_programming.md#L83-L88) (G4), 95-99 (G7), 168-169, 346-350, 393-395, 411-413
*   **Discrepancy Description:** `evaluate` is not the only scored feedback: the agent also gets the parent's training reward, and the outer loop selects on validation. The budget's unit (per proposal) is never stated, so the paper's per-run budget is compared as if it had the same unit. "Equal budget" is undefined, and budget 0 is not zero feedback.
*   **Rationale:** the experiment's main variable is ambiguous.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `max_evaluations` resets for each proposal (lines 322 and 342). A run therefore spends proposals × B evaluations, which is 5 × B in the experiment.
*   ***Proposed Edit:***
    *   **G4:** add "`max_evaluations` is a per-proposal budget".
    *   **G7:** add "total evaluations per run = proposals × budget, so 0, 50 and 125 in the experiment. Random search gets the same total number of evaluations".
    *   **Line 394:** "the only scored feedback inside a proposal is `evaluate`. The agent also receives the parent's mean training reward, and the outer loop keeps candidates by validation reward. Budget 0 therefore means no evaluations inside a proposal; outer selection still applies."

### [R10] [`egm-design`, `egm-style`] - Severity: Major
*   **Covers:** design-1-10, style-1-11 (also Stage 6 #4)
*   **Affected Scope:** [Lines 389-396](../../../docs/designs/weight_space_programming.md#L389-L396), 14, 103-105
*   **Discrepancy Description:** keeping labels out of the sandbox does not enforce "no fitting" or "no gradients":
    *   JAX is importable in the sandbox;
    *   the experiment's description text is not fixed;
    *   the sandbox binds site-packages and `PYTHONPATH` read-only, so a data generator placed on those paths would be readable.
*   **Rationale:** the guarantee is overstated, and one condition (the description text) is left open.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** verified at `mirage_sandbox.py:1700-1743` (the bind list). The no-fitting rule copied from the original (`wsp-papers.md` §1.2) forbids "any fitting of weights to data".
*   ***Proposed Edit:***
    *   **Line 395:** replace "also enforces the original report's rule" with "prevents fitting weights to the labelled training rows".
    *   Add the rule itself: "The agent's instructions forbid gradient descent and any iterative or least-squares fitting, including fitting to data the agent makes up. The experiment scans every trajectory for `grad`, `lstsq`, `scipy.optimize` and training loops, and reports violations per run."
    *   **G7:** "the description given to the agent is fixed before the runs, published with the results, and names neither the features nor the rule".
    *   **Data:** the experiment generates its data in the host process, from a module outside every path the sandbox binds.
    *   **Test (Stage 9):** reading the dataset path from inside the sandbox fails.

### [R11] [`egm-design`] - Severity: Major
*   **Covers:** design-1-11 (also Stage 6 #10; the timeout part of Stage 5 C7)
*   **Affected Scope:** [Lines 338-341](../../../docs/designs/weight_space_programming.md#L338-L341), 367-372, 383-388, 417-420, 584-586
*   **Discrepancy Description:** the doc does not handle these cases:
    *   in a program that also contains LM modules, `evaluate` pays for their inference outside the budget;
    *   other trainable variables are never optimized;
    *   the effective timeout is the supplied sandbox's 300 s, not 60 s;
    *   if `evaluate` times out, its restore can run after the final assignment.
*   **Rationale:** mixed programs, the timeout and a race are all left undefined.
*   ***AI Suggestion:*** PROPOSE FIX. ⚠ This adds one constructor parameter.
*   ***Justification:* the timeout and the race.**
    *   The timeout is verified: `sandbox.py:590` sets `DEFAULT_TIMEOUT = 300.0`, and RLM `timeout=60` applies only to sandboxes the agent builds itself (`rlm_agent.py:1421-1423`).
    *   The race fix costs one line: take the same lock before assigning.
*   ***Proposed Edit:***
    *   **New Non-Goal:** "Programs that combine a `NeuralNetwork` with other trainable variables or LM modules. The optimizer only updates `KerasNetwork` variables, and the inference cost of LM modules during `evaluate` is counted as inference."
    *   **Constructor:** add `timeout=60`, applied to each per-proposal sandbox (R2) and to the agent.
    *   **Step 4:** "the optimizer takes the evaluation lock before it assigns the chosen candidate, so a late `evaluate` restore cannot overwrite it".

### [R12] [`egm-design`, `egm-style`] - Severity: Major
*   **Covers:** design-1-12, style-1-8
*   **Affected Scope:** [Line 99](../../../docs/designs/weight_space_programming.md#L99), 135-137, 401-404, 554, 587-588
*   **Discrepancy Description:** the doc gives no cost formula and no hard cap. €30 is called a cap in three places and an order-of-magnitude estimate in a fourth. The pilot has no fallback.
*   **Rationale:** the budget is not enforceable.
*   ***AI Suggestion:*** PROPOSE FIX. ⚠ The fallback order is a proposal, so change it if you prefer another.
*   ***Justification:*** `BudgetStopping(max_cost=…)` already exists (`callbacks/budget_stopping.py`). It finds the LMs through `_collect_language_models`, so it sees the optimizer's LM once R4 is applied.
*   ***Proposed Edit:***
    *   **NFR Cost:** "€30 is a hard cap. One proposal costs at most `max_iterations` agent turns plus one formatting call (`recursive=False`, so no sub-LM calls). Every LM run uses `BudgetStopping(max_cost=…)` with its share of the cap. If the pilot projects more than €30, the full set runs on the cheap model. If that still exceeds the cap, the no-`probe` ablation is dropped first."
    *   **Open Question (135):** only the per-run cost remains open.

### [R13] [`egm-design`] - Severity: Major
*   **Covers:** design-1-13 (also Stage 5 Z2)
*   **Affected Scope:** [Lines 234-235](../../../docs/designs/weight_space_programming.md#L234-L235), 270-281, 346-348, 360-362
*   **Discrepancy Description:** the doc defines no way for the optimizer to get `input_size`, `output_size`, `max_params` and the field names, which live on the module. It also never says that `call` re-validates through `build_network` after `Program.load`.
*   **Rationale:** the optimizer↔module interface is undefined, and a default value would silently bypass the size limit.
*   ***AI Suggestion:*** PROPOSE FIX (the mechanism depends on **D4**)
*   ***Justification:*** the earlier stages and this one all report the same gap.
*   ***Proposed Edit:***
    *   depends on D4;
    *   in both cases add: "`NeuralNetwork` validates through `build_network` on every rebuild, including the first call after `Program.load`."

### [R14] [`egm-structural`, `egm-style`] - Severity: Major
*   **Covers:** structural-1-1, style-1-9, style-1-33, design-1-N12
*   **Affected Scope:** [Lines 415-432](../../../docs/designs/weight_space_programming.md#L415-L432), 580-588
*   **Discrepancy Description:** there is no Risks & Mitigations section. Several risks have no mitigation: the snippet timeout, jaxlib wheels, the microVM, and a cost overrun.
*   **Rationale:** the standard asks for each risk with its mitigation.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** the feature-spec standard lists Risks & Mitigations as a required area.
*   ***Proposed Edit:*** promote "Risks found while planning" to an H2 "Risks and Mitigations", placed after Alternatives, with one mitigation per risk:
    *   **Timeout:** the explicit `timeout` (R11). The pilot records `evaluate` wall time and per-snippet Keras and JAX import time. Above 30 s, raise `timeout` or reduce the batch.
    *   **Wheels:** the R1 release gate.
    *   **microVM:** documented in the `NeuralNetwork` docstring and the experiment README. The experiment runs on Linux.
    *   **Cost overrun:** R12.
    *   **Keras stub in tests** and **Storage size:** unchanged.

### [R15] [`egm-structural`, `egm-style`] - Severity: Major
*   **Covers:** structural-1-2, the heading part of style-1-38
*   **Affected Scope:** [Lines 594-621](../../../docs/designs/weight_space_programming.md#L594-L621)
*   **Discrepancy Description:** Additional Resources and Future Improvements are H3s, so they sit under Non-Functional Requirements.
*   **Rationale:** this misleads any generated table of contents.
*   ***AI Suggestion:*** CONTEST
*   ***Justification:*** the plugin's own design-doc template puts both headings at H3 right after `## Non-Functional Requirements` (`skills/egm-draft/references/design_doc.md:121,130`). The doc follows the template that the review standard is paired with. Changing it would diverge from every other EGM design doc.
*   ***Proposed Edit:*** none.

### [R16] [`egm-structural`, `egm-style`, `egm-design`] - Severity: Major
*   **Covers:** structural-1-3, style-1-7, design-1-N7, style-1-13
*   **Affected Scope:** [Lines 95-99](../../../docs/designs/weight_space_programming.md#L95-L99), 132-134, 25-26, 130
*   **Discrepancy Description:** G7 says the success criterion is fixed before the runs, but it does not state it. The criterion appears only at line 922, and "10-point gain" has no unit.
*   **Rationale:** a reader cannot check G7.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** the criterion is already decided (ticket 08), so it only needs to move into G7.
*   ***Proposed Edit:***
    *   **G7:** "Success criterion, fixed before the runs: budget 25 beats budget 0 by at least 10 points of test accuracy (mean over 3 seeds) and beats random search at the same total number of evaluations. Any other outcome is reported as negative or inconclusive, with per-seed results."
    *   **Lines 26 and 130:** "helps" becomes "raises test accuracy".

### [R17] [`egm-structural`, `egm-style`] - Severity: Major
*   **Covers:** structural-1-4, style-1-12, structural-1-17
*   **Affected Scope:** [Lines 117-120](../../../docs/designs/weight_space_programming.md#L117-L120), 143-145, 406-413, 527-536, 617-618
*   **Discrepancy Description:** memory across proposals is discussed in five places. The Open Question still leaves "agent-written notes as an ablation" open, while the Non-Goal and Alternative J reject agent-written text.
*   **Rationale:** a reader cannot tell what is decided.
*   ***AI Suggestion:*** PROPOSE FIX (the direction depends on **D5**)
*   ***Justification:* two records disagree on the decision.**
    *   Ticket 09 rules out agent-written text across proposals.
    *   The map's "Not yet specified" section still lists "agent-written notes, as an ablation" as an option after the pilot.

    Only the author can say which one stands.
*   ***Proposed Edit:***
    *   **Single home:** the "What crosses" section holds the decision. The Non-Goal and Alternative J refer to it, and the Open Question and Future Improvements match D5.
    *   **Other duplicates:**
        *   remove the loader fix from Open Questions (it is a decision);
        *   keep the jaxlib size only in the Install size bullet;
        *   make the Keras-free Non-Goal one line that refers to Future Improvements.

### [R18] [`egm-structural`, `egm-style`] - Severity: Major
*   **Covers:** structural-1-6, the URL part of style-1-38
*   **Affected Scope:** [Lines 600-601](../../../docs/designs/weight_space_programming.md#L600-L601), 39-40
*   **Discrepancy Description:** the original report has no URL.
*   **Rationale:** the doc's most important citation cannot be followed.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** the URL is in `wsp-papers.md` §1.
*   ***Proposed Edit:*** "Original report: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (blog post, 2 November 2026) and its logs: …". Also pin the `optimize` line citation to commit `e57725a`.

### [R19] [`egm-style`] - Severity: Major
*   **Covers:** style-1-3
*   **Affected Scope:** [Line 305](../../../docs/designs/weight_space_programming.md#L305)
*   **Discrepancy Description:** "Versions before 3.11.3 carry known safe-mode CVEs" implies that 3.16.0 has none.
*   **Rationale:** the security claim is overstated.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `keras-facts.md` §3 lists GHSA-h9wx-xjg7-vr2f (TFSMLayer, to be treated as open on 3.16.0) and CVE-2025-12058 (StringLookup, no fix listed).
*   ***Proposed Edit:*** "3.16.0 includes the fixes for the config and `.h5` advisories up to 3.11.3. The open TFSMLayer and StringLookup advisories are covered by the allowlists, not by the version pin."

### [R20] [`egm-style`] - Severity: Major
*   **Covers:** style-1-4, style-1-14
*   **Affected Scope:** [Lines 38-47](../../../docs/designs/weight_space_programming.md#L38-L47)
*   **Discrepancy Description:** "shows … useful weights" overclaims. The results are also attributed to the wrong setup:
    *   the policy repair and MinAtar results used no tools and a single reply;
    *   "planted faults" comes from a follow-up paper, not from the original report.
*   **Rationale:** the claim goes further than its source.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `wsp-papers.md` §1 and its experiment table, rows 4-6.
*   ***Proposed Edit:*** replace lines 38-47 with:
    > The original report ("Sparks of Weight-Space Programming", a blog post of 2 November 2026) presents early evidence that a general-purpose LM can read and write network weights. Its budgeted result is a 9x9 Go policy written from scratch. The LM wrote Python in a sandbox without network access, and forward passes were counted against a host-side budget of 0, 10, 25 or 50 per run. Other results, such as repairing a failing Kinetix policy and writing MinAtar policies from zero, used no tools and a single reply. A critique published as an arXiv preprint (arXiv 2611.08070) argues that much of the LM's "reading" of weights comes from memorized dataset priors, and that editing gains may come from search rather than understanding. This design must therefore measure the effect of the evaluation budget on a task generated for this experiment, whose description names neither the features nor the rule.

### [R21] [`egm-style`] - Severity: Major
*   **Covers:** style-1-5
*   **Affected Scope:** [Lines 95-96](../../../docs/designs/weight_space_programming.md#L95-L96) (and line 45, handled in R20)
*   **Discrepancy Description:** "a synthetic task that no LM can know from memory" is absolute. Two-dimensional synthetic tasks are exactly where LM priors are strongest.
*   **Rationale:** the claim cannot be verified as worded.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** the protection comes from what the agent is told (R10), not from the task's shape. The experiment's two-ring dataset is a well-known shape.
*   ***Proposed Edit:*** G7: "on a synthetic task generated for this experiment, whose description names neither the features nor the rule".

### [R22] [`egm-style`] - Severity: Major
*   **Covers:** style-1-10 (also Stage 6 #13; the failed-step counter from Stage 5 C7)
*   **Affected Scope:** "proposal" at lines 20, 26, 50, 90, 117, 138, 191, 321, 338, 386-388, 402, 463, 579
*   **Discrepancy Description:** "proposal" is used in three senses: the issue, one `propose_new_candidates` call, and a rejected `propose` call. "Failed proposal" is a fourth term with no counter. Lines 387-388 also say the base class records failed proposals, which it does not.
*   **Rationale:** an ambiguous term, plus one incorrect claim.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** `optimizer.py:671-675` shows that the base class only skips re-scoring an unchanged variable ("the parent's measurement then stands"). It keeps no record.
*   ***Proposed Edit:***
    *   "issue #390" for the issue;
    *   "proposal" only for one `propose_new_candidates` step;
    *   "rejected candidate" for an invalid `propose` call;
    *   G5's counters become `agent_turns`, `code_executions`, `evaluations_used`, `rejected_candidates` and `failed_proposals`;
    *   **lines 387-388:** "the variable stays unchanged, so the base class does not score it a second time, and the optimizer counts the step in `failed_proposals`".
    *   Add "Proposal" and "Rejected candidate" to `CONTEXT.md`.

### Nits

**PROPOSE FIX (applied in passing, one sentence each):**
*   **design-1-N1:** keep a reference to the last weights list and compare with `is` (no `id()`), and state the fresh-object rule as a requirement (also style-1-29).
*   **design-1-N2, style-1-27:** note that `SafeModeScope` is private Keras API (`keras.src.saving.serialization_lib`), guarded by an `in_safe_mode()` assertion and a version-pinned test.
*   **design-1-N3:** weights are always float32, whatever `floatx` is; `propose` rejects non-finite values.
*   **design-1-N4:** `architecture` is produced by `serialize_keras_object` and normalized with sorted keys.
*   **design-1-N5:** the parent is registered in the store as `candidate_id="parent"` at proposal start (also Stage 6 #15). A patch keeps the base records whose paths exist in the new architecture, then applies the given records.
*   **design-1-N8, structural-1-7, style-1-24:** "changes these existing files" (see the plan for the full list). Use "components" instead of "modules", the diagram edge `to_variable`, and separate NeuralNetwork and KerasNetwork nodes.
*   **design-1-N9, style-1-21:** "a cheap model for development and the smoke test, and a strong model for the final runs; each run uses one LM".
*   **design-1-N10:** output index i is the i-th allowed value in schema order; reordering the enum invalidates a trained network.
*   **design-1-N11:** one sentence: the agent gets no unlabelled training x either, because combined with aggregate scores it would let the agent reconstruct labels.
*   **structural-1-8:** in the sequence diagram, `submit` becomes a note ("RLM built-in"), parent validation scoring and `y_pred` are added, and `probe`/`evaluate` go inside `opt` blocks.
*   **structural-1-10, style-1-23:** CUJ 5 says "an API key for the chosen provider (variable named in the README)" and "the repository that holds the experiment".
*   **structural-1-15:** add a citation link for the critique and for Net2Net (Chen et al., arXiv 1511.05641).
*   **Wording fixes:**
    *   style-1-15: "easy to void" → "the budget no longer bounds the scored feedback";
    *   style-1-16: a heading that is not circular;
    *   style-1-17: "names the field and the problem";
    *   style-1-18: "consume an evaluation";
    *   style-1-19: G6 covers G1-G5;
    *   style-1-20: "editing is not measured";
    *   style-1-22: "the value at the argmax" and the population rule;
    *   style-1-25: "the only library file added by this design that imports Keras";
    *   style-1-28: "no field is dict-valued; `weights` is a list of records" (also Stage 6 #5);
    *   style-1-31: `max_probe_rows` (default 256);
    *   style-1-32: "per-sample rewards";
    *   style-1-35: Alternative E's Pros;
    *   style-1-36: "its trainable instructions";
    *   style-1-37: "every leaf" and "a no-LM search baseline at the same total evaluations".

**DECLINE (recorded, not fixed):**
*   **design-1-N6:** `out_mask_json` copy cost. It is bounded by `max_params` × population, and the pilot measures it.
*   **structural-1-9:** Open Questions placement follows the template. The forward references are minor; the loader item moves out under R17.
*   **structural-1-12:** goal IDs are kept, because reviewers cite them.
*   **structural-1-13:** bold-lead formatting.
*   **structural-1-14:** heading case.
*   **structural-1-16:** Alternative I bundles two options.
*   **style-1-34:** filler words, fixed only where the text is touched anyway.

**CONTEST:**
*   **structural-1-11:** section names. "The Problem" and "Technical Plan (Architecture)" are the template's own headings (`skills/egm-draft/references/design_doc.md:16,75`).

## Author decisions

Each option lists how it works, its trade-off, and when it fails. The options are not ranked.

**D1: Dependency kind** (R1)
*   **a) Hard dependency, as in ticket 05.**
    *   How it works: `keras`, `jax` and `scipy` go in the runtime dependencies.
    *   Trade-off: one install path, matching #390. Every user installs about 510 MB.
    *   When it fails: on a supported (Python, platform) pair with no jaxlib wheel (Intel macOS on Python 3.14), `pip install synalinks` itself fails, even for users who never use networks.
*   **b) Optional extra `synalinks[neural]`.**
    *   How it works: `NeuralNetwork` raises an `ImportError` that names the extra.
    *   Trade-off: users who do not need networks are unaffected, and a missing wheel only breaks the extra. It departs from #390 (row 9 of the deviations table), and CI needs one more install path.
    *   When it fails: users who forget the extra, and maintainers who reject a departure from a settled decision.

**D2: Where the backend default is set** (R7)
*   **a) Lazily, inside `keras_adapter`.**
    *   How it works: `setdefault("KERAS_BACKEND", "numpy")` runs just before the adapter's first `import keras`, and only if Keras is not yet imported. If Keras is already loaded with another backend, the adapter accepts it, since inference works on every backend. `synalinks/src/__init__.py` stays unchanged.
    *   Trade-off: users who never touch networks see no change.
    *   When it fails: if user code imports Keras before Synalinks with no backend configured, Keras defaults to TensorFlow and the user gets Keras's own error.
*   **b) Eagerly, at `import synalinks`, as in the current draft and #390.**
    *   Trade-off: it is the simplest option and always active. It overrides `keras.json` for everyone and makes Keras `fit()` fail in the same process. The Rollout section must declare this as a behaviour change.
    *   When it fails: a user who trains Keras models in the same process as Synalinks.

**D3: Epoch-0 restarts** (R3)
*   **a) Follow the framework.**
    *   How it works: the experiment runs at least 2 epochs. Epoch 0 explores from the seed, and later epochs start from the best candidates (base `on_batch_begin`).
    *   Trade-off: no override is needed. The experiment's shape changes (for example batch 100 × 2 batches × 3 epochs = 6 proposals), and the "1 epoch, 5 proposals" design from ticket 08 is amended.
    *   When it fails: if the cost per proposal makes extra epochs unaffordable.
*   **b) Override `on_batch_begin`.**
    *   How it works: always start from the best candidate when one exists, in epoch 0 too, and otherwise from the seed.
    *   Trade-off: the ticket 08 experiment stays as it is, and proposals improve step by step. It departs from Synalinks' convention that epoch 0 explores from seeds, and adds one override.
    *   When it fails: if an early lucky candidate traps the search, since there is no exploration phase.
*   **c) Keep restarts and document them.**
    *   How it works: each proposal is an independent attempt from the seed with budget B, and the result is the best of N on validation.
    *   Trade-off: no code change, and a per-attempt budget close to the original report's per-run budget. The design no longer claims step-by-step training.
    *   When it fails: if the hackathon's judges expect iterative training.

**D4: How the optimizer gets the module's limits** (R13)
*   **a) Look up the module.**
    *   How it works: the optimizer walks the program's modules to find the `NeuralNetwork` whose variable is the selected one, and reads `input_size`, `output_size`, `max_params` and the field schemas from it.
    *   Trade-off: the variable stays pure trainable state, which is the Keras-like pattern. It couples the optimizer to the `NeuralNetwork` class.
    *   When it fails: if a variable is shared by two modules, or a future module also holds a `KerasNetwork`.
*   **b) Store the limits in the variable.**
    *   How it works: `KerasNetwork` gets read-only fields `input_size`, `output_size` and `max_params`, which the host copies into every candidate (like `description`).
    *   Trade-off: the variable describes itself, and the optimizer needs only the variable. Static configuration is repeated in every candidate, and the agent sees the limits as part of the state.
    *   When it fails: if a user edits the saved JSON and raises `max_params`. The module then re-validates against its own value, so it must compare the two.

**D5: Agent-written notes after the pilot** (R17)
*   **a) Rule them out.** Only a host-generated history of attempts (change, parameter count, reward) may be tested after the pilot, which matches ticket 09. The map's "Not yet specified" section is updated.
*   **b) Keep them as a possible post-pilot ablation, next to the host history.** The Non-Goal and Alternative J say "in this design" and point to the Open Question.
