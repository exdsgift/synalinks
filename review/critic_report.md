# Stage 7 — Critic Review

*   **Target:** `docs/designs/weight_space_programming.md`, FeatureRange lines 1-624 (before `## Detailed Implementation Plan`)
*   **Date:** 2026-12-06
*   **Round:** 1
*   **Reviewers (direct dispatch, all completed):**
    *   `egm-design` (`agents/design_critic.md`, standard `feature-spec-standard`): 1 Blocker, 12 Major, 12 Nit. Verdict: not ready.
    *   `egm-structural` (`agents/structural.md`, standard `feature-spec-standard`): 0 Blocker, 6 Major, 12 Nit. Verdict: revise before approval.
    *   `egm-style` (`agents/style.md`, no standard): 0 Blocker, 12 Major, 26 Nit.
*   **GoldfishContext:** `research/{issue-390,wsp-papers,synalinks-internals,keras-facts}.md`, `optimizer.py`, `python_synthesis.py`, `rlm_agent.py`, `program.py`, `metrics_utils.py`.
*   **Failed Reviewers:** none.

## Elephant verification

The new code claims were checked against the source:

*   **design-1-2 confirmed.** In `rlm_agent.py:1412-1423`, the order of preference is: a per-call `sandbox`, then the sandbox passed to the constructor, then a fresh sandbox. The comment there says the first two cases "keep REPL state alive across calls". A sandbox passed to the constructor also turns on the file tools (`rlm_agent.py:979-981`, `:1425-1428`). The planned optimizer-owned `sandbox=None` parameter would therefore carry state from one proposal to the next.
*   **design-1-4(a) confirmed.**
    *   `compile()` binds the operational metrics once (`trainer.py:267-272`). `bind_program` collects the language models at that moment (`lm_metrics.py:137-140`).
    *   The agent is built later, in the optimizer's `build`, so walking the optimizer's `_modules` at compile time finds no agent.
    *   PR1 as planned does not make the agent's tokens counted.
*   **design-1-11 confirmed.**
    *   `RecursiveLanguageModelAgent(timeout=60)` applies 60 s only to a sandbox it builds itself (`rlm_agent.py:927`, `:1421-1423`).
    *   A supplied sandbox keeps its own `timeout`. Its default is `DEFAULT_TIMEOUT = 300.0` (`sandbox.py:590`, `mirage_sandbox.py:1103`).
*   **design-1-1 / style-1-1:** confirmed in Stage 6. Keras 3.15.1 in `uv.lock` declares neither jax nor scipy.

## Themes (cross-reviewer clusters, with links to earlier stages)

| Theme | Findings | Earlier stages |
| :--- | :--- | :--- |
| T1 jax/scipy not declared | design-1-1 (Blocker), style-1-1 | Stage 6 #8 |
| T2 process-wide `KERAS_BACKEND` at import | design-1-7, style-1-2 | Stage 5 C2/Z14, Stage 6 #7 |
| T3 state across proposals (shared sandbox, epoch-0 seed restart, memory text) | design-1-2, design-1-3, structural-1-4, style-1-12 | Stage 5 C4, Stage 6 #15 |
| T4 cost reporting and cost cap | design-1-4, design-1-12, style-1-8 | Stage 5 Z3, Z12 |
| T5 host safety (build before size check, allowlist scope, CVE wording, private `SafeModeScope`) | design-1-5, design-1-6, style-1-3, style-1-27, design Nit 2 | Stage 5 C3 and allowlist bug |
| T6 budget meaning, feedback channels, sandbox boundary | design-1-9, design-1-10, style-1-6, style-1-11 | Stage 6 #4 |
| T7 departures from #390 | design-1-8, structural-1-5 | Stage 5 Z7 |
| T8 optimizer↔module interface | design-1-13 | Stage 5 Z2 |
| T9 mixed programs, timeouts, race, risk section | design-1-11, style-1-9, structural-1-1 | Stage 6 #10 |
| T10 document form (headings, criterion, URL, overclaims, "proposal") | structural-1-2, -1-3, -1-6, style-1-4, -1-5, -1-7, -1-10 | Stage 6 #13, #17 |

## Findings

### Blocker

*   **design-1-1** (lines 303-305, 577-579). The doc says JAX and SciPy "come with" Keras. They do not: `import keras` on the NumPy backend fails without them, and jax is not in `uv.lock`. Fix: list `jax`, `jaxlib` and `scipy` with version bounds. Gate the release on wheel availability for every supported (Python, platform) pair, including 3.14 and macOS x86_64. Revisit Alternative C, since the real footprint is jax + scipy + Keras.

### Major

*   **design-1-2** (lines 117-120, 389-393, 406-413, 516-525, 527-536). The one optimizer-owned sandbox is reused on every call, so the REPL namespace and the `/work` files persist between proposals. A supplied sandbox also turns on the file tools (`write_file`, `list_files`, `run_bash`). This breaks the Non-Goal "no agent-written text across proposals", the "Only three things" claim and Alternative J. Fix: give each proposal a fresh sandbox through the call-level `sandbox=` argument, or wipe the sandbox at the start of each proposal. Add a test for this, and decide whether the file tools should be exposed.
*   **design-1-3** (lines 49-53, 289-293, 406-410). The base `on_batch_begin` writes the random seed candidate back at the start of every batch in epoch 0 (`optimizer.py:514-524`). With 1 epoch, every proposal's parent is the initial network, so the experiment measures independent restarts with best-of-N selection. Fix: override `on_batch_begin` to start from the best candidate, or document the restarts and design the experiment around them.
*   **design-1-4** (lines 89-91, 171-172, 306-310, 352, 401-404). G5 cannot be met. (a) Metrics bind their LMs at `compile()`, but the agent is built in `build()` after that, so the `Optimizer*` metrics would read 0. (b) `optimize()` returns only `program.compute_metrics`, so the counters have no reporting channel. Fix: discover the LMs from the optimizer's own `language_model` and `sub_language_model`, or build the agent in `__init__`. Merge the counters into the metrics that `optimize` returns, and test through `fit()`.
*   **design-1-5** (lines 78-82, 234-242, 573-576). `build_network` deserializes, and so allocates the weights, before it checks `count_params()`. A `Dense(units=2**31)` proposal can exhaust host memory, and `propose` is free and unlimited. Fix: count parameters statically from the config before building, or build in a subprocess with a memory limit. Cap `propose`/`probe` calls and the size of the candidate store.
*   **design-1-6** (lines 228-237, 545-546, 573-575). The scope of the allowlist is ambiguous. If only layer entries are checked, nested `DTypePolicy`, initializer, regularizer and `"function"` activation references go unchecked. If every `class_name` is checked against the layer list, every real config is rejected. Fix: walk the config recursively against separate allowlists (layers, containers, dtype policies, initializers, named activations), and reject any non-Keras `module`. Test with a stock Dense config and with a `"function"` reference.
*   **design-1-7** (lines 297-302, 589-592). Setting `KERAS_BACKEND` at import overrides a user's `keras.json`, makes Keras `fit()` raise `NotImplementedError`, and is inherited by child processes. The Rollout statement that "nothing changes" is false. Fix: set the variable lazily inside the adapter, and only if Keras is not yet imported. Define what `NeuralNetwork` does on another backend, and correct the Rollout section.
*   **design-1-8** (lines 121-122, 228-237, 367-378, 459-469). Decisions settled in #390 are followed in some places and silently overridden in others. Alternative C is rejected only by deferring to #390, yet these points of #390 are overridden without comment:
    *   the allowlist versus #390's "No restriction to a known-good layer set";
    *   `evaluate` returning aggregates rather than the worst samples;
    *   no best or worst predictions in the sandbox.

    Fix: add a "Deviations from #390" table with a reason for each, plus an open question asking the maintainers to re-confirm the hard dependency now that its real footprint is known.
*   **design-1-9** (lines 83-88, 95-99, 346-350, 393-395, 411-413). `evaluate` is not the only scored feedback. The agent also gets the parent's training reward, and the outer loop selects on validation. `max_evaluations` resets for each proposal, so a run consumes proposals × B evaluations, which is not comparable to the original's per-run budget. Fix: correct line 394, list the feedback channels for each condition, report total evaluations per run, and define budget 0 accurately.
*   **design-1-10** (lines 14, 103-105, 389-396). Keeping labels out of the sandbox does not enforce "no fitting" or "no gradients". JAX is importable in the sandbox, so the agent can fit to labels it generates. The experiment's description text is not fixed. The sandbox binds site-packages and `PYTHONPATH` (`mirage_sandbox.py:1709-1743`), so the data generator may be readable. Fix: fix the description text in advance, forbid fitting in the instructions, scan trajectories for `jax.grad`, `lstsq` and `scipy.optimize`, and test that the dataset paths cannot be read from the sandbox.
*   **design-1-11** (lines 338-341, 367-372, 415-420, 584-586). In mixed programs:
    *   `evaluate` pays for every LM module's inference, outside the budget;
    *   other trainable variables are never optimized;
    *   the effective timeout is the supplied sandbox's 300 s, not 60 s;
    *   a timed-out `evaluate` can restore the variable after the chosen candidate has been assigned (a race).

    Fix: make mixed programs a Non-Goal or account for them, set the timeout explicitly, and hold the lock while cancelling or awaiting outstanding tool calls before assigning.
*   **design-1-12** (lines 99, 135-137, 401-404, 587-588). There is no hard cost limit and no per-proposal cost bound: up to `max_iterations` turns, `max_llm_calls` sub-LM calls (since `recursive=True` is the default) and a formatting call. Fix: state the cost formula, decide on `recursive`, and enforce a per-run cap.
*   **design-1-13** (lines 234-235, 270-281, 346-348, 360-362). The optimizer has no defined way to find the module that owns a variable, so it cannot get `input_size`, `output_size`, `max_params` and the field names. Nothing says that `call` re-validates through `build_network` on every rebuild, including after `Program.load`. Fix: map each variable to its module (for example `module.state is variable`), and require `build_network` on every rebuild.
*   **structural-1-1** (lines 415-432; also 55-64, 126-145, 571-592). There is no Risks & Mitigations H2. Risks are spread over five sections, and several have no mitigation: the snippet timeout and the budget charge, wheels, the microVM, and a pilot that exceeds €30.
*   **structural-1-2** (lines 594-621). Additional Resources and Future Improvements are H3s, so they sit under Non-Functional Requirements. The horizontal rules do not match the heading levels.
*   **structural-1-3** (lines 95-99, 132-134). G7's success criterion is not stated in the FeatureRange. It appears only at line 922.
*   **structural-1-4** (lines 117-120, 143-145, 406-413, 527-536, 617-618). Memory across proposals is discussed in five places, and they disagree: the Open Question reopens agent-written notes, which Alternative J rejects.
*   **structural-1-5** (lines 228-233, 538-546, 121-122, 237-239, 459-469). Departures from #390 are documented inconsistently: the allowlist, keeping `disable_keras_backend()`, strict path equality instead of #390's rule that a missing path means a new layer, the rename from `RLMOptimizer`, and the dropped planted-fault experiment.
*   **structural-1-6** (lines 600-601, 39-40). The original report has no resolvable URL (`https://rikiyat.github.io/blog/weight-space-programming/`).
*   **style-1-1** (lines 303-305, 577-578). Same as design-1-1: the wording implies jax and scipy install with Keras.
*   **style-1-2** (lines 301-302, 589-592). The `setdefault` claim is overstated because the environment variable overrides `keras.json`. List this as a behaviour change.
*   **style-1-3** (line 305). "Versions before 3.11.3 carry CVEs" implies 3.16.0 has none. The TFSMLayer advisory (GHSA-h9wx-xjg7-vr2f) and CVE-2025-12058 are still open; they are covered by the allowlist, not by the version pin.
*   **style-1-4** (lines 38-42). "Shows… useful weights" overclaims. Results are attributed to the wrong setup: the policy and MinAtar experiments used no tools, and "planted faults" comes from the EEG follow-up.
*   **style-1-5** (lines 45-47, 95-96). "No LM can know from memory" is absolute, while two-dimensional synthetic tasks are where LM priors are strongest. Also replace "Any new implementation must" with "This design must".
*   **style-1-6** (G4, G7, CUJ 2, lines 40-41, 348-349, 409). The budget's unit (per proposal) is not stated, the paper's per-run budget is compared as if it were the same unit, "equal budget" is undefined, and budget 0 is not zero feedback.
*   **style-1-7** (lines 98-99, 132-134). The success criterion is neither stated nor referenced, and "10-point gain" has no unit.
*   **style-1-8** (lines 99, 135-137, 554, 587-588). €30 is called a hard cap in three places and an order-of-magnitude estimate in one. The pilot has no fallback.
*   **style-1-9** (lines 417-420, 584-586). The timeout hedge names no decision. Fix: state a latency target, or name the pilot measurement and the response (raise `timeout` or cap the batch).
*   **style-1-10** ("proposal" in 13 places). The word has three senses: #390, one `propose_new_candidates` call, and a rejected `propose` call. "Failed proposal" is a fourth, uncounted term. Lines 387-388 claim the base class records failed proposals, and it does not.
*   **style-1-11** (lines 393-396). "Enforces the no-fitting rule" overclaims. Fix: "prevents fitting to the labelled training rows".
*   **style-1-12** (lines 117-120, 143-145, 406-413, 527-536, 617-618). Same as structural-1-4. Other duplicated content: the loader fix, the optional extra, Keras-free, the microVM, and the jaxlib size.

### Nit

**egm-design**
*   **design-1-N1** (282-285): detecting weight changes by identity depends on an unenforced invariant, and `id()` values can be reused. Keep a reference or hash the content.
*   **design-1-N2** (235-236, 545-546): `SafeModeScope` is private Keras API. Add an `in_safe_mode()` guard and a version-pinned test.
*   **design-1-N3** (75-77, 256-259): `WeightRecord` has no dtype, and `floatx` is not handled. orjson writes NaN as `null`; reject non-finite values in `propose`.
*   **design-1-N4** (243-247, 255, 282): pin `architecture` to `serialize_keras_object`, because `Model.from_config` fails on Sequential. Normalize the JSON with sorted keys.
*   **design-1-N5** (356-362): a patch cannot remove records. The parent is not in the candidate store, so it cannot be a `base`.
*   **design-1-N6** (425-427): `out_mask_json` deep-copies candidates on every comparison, so memory grows quadratically over an epoch.
*   **design-1-N7** (95-99, 132-134): the criterion, the test split and "inconclusive" are not in G7.
*   **design-1-N8** (206): "three existing files" undercounts.
*   **design-1-N9** (135-137): the roles in the cheap/strong model pair are undefined.
*   **design-1-N10** (157-158, 277-279): the label mapping follows enum order, so reordering the enum breaks a trained network.
*   **design-1-N11** (346-350): explain why the agent does not get unlabelled training x (aggregate scores would let it reconstruct labels).
*   **design-1-N12** (389-393): every snippet re-imports Keras and JAX inside the timeout.

**egm-structural**
*   **structural-1-7** (14, 206, 208-224): diagram edge "records" vs `to_variable`; the merged `nn` node; "three pieces" vs "four modules"; "modules" is ambiguous.
*   **structural-1-8** (314-336): the sequence diagram shows submit as a host tool, omits parent scoring and `y_pred`, and its loop implies a fixed order.
*   **structural-1-9** (126-145, 121, 268): Open Questions comes too early and contains a decision (the loader PR). The stub and `out_mask_json` are used before they are defined.
*   **structural-1-10** (135-137, 196): CUJ 5 hard-codes `OPENROUTER_API_KEY` while the provider is still open.
*   **structural-1-11** (30, 202): section names differ from the standard's areas.
*   **structural-1-12** (68-99): goal IDs are never referenced, and Non-Goals have no IDs.
*   **structural-1-13**: bold-lead formatting is inconsistent.
*   **structural-1-14**: heading capitalization is mixed.
*   **structural-1-15** (27, 42-43, 398, 598-604): link styles are mixed, and Net2Net and the critique have no citation link.
*   **structural-1-16** (516-525): Alternative I bundles two options.
*   **structural-1-17**: duplicated content (jaxlib size, timeout vs latency, Keras-free, loader, microVM).
*   **structural-1-18** (434-567): no alternative compares the RLM agent with a single Generator call (OMEGA-style); a one-line pointer to #390 would do.

**egm-style**
*   **style-1-13** (25-26, 130): "helps" names no metric.
*   **style-1-14** (39, 42): "locked sandbox" is vague, and "published critique" is an arXiv preprint.
*   **style-1-15** (57, 59, 493): "easy to void" and "measures nothing" are informal.
*   **style-1-16** (60): the heading is circular. State that safe mode refuses only bytecode lambdas.
*   **style-1-17** (81, 122, 326): "readable/clear error" is subjective. Reuse "names the field and the problem".
*   **style-1-18** (78, 87): "before they cost anything" should be "before they consume an evaluation".
*   **style-1-19** (92): "every property above" includes G7. Narrow it to G1-G5.
*   **style-1-20** (107-108): the targeted-editing claim is untested.
*   **style-1-21** (136-137): the model pair is used before it is defined.
*   **style-1-22** (157-158, 171): "argmax of the output" should be "value at the argmax"; "competes in the population" is vague.
*   **style-1-23** (195): "a clone of the repository" is ambiguous.
*   **style-1-24** (206): "four modules" clashes with the Synalinks `Module`. Use "components".
*   **style-1-25** (110-111, 212, 226-227, 467-468): "the only place that imports Keras" is too broad.
*   **style-1-26** (228-233): the allowlist is left open-ended with "for example". List it in full.
*   **style-1-27** (236, 545-546, 574): `SafeModeScope` is private API.
*   **style-1-28** (264): "never dicts" should say "no field is dict-valued; `weights` is a list of records".
*   **style-1-29** (284-285): "never mutated in place" should be a requirement, not a fact.
*   **style-1-30** (308-309): "never counted" is too strong when the optimizer shares an LM instance with the program.
*   **style-1-31** (363-364): `probe`'s row cap is not named.
*   **style-1-32** (375-377 vs 498-502): predictions vs correctness. Per-sample rewards are what leak labels.
*   **style-1-33** (431-432): "must be documented" does not say where.
*   **style-1-34** (447, 468, 612, 620): subjective words and filler; no install-size threshold.
*   **style-1-35** (482-483): Alternative E's "keeps Keras in the sandbox" is not a difference from the chosen design.
*   **style-1-36** (520-523): "discards the agent's configuration" should say "its trainable instructions".
*   **style-1-37** (562-567): "every string leaf" contradicts `list[float]`; "isolates the LM's reasoning" overclaims.
*   **style-1-38** (596, 600-601, 606-607, 609): heading levels, the missing URL, and line citations that will drift (pin them to `e57725a`).

## Elephant notes for resolution

*   **Most Majors are not new.** They confirm Stage 5 and 6 findings: T1, T2, T3 (C4), T4 (Z3), T5 (C3 and the allowlist), T7 (Z7) and T8 (Z2). Three findings are new and verified: design-1-2 (the shared sandbox leaks state), design-1-4(a) (metrics bind at compile) and design-1-11 (the real timeout is 300 s).
*   **Some fixes change the architecture, so the author must decide them:**
    *   T1: whether Keras, jax and scipy become hard or optional dependencies (Stage 5 C1);
    *   T2: the eager versus lazy backend default;
    *   T3: whether to warm-start from the best candidate (this changes what the experiment measures);
    *   the sandbox lifecycle;
    *   the cost-reporting channel.

    These go to the author as gates in the resolve phase. They are not auto-fixes.
*   **The rest are text-only fixes:** wording calibrations, headings, the URL, the success criterion in G7, a single home for the memory decision, and a deviations table.
