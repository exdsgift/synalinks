# Stage 8 — Intermediate Zoom Out

*   **Target:** `docs/designs/weight_space_programming.md` (full file; FeatureRange 1-825, DetailedRange 826-end)
*   **Date:** 2026-12-06
*   **Reviewer:** `egm-zoom-out` (`agents/zoom_out.md`, standard `zoom-out-standard`), direct dispatch, completed
*   **GoldfishContext:** the Stage 7 list, plus `research/hackathon-subject.md` and `review/zoom_out_report.md`
*   **Author's question passed to the reviewer:** is the plan over-engineered or out of scope compared with what the hackathon asks?

## Verdict

The plan is moderately over-engineered, but not out of scope. Every mandatory deliverable is reachable. The excess is in two places:

*   **The size of the experiment:** 12 LM runs, each with 5 proposals.
*   **Speculative features:** `probe` and its ablation, eight layers no task uses, patch mode, the identity cache and the smoke test.

There are two real gaps:

*   the mandatory deliverables are not mapped to the design (M5);
*   the cost cap depends on PR 1, and the plan does not say so (M4).

The findings are 1 Blocker, 5 Major and 9 Nit.

**Status of the Stage 5 findings:**

*   **Addressed:** Z2, Z3, Z7, Z12, Z13, Z14, C2, C3, C4, the allowlist bug; C7 in part.
*   **Not adopted and not rebutted:** Z1, Z4, Z5, Z9, Z10, Z15, and part of Z11.
*   **Rejected with an accepted reason:** Z6.
*   **Still open:** Z8.

## Findings

### Blocker

*   **zoom-8-B1** (lines 9-35, 108-122, 173-176, 828-830, 1287-1289). The document does not bound scope or set priorities against the hackathon's fixed limits: the deadline (2027-01-15), the four mandatory deliverables, the judging weights, and the author's capacity of about 34 hours. The PR chain puts the experiment and the README with results, which are mandatory deliverables, last. Optional upstream polish comes before them: docs, mkdocs, api_gen, the CI wheel matrix and jax markers. The reviewer estimates 40-55 hours for the plan as written; this is not a measurement. Fix: add a constraints section that sorts the work into must / should / could.
    *   **Must:** adapter, variable, module, the optimizer with propose/evaluate/submit, the six test families listed in the subject, budgets 0 and 25 × 3 seeds, and the README.
    *   **Should:** PR 1 upstream early, random search at 25, backprop.
    *   **Could:** everything else.

### Major

*   **zoom-8-M1** (G7, 463-467, 559-566, 574-578, 384-386, 1110-1113, 1166-1167, 1212, 1233-1234). Five proposals per run blur the mandatory comparison, multiply LM cost by five, and are the only reason the `on_batch_begin` override exists.
    *   **The problem:** budget 0 still gets five proposals, the parent's reward, warm starts and outer selection. It is therefore a five-step hill climb, so search is present in both arms of the comparison. Each run makes up to 5 × 31 = 155 LM calls.
    *   **Simpler option:** one proposal per run (one batch of all 200 rows, one epoch). The per-proposal budget then equals the per-run budget, as in the original Go experiment, and budget 0 is a true zero-shot write. Random-search totals become 10 and 25, a run makes at most 31 calls, and the override goes away.
    *   **If multi-step is still wanted:** `epochs=5`, one batch per epoch and `population_size=1` give warm starts with no new code (`optimizer.py:525-536`, `479-485`).
*   **zoom-8-M2** (97-103, 113-115, 153-156, 323-325, 376-378, 488-491, 946-948, 1068-1069, 1090, 1101-1103, 1162-1163, 1217-1218, 788-789). `probe` duplicates what the sandbox already does. The subject's settled decision says Keras must be importable in the sandbox, so the agent can run the real model while probing. The sandbox holds no labels, so a forward pass there returns what `probe` returns, with no score.
    *   **What `probe` costs:** one tool, one adapter function, two parameters, conditional instructions, tests, a CLI flag, an open question, and 3 of the 12 LM runs (25%).
    *   **Why the ablation cannot measure it:** with `use_probe=False` the agent keeps the same capability, so a null result proves nothing and a positive one only measures convenience.
    *   **Recommendation:** cut it.
*   **zoom-8-M3** (90-96, 275-291, 297-300, 889-901, 909-915, 1006-1009, row 1 of the deviations table). The 13-layer allowlist turns the parameter formulas into a reimplementation of Keras shape inference.
    *   **Why most of the list is unused:** inputs are scalar fields, so the network always receives a flat vector. Conv1D, the pooling layers, Flatten and Reshape only make sense after a reshape. BatchNormalization adds moving statistics that the agent must also write. No CUJ or task uses any of these layers.
    *   **Simpler option:** keep Dense, Activation, ReLU, Dropout and InputLayer, plus containers, DTypePolicy, built-in initializers and named activations. The parameter count then becomes a chain over Dense units.
    *   **Settled decision:** the subject says "no restriction to a known-good layer set", and 13 layers are already a restriction, so the extra 8 buy no compliance. The structural alternative is a denylist plus a parameter count that Keras computes without allocating weights. The reviewer thinks `keras.StatelessScope` may allow this but has not verified it; a spike is needed. Ask the maintainers now, because their answer decides the shape of the adapter.
*   **zoom-8-M4** (407-413, 828-830, 1175-1176, 786-787, 1218-1219). The PR dependency graph is wrong: the €30 cap needs PR 1.
    *   **Why:** `BudgetStopping` finds language models through `_collect_language_models(program)` → `model_holders` (`budget_stopping.py:97-106`, `lm_metrics.py:80-85`). A program that holds only a `NeuralNetwork` has no LM in that walk, so without PR 1 the budget reads 0 and never stops the run. PR 3's functional test also asserts that an `Optimizer*` token metric is above 0.
    *   **Fix:** state that PR 3 and PR 4 depend on PR 1, and land PR 1 first. It is small and needs no Keras, which makes it a good early integration candidate.
    *   **Units:** `max_cost` is in dollars, while the cap is in euros.
*   **zoom-8-M5** (28-30, 229-237, 173-176, 1186, 1188-1198). The mandatory deliverables are not mapped to anything.
    *   **Missing from the document:** which repository is submitted, the Apache-2.0 licence, and the disclosure that Synalinks is a prior building block. "The hackathon repository" is never defined.
    *   **README location:** the README is in `examples/`, not at the root that judges will open.
    *   **Ambiguity:** "LM usage" can mean the method's LM or AI assistance during development.
    *   **Fix:** add a Deliverables section with the repository, licence, disclosure, a root README linking to the experiment README, and an LM-usage statement that covers both meanings. Close the PR-timing question by keeping the experiment in the hackathon repository (Z8).

### Nit

*   **zoom-8-N1** (478-487, 1093-1096, 1158-1160): drop patch mode. The agent builds the records in code, so a full list costs no tokens. Keep the `"parent"` id.
*   **zoom-8-N2** (363-371, 977-983): drop the identity-based reload. It is premature for networks under 300 parameters, and it depends on a rule nothing enforces. Rebuild when the architecture changes and assign the weights on every call.
*   **zoom-8-N3** (338-340, 485-486, 1164): store `description` with `add_variable(description=)` (`module.py:383-390`) instead of in a content field. This removes the copy-into-every-candidate rule (Z4).
*   **zoom-8-N4** (1226-1235): random search as a `WeightSpaceProgrammer` subclass that replaces only the agent call. Scoring, budget and fallback are then identical by construction (Z5).
*   **zoom-8-N5** (530-532, 1220-1222): "training loops" is undefined, and `grep grad` also matches comments. Reduce the check to a token grep in `report.py` whose hits are reviewed by hand.
*   **zoom-8-N6** (104-107, 543-548): the five counters are needed. `agent_turns` could come from the LM's existing `optimizer_cumulated_calls` (`language_model.py:798`).
*   **zoom-8-N7**: the optional extra is justified, but the argument appears seven times. Keep it once, in Alternative C.
*   **zoom-8-N8** (517-524, 1118-1120): the RLM already creates a fresh sandbox per call when none is given (`rlm_agent.py:1417-1423`). The explicit sandbox exists only for `envs` and `timeout`; say that in one line.
*   **zoom-8-N9**, document hygiene:
    *   rows 7-8 of the deviations table are not deviations;
    *   the history of attempts is repeated three times;
    *   `weights: list = []` is a mutable default;
    *   the decoder should reuse `_resolve_ref` (`decision_model.py:260`, Z15);
    *   the smoke test duplicates the pilot, and asserting > 0.5 accuracy after one proposal will be flaky.

## Audit of the later additions (reviewer)

| Addition | Verdict |
| :--- | :--- |
| Per-kind allowlists | Needed |
| Parameter formulas | Needed in principle; the 13-layer list makes them too large (M3) |
| Deviations table | Needed; trim rows 7-8 |
| Optional extra | Needed on the evidence; write the argument once |
| Lazy backend default | Needed |
| `on_batch_begin` override | Not needed with one proposal per run (M1) |
| Per-proposal sandbox | Needed, only for `envs` and `timeout` |
| `use_probe` | Cut (M2) |
| `timeout` | Needed |
| Fitting-violation scan | Keep, reduced to a grep (N5) |
| Five cost counters | Needed |

## Ranked cut list (reviewer)

Ordered by most savings and least risk first:

1.  Drop `probe` and the no-`probe` ablation. This saves 25% of the LM runs.
2.  One proposal per run; drop the `on_batch_begin` override. This saves about 80% of the LM calls and makes budget 0 a true zero-shot run.
3.  Shrink the layer allowlist to Dense, Activation, ReLU, Dropout and InputLayer.
4.  Defer budget 10 and random search at 10 until after the pilot.
5.  Drop patch mode.
6.  Drop the identity-based reload.
7.  Drop the separate smoke test; the pilot serves as one.
8.  Reduce the fitting scan to a grep in `report.py`.
9.  Open PR 1 now; defer PR 2 and PR 3 until after 2027-01-15.
10. Consolidate the document (N7, N9).

Keep the backprop baseline, which is cheap and uses no LM. With cuts 1-4 the LM side becomes 6 runs of at most 31 calls, against 12 runs of at most 155 now. The reviewer estimates the effort drops by about 10-15 hours.

## Elephant notes

*   **Checked:**
    *   **M4 confirmed.** `BudgetStopping` uses `_collect_language_models` (`budget_stopping.py:8`), and Stage 7 confirmed that this walk covers only the program.
    *   **M1 confirmed:** budget 0 with five proposals is not zero feedback. Stage 7 had already named this (design-1-9), but the fix only documented it.
*   **What the cuts remove:**
    *   **Cuts 1 and 5 remove both "original contributions" from ticket 09** (free label-free `probe` and sparse patches), which the author chose for the innovation criterion (30%). The reviewer's argument holds: the sandbox already runs Keras on unlabelled inputs, and the agent builds records in code. The innovation then rests on four things: the host-enforced budget with a sandbox that holds no labels, the pre-registered prior-free task, the random-search control, and the Net2Net hint.
    *   **Cut 2 reverses D3 b,** the author's decision taken in Stage 7 on the Elephant's recommendation. With one proposal per run the override has nothing to do.
    *   **Cut 7 touches test level (c) of ticket 07.** The pilot can replace the separate smoke test, but the Verification Plan must then say so.
*   **Settled decisions:**
    *   **They should go to the maintainers now, on Discord.** The design contradicts two of the subject's settled decisions: Keras as a hard dependency (D1 b) and no restriction on layers (the allowlists). Only the author can ask. The answer changes the adapter's shape (M3), so it is worth getting before implementation starts.
*   **Sequencing:**
    *   **Apply the cuts before Stage 9.** Stage 9 reviews the Detailed Implementation Plan, and reviewing parts that are about to be cut wastes a round.

## Resolution (2026-12-06)

The author chose "apply the cuts first". Applied to the spec:

*   **B1, M5:** new section "Scope, Deliverables and Constraints" (about 34 hours, €30, repository and branch, disclosure, test families, root README jury section, must / should / could, PR order).
*   **M1:** one proposal per run (batch 200, 1 epoch); the `on_batch_begin` override is gone (reverses D3 b); Alternative Q records the rejected multi-proposal design.
*   **M2:** `probe`, `use_probe`, `max_probe_rows` and the no-probe ablation are cut (Alternative O).
*   **M3:** layer allowlist reduced to `InputLayer`, `Dense`, `Dropout`, `Activation`, `ReLU`; the parameter count is a chain over `Dense` units. The settled decision goes to the maintainers (Open Questions). The `StatelessScope` spike is not adopted.
*   **M4:** PR 1 lands first; PR 3 and PR 4 depend on it; `max_cost` is converted from euros to dollars.
*   **N1:** patch mode cut (Alternative P). **N2:** identity cache cut; weights are assigned on every call. **N3:** description stored with `add_variable(description=...)`. **N4:** random search overrides `_search`. **N5:** fitting check is a grep in `report.py`. **N6:** counters kept; `agent_turns` stays our own counter. **N7:** the extra's argument kept once, in Alternative C. **N8:** sandbox sentence reduced to `envs` and `timeout`. **N9:** deviations rows 7-8 removed, history of attempts removed everywhere, no mutable default, `_resolve_ref` reused, smoke test replaced by the pilot.
*   **Budget 10 and random search at 10:** deferred until after the pilot (cut 4).

Tickets 06-09 and the map carry the matching amendments. A single re-audit of Stage 8 follows.

---

# Stage 8 — Round 2 (the one allowed re-audit)

*   **Date:** 2026-12-06
*   **Reviewer:** `egm-zoom-out`, direct dispatch, completed (it was interrupted once by a rate limit and then resumed).
*   **Target:** the full file. FeatureRange is lines 1-864 and DetailedRange is lines 865-1331.
*   **GoldfishContext:** the same as in round 1, plus the round-1 report and its Resolution section.

## Verdict

All 15 round-1 findings are resolved or mostly resolved. Two of them leave residue: B1 (priorities are not carried into the Detailed Plan) and N9 (review history remains in Alternatives O-Q). The cuts left no live reference to the removed features. The edits introduced one real contradiction (M1) and one stale reference (N1). Random search is a Should item, but the success criterion depends on it (M2). None of the new mechanisms (`_search`, `last_trajectory`, the `optimize` override, the store cap) is over-built.

The findings are 0 Blocker, 2 Major and 11 Nit.

**The standing question.** The plan is not over-engineered and not out of scope, but it is close to capacity. The reviewer estimates 28-34 h for Must and 4-6 h more for Should, against about 34 h. These figures are estimates, not measurements. The main risk is integration: Keras inside `MirageSandbox`, RLM tool marshalling, and the Linux container. If time runs short, cut the API documentation pages first and then backprop. Random search should never be cut.

## Findings

### Major

*   **zoom-8r-M1** (186-187, 263-264, 432-435, 821-827, 868, 1243-1245, 1320-1322). **`BudgetStopping` cannot stop a run that has a single batch, so the €30 "hard cap" has no working mechanism.**
    *   **Why:** the callback checks spend only in `on_*_batch_end` and `on_epoch_end`. With batch 200 and 1 epoch, its first check comes after the only proposal has finished.
    *   **Fix:**
        *   Drop `BudgetStopping` and `--max-cost` from the experiment.
        *   Enforce the cap between runs. The driver sums the `cost` fields already in `results/*.json` and refuses a run whose projected cost, taken from the pilot, would cross the cap. If the provider supports a spending limit on the key, set one too.
        *   Keep PR 1 first, for the right reasons: G5 cost reporting, the subject's "existing operational metrics", and PR 3's `Optimizer*` metric test.
*   **zoom-8r-M2** (117-121, 172-173, 179-183, 1217-1219). **The pre-registered criterion depends on a Should item.**
    *   **Why:** G7 requires beating random search, but random search is listed as Should. At budget 0 the agent knows almost nothing, so beating budget 0 by 10 points is likely. Only the random-search comparison addresses the critique that the gains come from search alone. Random search costs no LM spend and is one overridden method.
    *   **Fix:** move random search at 25 × 3 seeds to Must. If the author declines, split G7 into a primary and a secondary criterion and say which one decides the verdict.

### Nit

*   **zoom-8r-N1** (603-604): "or reduce the batch size" brings back multiple proposals per run. Keep only "raise `timeout`".
*   **zoom-8r-N2** (249-255, 517-524, 1146-1154): CUJ 4 does not match the RLM.
    *   **Why:** without `submit`, the RLM makes a formatting call that writes a `candidate_id` (`rlm_agent.py:1627-1634`). The best-evaluated fallback therefore applies only when that id is unknown.
    *   **Fix:** rewrite CUJ 4 to say "a known id from the formatting call, otherwise best evaluated, then last valid". Count `failed_proposals` only when no valid candidate exists or the agent raised. Keeping the parent is a choice, not a failure.
*   **zoom-8r-N3** (867-871, items 11, 12, 17): the Detailed Plan does not apply the priorities.
    *   **Why:** items carry no Must/Should/Could tags, the API docs pages sit inside PR 2 and PR 3, and "land" is not defined.
    *   **Fix:** tag each item and move the documentation to a final step. Define "land" as merged into the hackathon branch; opening a PR upstream never blocks PR 4.
*   **zoom-8r-N4** (1258-1263, 1115-1118): random search builds an agent it never uses. Accept `language_model=None` and skip building the agent when it is `None`, or state that constructing the LM needs no key.
*   **zoom-8r-N5** (14-15 against 166, 179, 271, 594): the document says "three" components in some places and "four" in others. Unify.
*   **zoom-8r-N6** (781, 789, 799): "Rejected by author after the Stage 8 review" records review history, not a reason. Give the reason, and shorten P.
*   **zoom-8r-N7** (541-542 against 1282): the grep token list differs between the two places ("a loop over epochs" against `epoch`). Use one literal list in both.
*   **zoom-8r-N8** (467-469, 1110-1113, 1194-1195): the `build` error conditions differ in three places. Keep two, "no `KerasNetwork` variable" and "no owning module", worded the same everywhere.
*   **zoom-8r-N9** (202-208): the maintainer question has no default.
    *   **Fix:** add "without an answer by <date>, implementation proceeds as designed". Also add the missing blank line before `## Critical User Journeys`.
*   **zoom-8r-N10** (638-639 against 855-856): the loader fix is described in two ways. In Alternative A, write "deferred; see Future Improvements".
*   **zoom-8r-N11** (195-198, 1319-1322, 867-871): the riskiest unknowns are measured last. These are the cost per run and the wall time of `evaluate`.
    *   **Fix:** build a time-boxed walking skeleton first: minimal `build_network`, `NeuralNetwork`, `propose`/`evaluate`/`submit`, and a pilot run with the real LM on the cheap model. Harden the validator and the tests afterwards. This changes the sequencing only.

## Elephant notes

*   **Checked:**
    *   **M1 confirmed.** `BudgetStopping` has hooks only at `on_train_batch_end`, `on_test_batch_end`, `on_predict_batch_end` and `on_epoch_end` (`budget_stopping.py:147-178`). Nothing can stop a single proposal while it runs. The real bound on one run's cost is `max_iterations` + 1 LM calls.
    *   **N2 confirmed.** Without `submit`, `_finish` calls `_final_answer` and returns a formatted result (`rlm_agent.py:1627-1641`).
*   **M2 needs the author's decision.** Moving random search to Must raises the Must estimate by about 2-3 h. Splitting the criterion instead weakens the experiment.
*   **The re-audit cap is reached.** Changes made from here are not re-audited by Stage 8. Stage 9 reviews only the Detailed Plan, so it will catch the M1 and N3 fixes there, but not changes to the FeatureRange (M2, N2, N5, N9).

## Stage 8 gate (2026-12-06)

The author chose "Proceed to Stage 9". The round-2 findings (zoom-8r-M1, M2 and N1-N11) stay open: they are recorded here and not applied. The re-audit cap is reached. Stage 9 reviews the DetailedRange as it now stands.
