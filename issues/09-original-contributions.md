# Original contributions beyond the core

Type: grilling
Status: resolved
Blocked by: 05, 06

## Question

Which one or two original additions (within ~35 h and €30) raise the innovation score without widening scope: e.g. sparse patch proposals, free label-free introspection, a cross-proposal lab notebook, budget-aware prompting? What exactly does each change in the spec, and how does the experiment measure it?

## Answer

- **A, sparse patch proposals (in the core):** `propose(patch, base=candidate_id)` where a patch is the list of weight records that change (matched by path) relative to a stored candidate; full networks are still accepted. Measured as tokens per run.
- **B, free label-free introspection (in the core, the showcase contribution):** host tool `probe(candidate_id, inputs) -> outputs + hidden activations` on agent-chosen unlabelled inputs (e.g. a grid over the feature plane); costs no evaluation because it yields no score. Separates free introspection from paid feedback. Measured by an ablation: probe on vs off at budget 10 × 3 seeds (3 extra LM runs).
- **Rejected:** C (agent lab notebook across proposals) and D (remaining-budget hint), because agent-written text carried across calls can propagate a bias. When the budget is exhausted, `evaluate` just returns a "budget exhausted" error.
- **Amends ticket 05:** `description` is written once by the user at module creation and is read-only for the agent; `propose` rejects changes to it. Across proposals only the network itself, host-measured rewards and the user's description flow; no agent-written text.

## Amended by the spec draft

The agent's input states the total evaluation budget once (`max_evaluations`); `evaluate` still gives no per-call countdown. Decided by the user on 2026-12-06.


## Amended by the Stage 7 review (2026-12-06)

Decided by the user after the Stage 7 critic review: agent-written notes are ruled out for good, also after the pilot. Only a host-generated history of attempts may be tested as an ablation after the pilot run.

## Amended by the Stage 8 review (2026-12-06)

Decided by the user after the Stage 8 intermediate zoom out: both contributions of this ticket are cut. `probe` duplicates what the sandbox already does (Keras is importable there and it holds no labels), so its ablation could not measure anything; patch proposals save no LM tokens because the agent builds records in code. The host-generated history of attempts is dropped too: with one proposal per run there is nothing to carry. What this ticket keeps is the rule that no agent-written text crosses proposals. The innovation now rests on the host-enforced budget with a label-free sandbox, the pre-registered prior-free task, the random-search control at equal evaluations, and the Net2Net hint.
