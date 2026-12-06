# RLM optimizer design: agent, tools, budget, safety

Type: grilling
Status: resolved
Blocked by: 01, 02

## Question

How does the optimizer's `propose_new_candidates` work end to end: what the agent sees (inputs, weights, rewards, goal), which tools it has (`evaluate` on the host, `submit`, helpers), how the evaluation budget is enforced on the host, how the variable is restored (finally + lock) and how validation-batch leakage is prevented by construction? Which constructor args (`max_evaluations`, `max_iterations`, LM, sub-LM)? Which cost metrics are reported? What is its final name?

## Added from 01

Resolve the budget-integrity conflict: issue #390 lets the agent run the Keras model in the sandbox, and if labelled training rows are also there the agent can search for free, voiding `max_evaluations`. Options: keep labelled data out of the sandbox; count sandbox forward passes against the budget; or report the condition as "search allowed". Also decide whether a "no fitting weights to data" rule is enforced or only instructed.

## Added from 02

- Override only `build`, `propose_new_candidates`, `get_config`/`from_config`; assign via `assign_candidate(var, JsonDataModel(...))`.
- RLM sandbox tools fixed at construction, host calls JSON-only: one `evaluate` tool reading per-proposal state (budget counter, lock, best-so-far) from the optimizer; small agent output schema; best valid candidate host-side as fallback.
- `evaluate` must use `predict_on_batch(training=False)` and restore saved values in `finally` (variables hand out live objects).
- Sandbox: Keras importable on Linux/macOS Seatbelt, not on Apple-silicon microVM without `GUEST_WHEELS`; set `KERAS_BACKEND=numpy` in sandbox envs; fresh process per snippet (models not kept between snippets); host-tool time counts against 60 s timeout.
- Cost metrics: the optimizer's own LM is not counted by `metrics_utils.py:21-42`; needs a fix for the cost report.
- OMEGA as a baseline would embed floats: use `algorithm="ga"` or a custom distance.

## Answer

- Name: `WeightSpaceProgrammer`.
- Budget integrity by construction: no labelled data in the sandbox. The agent sees architecture, weights, I/O schemas, task description and reward history; Keras is importable for building/inspecting; the only way to a score is `evaluate`. This also enforces the paper's "no fitting to data" rule.
- Host tools (fixed at agent construction, JSON-only, reading per-proposal state from the optimizer):
  - `propose(network) -> candidate_id | validation errors`: runs `build_network`, stores the candidate host-side; free.
  - `evaluate(candidate_id) -> mean reward + per-class accuracy` on the training batch; costs one evaluation; host-enforced `max_evaluations`; temporarily assigns under an asyncio lock, `predict_on_batch(training=False)`, restores in `finally`. No per-sample predictions (would leak labels).
  - `submit(candidate_id)`: ends the proposal; agent output schema is just the id.
- Fallback without submit: best evaluated candidate → else last valid proposed → else variable unchanged (base class treats it as a failed proposal).
- Constructor: `language_model`, `sub_language_model=None`, `max_evaluations=10` (0 = zero-feedback), `max_iterations=30`, `sandbox=None` (MirageSandbox with `KERAS_BACKEND=numpy`), plus base Optimizer kwargs. Overrides only `build`, `propose_new_candidates`, `get_config`/`from_config`.
- Cost: own counters (agent turns, code executions, evaluations used, invalid proposals) in operational metrics; small separate fix so `metrics_utils` also finds the optimizer's LM (tokens/cost), useful for OMEGA too.
- Growth: Net2Net-style function-preserving widening as a prompt hint only; a sandbox helper is added only if experiments show the agent gets it wrong.

## Amended by the spec draft

- `evaluate` returns `reward_by_class` (mean of the program's reward grouped by target value, when the target has one enum field) instead of per-class accuracy; equal to accuracy under `ExactMatch`.
- Constructor gains `max_probe_rows=256` (configurable, in `get_config`).
Decided by the user on 2026-12-06.


## Amended by the Stage 7 review (2026-12-06)

Decided by the user after the Stage 7 critic review:

- Each proposal starts from the best candidate so far: `on_batch_begin` is overridden to keep what the base `on_batch_end` left, in every epoch (the base restarts from the seed in epoch 0).
- One new sandbox per proposal, passed to the agent call; the agent has no sandbox of its own, so its file tools stay off.
- Constructor: no `sub_language_model` (agent runs with `recursive=False`), no `sandbox`; adds `timeout=60` and `use_probe=True`.
- Counters reach the logs through an `optimize` override; `metrics_utils.model_holders` appends `program.optimizer` itself so its LM is counted from `compile()`.
- The final assignment takes the evaluation lock; the parent is registered as candidate `"parent"`; the candidate store is capped at 64.

## Amended by the Stage 8 review (2026-12-06)

Decided by the user after the Stage 8 intermediate zoom out (cuts applied to the spec):

- One proposal per run in the experiment, so the `on_batch_begin` override is dropped (reverses the Stage 7 decision above); the base behaviour decides where a proposal starts.
- Host tools are `propose(architecture, weights)` (both required, no patches) and `evaluate`, plus the RLM's `submit`. The `probe` tool and `use_probe` are cut: the sandbox already runs Keras on inputs the agent chooses.
- The agent call sits in one method, `_search(state) -> candidate_id`; the fallback, the lock and the assignment stay in `propose_new_candidates`. The random-search baseline overrides only `_search`.
- The description is stored with `add_variable(description=...)`, not as a content field of `KerasNetwork`.
- The optimizer keeps `last_trajectory` (run state) so the experiment can save trajectories.

## Amended by the Stage 9 review (2026-12-06)

Decided by the user ("Applica le consigliate"):

- **D1 a:** `_search` returns the agent's `candidate_id`, whether it came from `submit` or from the RLM's closing call when iterations run out. An unknown id falls back to best evaluated, then last valid. `failed_proposals` counts only steps with nothing valid; keeping the parent is not a failure.
- **D2 a:** the optimizer's LM is counted in `lm_metrics._collect_language_models`, not in `metrics_utils.model_holders`, so embedding-model accounting does not change. PR 1 is first because it is small and needs no Keras, not because of the cap.
- **`language_model=None` default.** A given LM is resolved in `__init__`. The agent is built on the first `_search` call, so the random-search subclass needs no LM.
- **Host-tool contract.** The tools are methods `_propose` and `_evaluate`, exposed through `Tool` closures. They never raise, because `Tool.call` retries three times. Ids run from `c1` to `c64`. In `_evaluate`, an unknown id or a spent budget costs nothing.
- **Sandbox.** `MirageSandbox(timeout=...)`, then set `envs`, then `aclose()` in `finally`. The instructions are `get_default_instructions()` plus `WSP_INSTRUCTIONS`.
- **Counters.** `agent_turns` is the increase in the LM's `cumulated_calls`. Counters reset in `on_train_begin`. `evaluate_seconds` is recorded as run state.
