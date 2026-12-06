# Experiment design: task, baselines, metrics, reproducibility

Type: grilling
Status: resolved
Blocked by: 01, 04

## Question

What is the paper-style experiment: which task(s) (small classifier and/or policy network from scratch), which data and splits, which baselines (at minimum the budgeted RLM optimizer vs `max_evaluations=0`; possibly backprop), how many seeds/runs, which metrics and cost measures, and how it is packaged to be reproducible (script, pinned versions, recorded LM, results files)?

## Added from 01

Candidate controls from the research: prior-free (synthetic) task; meaningful vs anonymised feature names and permuted labels; visible/invisible planted faults plus a clean control; random-search/OMEGA baseline at equal budget; budget sweep 0/10/25/50 with ≥3 seeds; same-architecture backprop (tuned and few-label); pre-registered success criteria; cost reported. Decide which fit the budget from ticket 04.

## Answer

- Task: main = from-scratch classifier on a synthetic, prior-free dataset (2–4 unnamed features, non-linear boundary, e.g. XOR/concentric circles). Optional second task if time/budget remain: iris with named vs anonymised features (the critique's ablation). Planted-fault/editing experiments are not included (from-scratch focus).
- Network: MLP, 1 hidden layer of 8–16 units, <300 params.
- Data: seeded generator; train 200 (only data `evaluate` sees), validation 200 (candidate selection), test 1,000 (final report only, never seen by the optimizer).
- Arms: RLM optimizer at budget 0 / 10 / 25 × 3 seeds = 9 LM runs, 5 proposals per run. Free baselines: random search on weights at equal evaluation budget; backprop on the same architecture with Keras on the JAX backend in a separate process.
- Metrics: test accuracy mean ± std over seeds; per run tokens, $, agent turns, evaluations used, wall time.
- Pre-registered success: budget 25 beats budget 0 by ≥10 test-accuracy points (mean over 3 seeds) and beats random search at equal budget. Backprop reported as is. Negative results are reported honestly.
- Cost: order-of-magnitude estimate fits €30 with a Sonnet-class model; verify with one pilot run once the API key exists.
- Packaging: `examples/weight_space_programming/` in the fork: one script per arm with config inside, fixed seeds, `uv.lock` versions, exact model id recorded, `results/` JSON committed, a script building table + plots from JSON, exact rerun commands in the README. Free baselines run without any key; LM arms need only the OpenRouter env var.

## Amended by 09

Add the probe ablation: probe off at budget 10 × 3 seeds (3 extra LM runs, 12 in total). Report tokens per run to measure patch proposals.


## Amended by the Stage 7 review (2026-12-06)

Decided after the Stage 7 critic review:

- The description given to the agent is fixed before the runs, published, and names neither the features nor the rule.
- Random search uses the same total number of evaluations per run (5 proposals × budget); perturbation standard deviation 0.1.
- €30 is a hard cap enforced with `BudgetStopping`; if the pilot projects more, the full set runs on the cheap model, then the no-probe ablation is dropped first.
- Trajectories are scanned for fitting (`grad`, `lstsq`, `scipy.optimize`, training loops) and violations are reported.

## Amended by the Stage 8 review (2026-12-06)

Decided by the user after the Stage 8 intermediate zoom out:

- One proposal per run (batch size 200, 1 epoch): budget 0 is a true zero-shot write.
- Budgets 0 and 25 × 3 seeds (6 LM runs). Budget 10 runs only after the pilot, if the measured cost leaves room under the €30 cap.
- The no-probe ablation is dropped with `probe`.
- Random search is a `WeightSpaceProgrammer` subclass overriding `_search`, with the same number of evaluations as the LM run (25, or 10).
- The fitting check is a token grep in `report.py` over the saved trajectories, reviewed by hand.
- `BudgetStopping(max_cost=...)` is in US dollars; the per-run share of the €30 cap is converted before the runs.
- The pilot run is the smoke test. The root README of the hackathon branch carries the jury section and links the experiment README.

## Amended by the Stage 9 review (2026-12-06)

Decided by the user ("Applica le consigliate"):

- **D3 (fixed parameters):**
  - Data:
    - rings of radius 1.0 and 2.0, radial noise σ = 0.25;
    - balanced classes;
    - data seed 0 shared by every run.
  - Network:
    - `Dense(8, relu, name="hidden")` → `Dense(2, name="output")`, 42 parameters;
    - `max_params` = 1,000.
  - LM settings: temperature 0, `max_iterations=30`, `timeout=60`.
  - Backprop:
    - Adam with cross-entropy from logits;
    - full batch, 500 epochs;
    - same initialization;
    - learning rates 1e-3, 3e-3 and 1e-2, chosen on validation.
- **D4 a:** random search at 25 × 3 seeds is Must. The success criterion stays single: the mean of budget 25 is ≥ 10 points above budget 0 and above random search.
- **Training call:** `fit(..., validation_data=(x_val, y_val), batch_size=200, minibatch_size=None, epochs=1)`. With the defaults, each child would be scored on 4 rows.
- **Cost cap:** checked in `run_rlm.py` before each run, using the recorded costs plus the cost projected from the pilot. `BudgetStopping` is dropped, because it cannot stop a run of one batch. The pilot's spend counts toward the cap.
