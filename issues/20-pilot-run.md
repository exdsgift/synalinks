# 20: Pilot run with a real LM (HITL)

**What to build:** one real run measures cost and timing before money goes to the full set, and settles the model pair and `timeout`.

**Lands in:** PR 4 · Must · spec Verification Plan, "Pilot run"

**Blocked by:** 12 (Harden build_network with the allowlist walk and parameter count), 19 (LM run script with the cost-cap check); outside the tracker, an LM API key (likely OpenRouter)

**Status:** done (pilot run on 2026-12-07 with the user; files in the `.claude/worktrees/wsp-experiment` worktree, renamed `rlm_pilot_b25_s0.json`)

- [x] The user has the API key and has picked the cheap and the strong model ids
- [x] `run_rlm.py --budget 25 --seed 0` on the cheap model finishes and writes its result file and trajectory
- [x] Its token counts, priced at the strong model's rates, project the full set's cost; the decision (strong or cheap model for the full set) is recorded here
- [x] `evaluate_seconds` and the import time are checked; `timeout` is raised if they exceed 30 s
- [x] The pilot's cost counts toward the cap; the euro-to-dollar rate used for `--cap-usd` is recorded for the README
- [x] Model ids, projected cost and `timeout` are recorded in this ticket

## Notes from ticket 19 (2026-12-07)

- `run_rlm.py --budget B --seed S --model openrouter/<id> --projected-cost USD --cap-usd USD`, with the key in `OPENROUTER_API_KEY`. It refuses to overwrite an existing `results/rlm_b<B>_s<S>.json`, and stops without writing when no LM call succeeded (a bad key).
- Check that the pilot's `cost` is above 0: litellm takes the cost OpenRouter reports (`usage: {include: true}`), and a `:free` model or a missing `usage.cost` gives 0, which the cap would not see.
- If the pilot's settings (model, `timeout`) are kept for the full set, its file stands as that budget and seed's run. Otherwise rename it to `rlm_pilot_b<B>_s<S>.json`: the `rlm_` prefix keeps its cost in the cap, and `report.py` skips `rlm_pilot_*` (ticket 22).
- The `uv sync --extra neural` in Docker takes 10 to 40 minutes on this network; reuse a named venv volume.

## Decisions with the user (2026-12-07)

- Model pair, chosen by the user from the OpenRouter catalogue of 2026-12-07: cheap `openrouter/anthropic/claude-haiku-5.5` ($0.10 / $0.50 per M tokens in / out), strong `openrouter/anthropic/claude-sonnet-5.5` ($2 / $10). Same family, so the pilot's token counts price the strong model without a tokenizer gap.
- Cap: €30 at the ECB reference rate of 2026-12-04, 1 EUR = 1.0801 USD, so `--cap-usd 32.40`.
- Worst-case estimate before the pilot (31 calls, about 0.85M tokens in and 0.1M out per run): $0.14 per cheap run, $2.70 per strong run, about $16 for the 6 strong runs and $24 with budget 10.
- The key lives in `~/.config/synalinks-wsp/openrouter.env` (mode 600, outside the repo), passed to Docker with `--env-file`; nobody reads or prints it.

## Pilot outcome (2026-12-07)

- `run_rlm.py --budget 25 --seed 0 --model openrouter/anthropic/claude-haiku-5.5 --projected-cost 0.50 --cap-usd 32.40` finished in 67 s: test accuracy 0.976 (backprop seed 0: 0.972; random search budget 10 seed 0: 0.513; starting network: 0.489).
- Cost $0.0099, reported by OpenRouter and above 0, so the cap sees it. Tokens: 61,519 prompt and 7,487 completion; 8 agent turns, 8 code executions, 13 evaluations, 4 rejected candidates, 0 failed proposals.
- Projection at Sonnet 5.5 rates ($2 / $10 per M): 0.0615 × 2 + 0.0075 × 10 = $0.20 per run, so about $1.2 for the 6 runs and $1.8 with budget 10, far under the $32.40 cap. **Decision: the full set runs on `openrouter/anthropic/claude-sonnet-5.5`, and budget 10 (3 seeds, with random search 10) is added**, as the spec allows when the cap covers it. Pass `--projected-cost 1.00` per Sonnet run to keep a margin for longer trajectories.
- Timings: the 13 `evaluate` calls took 0.34 to 0.76 s, and no snippet came near the limit. **`timeout` stays 60 s.**
- Because the full set uses another model, the pilot's files are renamed `results/rlm_pilot_b25_s0.json` and `results/trajectories/rlm_pilot_b25_s0.json`: they count in the cap and not in the conditions.
- Manual review of the trajectory: no gradient descent, no `lstsq`, no fitting. The agent printed the inputs, wrote four hypotheses by hand (XOR, a linear split, "inside a circle is a", "inside a circle is b") as a 2-8-2 ReLU network of 8 half-planes forming an octagon, evaluated them, read in `reward_by_class` that the circle hypothesis separated the classes, then swept the octagon's radius with `evaluate` (0.5, 1.5, 2, 3, then 1.25, 1.75, then 1.4, 1.6) and submitted radius 1.4. Its network has 42 parameters, like the starting one.
- The 4 rejections are its first four proposals, which left out the `module` key (`The module of Sequential must be 'keras', got None.`). The agent added `module` and a `DTypePolicy` in the next snippet. This is the allowlist's pinned-module rule at work; the README can show it as the `rejected_candidates` signal.

