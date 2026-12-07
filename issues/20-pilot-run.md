# 20: Pilot run with a real LM (HITL)

**What to build:** one real run measures cost and timing before money goes to the full set, and settles the model pair and `timeout`.

**Lands in:** PR 4 · Must · spec Verification Plan, "Pilot run"

**Blocked by:** 12 (Harden build_network with the allowlist walk and parameter count), 19 (LM run script with the cost-cap check); outside the tracker, an LM API key (likely OpenRouter)

**Status:** ready-for-human

- [ ] The user has the API key and has picked the cheap and the strong model ids
- [ ] `run_rlm.py --budget 25 --seed 0` on the cheap model finishes and writes its result file and trajectory
- [ ] Its token counts, priced at the strong model's rates, project the full set's cost; the decision (strong or cheap model for the full set) is recorded here
- [ ] `evaluate_seconds` and the import time are checked; `timeout` is raised if they exceed 30 s
- [ ] The pilot's cost counts toward the cap; the euro-to-dollar rate used for `--cap-usd` is recorded for the README
- [ ] Model ids, projected cost and `timeout` are recorded in this ticket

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
