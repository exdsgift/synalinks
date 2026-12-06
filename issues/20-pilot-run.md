

## Notes from ticket 19 (2026-12-07)

- `run_rlm.py --budget B --seed S --model openrouter/<id> --projected-cost USD --cap-usd USD`, with the key in `OPENROUTER_API_KEY`. It refuses to overwrite an existing `results/rlm_b<B>_s<S>.json`, and stops without writing when no LM call succeeded (a bad key).
- Check that the pilot's `cost` is above 0: litellm takes the cost OpenRouter reports (`usage: {include: true}`), and a `:free` model or a missing `usage.cost` gives 0, which the cap would not see.
- If the pilot's settings (model, `timeout`) are kept for the full set, its file stands as that budget and seed's run. Otherwise rename it to `rlm_pilot_b<B>_s<S>.json`: the `rlm_` prefix keeps its cost in the cap, and `report.py` skips `rlm_pilot_*` (ticket 22).
- The `uv sync --extra neural` in Docker takes 10 to 40 minutes on this network; reuse a named venv volume.
