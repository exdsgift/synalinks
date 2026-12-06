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
