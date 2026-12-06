# LLM, cost budget and available time

Type: grilling
Status: resolved
Blocked by:

## Question

Which LM(s) will drive the agent (API provider and model, or local via Ollama), what money/credit budget is available for the experiments, and how many hours per week can go into the hackathon until 2027-01-15? This sizes the experiment (task size, number of runs, seeds) and the smoke test.

## Answer

- LM: two tiers. A cheap model during development and smoke tests; a strong coding/tool-use model (Sonnet 5.5 class) for the final runs. Provider most likely OpenRouter (litellm `openrouter/...`); no API key yet, the user adds it later. Until then all work runs on mocked LMs.
- Money: hard cap of €30 for the final experiments.
- Time: about 6 h/week until 2027-01-15 (≈35 h total, holidays included). Sizes the effort to the core pieces, tests and one experiment task; a second task or extra baselines only if budget and time remain.
