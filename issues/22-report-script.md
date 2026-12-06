

## Notes from tickets 19 and 21 (2026-12-07)

- RLM result fields: `budget`, `seed`, `test_accuracy`, the five counters, `evaluate_seconds`, `wall_seconds`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost` (US dollars), `model`. Random search: the same without tokens, `cost` and `model`. Backprop: `seed`, `learning_rate`, `test_accuracy`, `validation_accuracy` (per rate), `wall_seconds`.
- Skip `rlm_pilot_*.json` in the conditions: it counts in the cap only (ticket 20).
- A trajectory file holds `[]` when the agent call raised.
