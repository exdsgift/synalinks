"""The supplanted module: a `Decision` reads each test row and diagnoses it.

    python run_decision.py --model <provider>/<id> --projected-cost USD --cap-usd USD

One pass over the 200 test rows, one LM call per row. It reads the API key from the
variable `guards.API_KEY_VARIABLES` names for the model's provider, and refuses to
start when the cost of the earlier runs plus `--projected-cost` would exceed
`--cap-usd`. The result goes to `results/decision.json`.
"""

import argparse
import asyncio
import time
from pathlib import Path

import guards
import task

import synalinks

RESULTS = Path(__file__).parent / "results"


async def main(model, projected_cost, cap_usd, results=RESULTS):
    path = results / "decision.json"
    guards.check_api_key(model)
    guards.check_cap(results, projected_cost, cap_usd)
    if path.exists():  # overwriting it would drop its cost from the spend of the cap
        raise SystemExit(
            f"{path} exists: a run never overwrites a file. Move it to a subfolder of "
            "`results/`, where its cost still counts in the cap."
        )
    language_model = synalinks.LanguageModel(model=model)
    program = await task.build_decision_program(language_model)
    x_test, y_test = task.test_data()
    started = time.perf_counter()
    predictions, seconds = await task.predict(program, x_test, "choice", task.CONCURRENCY)
    # `LanguageModel` swallows a failed call, so a bad key would still answer and write.
    if not language_model.cumulated_calls:
        raise SystemExit("No language model call succeeded: check the key and the model.")
    cost = language_model.cumulated_cost  # US dollars
    result = {
        **task.scores([row.label for row in y_test], predictions),
        "failed_predictions": predictions.count(None),
        "seconds_per_prediction": sum(seconds) / len(seconds),
        "wall_seconds": time.perf_counter() - started,
        "prompt_tokens": language_model.cumulated_prompt_tokens,
        "completion_tokens": language_model.cumulated_completion_tokens,
        "total_tokens": language_model.cumulated_tokens,
        "cost": cost,
        "cost_per_1000": cost / len(x_test) * 1000,
        "model": model,
    }
    guards.write_json(path, result)
    print(f"test accuracy {result['test_accuracy']:.3f}, cost ${cost:.4f} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="a litellm id: `openrouter/...`, `anthropic/...` or `openai/...`",
    )
    parser.add_argument("--projected-cost", type=float, required=True, help="USD in all")
    parser.add_argument("--cap-usd", type=float, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.model, args.projected_cost, args.cap_usd))
