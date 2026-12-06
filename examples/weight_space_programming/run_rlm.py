"""The LM condition: a `RecursiveLanguageModelAgent` writes the weights.

    python run_rlm.py --budget {0,10,25} --seed N --model openrouter/<id>
        --projected-cost USD --cap-usd USD

It reads the API key from the environment variable `API_KEY_VARIABLE`, and refuses
to start when the cost of the earlier runs plus `--projected-cost` would exceed
`--cap-usd`. The result goes to `results/rlm_b<budget>_s<seed>.json` and the agent's
messages to `results/trajectories/rlm_b<budget>_s<seed>.json`.
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import task

import synalinks
from synalinks.src.optimizers.weight_space_programmer import COUNTERS

API_KEY_VARIABLE = "OPENROUTER_API_KEY"  # the one litellm reads for `openrouter/...`
RESULTS = Path(__file__).parent / "results"


def check_api_key():
    if not os.environ.get(API_KEY_VARIABLE):
        raise SystemExit(f"Set {API_KEY_VARIABLE} to your OpenRouter API key.")


def check_cap(results, projected_cost, cap_usd):
    """Refuse a run that would take the LM spend over `cap_usd`."""
    spent = sum(json.loads(f.read_text())["cost"] for f in results.glob("rlm_*.json"))
    if spent + projected_cost > cap_usd:
        raise SystemExit(
            f"Refusing to run: ${spent:.2f} spent plus ${projected_cost:.2f} projected "
            f"exceeds the ${cap_usd:.2f} cap."
        )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


async def main(budget, seed, model, projected_cost, cap_usd, results=RESULTS):
    path = results / f"rlm_b{budget}_s{seed}.json"
    check_api_key()
    check_cap(results, projected_cost, cap_usd)
    if path.exists():  # overwriting it would drop its cost from the spend of the cap
        raise SystemExit(f"{path} exists: delete it, or rename it keeping `rlm_` first.")
    optimizer = synalinks.WeightSpaceProgrammer(
        language_model=synalinks.LanguageModel(model=model, temperature=task.TEMPERATURE),
        max_evaluations=budget,
        max_iterations=task.MAX_ITERATIONS,
        timeout=task.TIMEOUT,
    )
    started = time.perf_counter()
    accuracy = await task.run(optimizer, seed)
    language_model = optimizer.language_model
    # `LanguageModel` swallows a failed call, so a bad key would still train and write.
    if not language_model.cumulated_calls:
        raise SystemExit("No language model call succeeded: check the key and the model.")
    result = {
        "budget": budget,
        "seed": seed,
        "test_accuracy": accuracy,
        **{name: getattr(optimizer, name) for name in COUNTERS},
        "evaluate_seconds": optimizer.evaluate_seconds,
        "wall_seconds": time.perf_counter() - started,
        "prompt_tokens": language_model.cumulated_prompt_tokens,
        "completion_tokens": language_model.cumulated_completion_tokens,
        "total_tokens": language_model.cumulated_tokens,
        "cost": language_model.cumulated_cost,  # US dollars
        "model": model,
    }
    # `None` when the agent call raised: the file still holds a list of messages.
    write_json(results / "trajectories" / path.name, optimizer.last_trajectory or [])
    write_json(path, result)
    print(f"test accuracy {accuracy:.3f}, cost ${result['cost']:.4f} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--budget", type=int, choices=[0, 10, 25], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", required=True, help="a litellm id, `openrouter/...`")
    parser.add_argument("--projected-cost", type=float, required=True, help="USD per run")
    parser.add_argument("--cap-usd", type=float, required=True)
    args = parser.parse_args()
    asyncio.run(
        main(args.budget, args.seed, args.model, args.projected_cost, args.cap_usd)
    )
