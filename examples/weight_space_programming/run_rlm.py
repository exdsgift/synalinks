"""The LM condition: a `RecursiveLanguageModelAgent` writes the weights.

    python run_rlm.py --budget {0,10,25,50} --seed N --model <provider>/<id>
        --projected-cost USD --cap-usd USD [--hidden UNITS]

It reads the API key from the variable `API_KEY_VARIABLES` names for the model's
provider, and refuses to start when the cost of the earlier runs plus
`--projected-cost` would exceed `--cap-usd`. The result goes to
`results/rlm_b<budget>_s<seed>.json` and the agent's messages to
`results/trajectories/rlm_b<budget>_s<seed>.json`. A start with `--hidden` other than
the default 8 units writes `rlm_h<units>_b<budget>_s<seed>.json` instead.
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

# The variable litellm reads the key from, by the provider prefix of the model id.
API_KEY_VARIABLES = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}
RESULTS = Path(__file__).parent / "results"


def check_api_key(model):
    provider = model.split("/", 1)[0]
    variable = API_KEY_VARIABLES.get(provider)
    if variable is None:
        raise SystemExit(
            f"Unsupported provider `{provider}`: use {sorted(API_KEY_VARIABLES)}."
        )
    if not os.environ.get(variable):
        raise SystemExit(f"Set {variable} to your `{provider}` API key.")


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


async def main(
    budget, seed, model, projected_cost, cap_usd, results=RESULTS, hidden=task.HIDDEN
):
    path = results / f"rlm{task.variant(hidden)}_b{budget}_s{seed}.json"
    check_api_key(model)
    check_cap(results, projected_cost, cap_usd)
    if path.exists():  # overwriting it would drop its cost from the spend of the cap
        raise SystemExit(f"{path} exists: delete it, or rename it keeping `rlm_` first.")
    optimizer = synalinks.WeightSpaceProgrammer(
        language_model=synalinks.LanguageModel(model=model),
        max_evaluations=budget,
        max_iterations=task.MAX_ITERATIONS,
        timeout=task.TIMEOUT,
    )
    started = time.perf_counter()
    accuracy, size = await task.run(optimizer, seed, hidden)
    language_model = optimizer.language_model
    # `LanguageModel` swallows a failed call, so a bad key would still train and write.
    if not language_model.cumulated_calls:
        raise SystemExit("No language model call succeeded: check the key and the model.")
    result = {
        "budget": budget,
        "seed": seed,
        "test_accuracy": accuracy,
        **size,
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
    parser.add_argument("--budget", type=int, choices=[0, 10, 25, 50], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--model",
        required=True,
        help="a litellm id: `openrouter/...`, `anthropic/...` or `openai/...`",
    )
    parser.add_argument("--hidden", type=int, default=task.HIDDEN, help="start units")
    parser.add_argument("--projected-cost", type=float, required=True, help="USD per run")
    parser.add_argument("--cap-usd", type=float, required=True)
    args = parser.parse_args()
    asyncio.run(
        main(
            args.budget,
            args.seed,
            args.model,
            args.projected_cost,
            args.cap_usd,
            hidden=args.hidden,
        )
    )
