"""The LM condition: a `RecursiveLanguageModelAgent` writes the weights.

    python run_rlm.py --budget {0,25} --n {16,64,256} --seed N --model <provider>/<id>
        --projected-cost USD --cap-usd USD

It reads the API key from the variable `guards.API_KEY_VARIABLES` names for the model's
provider, and refuses to start when the cost of the earlier runs plus
`--projected-cost` would exceed `--cap-usd`. The result goes to
`results/rlm_b<budget>_n<n>_s<seed>.json`, the agent's messages to
`results/trajectories/` and the network it ends with to `results/networks/`, under the
same name.
"""

import argparse
import asyncio
import time
from pathlib import Path

import guards
import task

import synalinks
from synalinks.src.optimizers.weight_space_programmer import COUNTERS

RESULTS = Path(__file__).parent / "results"
FOLDERS = ("trajectories", "networks")


async def main(budget, n, seed, model, projected_cost, cap_usd, results=RESULTS):
    path = results / f"rlm_b{budget}_n{n}_s{seed}.json"
    guards.check_api_key(model)
    guards.check_cap(results, projected_cost, cap_usd)
    # Overwriting the result would drop its cost from the spend of the cap.
    for existing in (path, *(results / folder / path.name for folder in FOLDERS)):
        if existing.exists():
            raise SystemExit(
                f"{existing} exists: a run never overwrites a file. Move it to a "
                "subfolder of `results/`, where its cost still counts in the cap."
            )
    optimizer = synalinks.WeightSpaceProgrammer(
        language_model=synalinks.LanguageModel(model=model),
        max_evaluations=budget,
        max_iterations=task.MAX_ITERATIONS,
        timeout=task.TIMEOUT,
    )
    started = time.perf_counter()
    scores, network = await task.run(optimizer, seed, n)
    language_model = optimizer.language_model
    # `LanguageModel` swallows a failed call, so a bad key would still train and write.
    if not language_model.cumulated_calls:
        raise SystemExit("No language model call succeeded: check the key and the model.")
    result = {
        "budget": budget,
        "n": n,
        "seed": seed,
        **scores,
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
    guards.write_json(
        results / "trajectories" / path.name, optimizer.last_trajectory or []
    )
    guards.write_json(results / "networks" / path.name, network)
    guards.write_json(path, result)
    print(
        f"test accuracy {scores['test_accuracy']:.3f}, cost ${result['cost']:.4f} -> {path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--budget", type=int, choices=[0, 25], required=True)
    parser.add_argument("--n", type=int, choices=task.SIZES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--model",
        required=True,
        help="a litellm id: `openrouter/...`, `anthropic/...` or `openai/...`",
    )
    parser.add_argument("--projected-cost", type=float, required=True, help="USD per run")
    parser.add_argument("--cap-usd", type=float, required=True)
    args = parser.parse_args()
    asyncio.run(
        main(
            args.budget,
            args.n,
            args.seed,
            args.model,
            args.projected_cost,
            args.cap_usd,
        )
    )
