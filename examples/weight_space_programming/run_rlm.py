"""The LM condition: a `RecursiveLanguageModelAgent` writes the weights.

    python run_rlm.py --budget {0,10,25,50} --seed N --model <provider>/<id>
        --projected-cost USD [--cap-usd USD] [--hidden UNITS] [--proposals K]
        [--new-data]

It reads the API key from the variable `API_KEY_VARIABLES` names for the model's
provider, and refuses to start when the money spent so far plus `--projected-cost`
would exceed `--cap-usd`, the 32.40 dollars of the hackathon. What counts as spent is
the cost that the result files of this folder and of the supplanting demo's record,
plus the 1.90 dollars outside both. The result goes to
`results/rlm_b<budget>_s<seed>.json`, and the agent's messages and the network kept after
each proposal to the same name in `results/trajectories/` and `results/networks/`. A run
refuses to overwrite any of them.
A start with `--hidden` other than the default 8 units writes
`rlm_h<units>_b<budget>_s<seed>.json` instead.

With `--proposals K` above 1, the optimizer makes K proposals in one `fit`, each from the
best network so far, and the budget is that of each proposal. The result then holds a
`proposals` list, the file name carries `_k<K>` (`rlm_k6_b25_s0.json`), and the
trajectory file holds the list of the K trajectories.

`--new-data` draws the rings with the run's seed, where every other run shares one draw.
Its result records that `data_seed`, and its name carries `_new`.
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
# The cap of the hackathon, 30 euros at the ECB reference rate of 1.0801 USD per EUR, is
# shared with the supplanting demo, whose `results/` folder records what it spent.
CAP_USD = 32.40
EARLIER = (Path(__file__).parent.parent / "supplanting_decision" / "results",)
# Spent outside both `results/` folders: the pilot, the development runs and the first
# full set of this experiment.
OUTSIDE_USD = 1.90


def check_api_key(model):
    provider = model.split("/", 1)[0]
    variable = API_KEY_VARIABLES.get(provider)
    if variable is None:
        raise SystemExit(
            f"Unsupported provider `{provider}`: use {sorted(API_KEY_VARIABLES)}."
        )
    if not os.environ.get(variable):
        raise SystemExit(f"Set {variable} to your `{provider}` API key.")


def recorded_cost(results):
    """The cost that the result files of `results` record, wherever they lie in it: a
    result moved to a subfolder, or set aside from the report, is money spent. The
    agent messages (`trajectories/`) are not results, and a result of a condition that
    uses no language model records no cost."""
    files = (
        f
        for f in results.rglob("*.json")
        if not {"trajectories", "networks"} & set(f.relative_to(results).parts)
    )
    return sum(json.loads(f.read_text()).get("cost", 0) for f in files)


def check_cap(results, projected_cost, cap_usd):
    """Refuse a run that would take the LM spend over `cap_usd`.

    The check does not cover a run that crashes after its LM calls, which leaves no
    result file, nor two runs that start at once.
    """
    if projected_cost < 0:
        raise SystemExit(f"The projected cost must not be negative: ${projected_cost}.")
    spent = OUTSIDE_USD + sum(recorded_cost(folder) for folder in (results, *EARLIER))
    if spent + projected_cost > cap_usd:
        raise SystemExit(
            f"Refusing to run: ${spent:.2f} spent plus ${projected_cost:.2f} projected "
            f"exceeds the ${cap_usd:.2f} cap."
        )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def make_optimizer(model, budget):
    return synalinks.WeightSpaceProgrammer(
        language_model=synalinks.LanguageModel(model=model),
        max_evaluations=budget,
        max_iterations=task.MAX_ITERATIONS,
        timeout=task.TIMEOUT,
        population_size=1,  # each proposal starts from the best network so far
    )


async def main(
    budget,
    seed,
    model,
    projected_cost,
    cap_usd,
    results=RESULTS,
    hidden=task.HIDDEN,
    proposals=1,
    new_data=False,
):
    tag = task.variant(hidden, proposals, new_data)
    path = results / f"rlm{tag}_b{budget}_s{seed}.json"
    check_api_key(model)
    check_cap(results, projected_cost, cap_usd)
    # Overwriting a result would drop its cost from the cap, and a trajectory is the only
    # record of what the agent did.
    copies = [results / folder / path.name for folder in ("trajectories", "networks")]
    for leftover in (path, *copies):
        if leftover.exists():
            raise SystemExit(
                f"{leftover} exists: move it to "
                f"{results / 'excluded' / leftover.relative_to(results)}, "
                "where the cap still counts it."
            )
    optimizer = make_optimizer(model, budget)
    started = time.perf_counter()
    data = {"data_seed": seed} if new_data else {}
    recorder = task.Proposals(optimizer)
    accuracy, size, records, trajectories = await task.run(
        optimizer, seed, hidden, proposals, recorder, **data
    )
    language_model = optimizer.language_model
    # `LanguageModel` swallows a failed call, so a bad key would still train and write.
    if not language_model.cumulated_calls:
        raise SystemExit("No language model call succeeded: check the key and the model.")
    result = {
        "budget": budget,
        "seed": seed,
        **data,
        "test_accuracy": accuracy,
        **size,
        **{name: getattr(optimizer, name) for name in COUNTERS},
        "evaluate_seconds": optimizer.evaluate_seconds,
        "wall_seconds": time.perf_counter() - started,
        "prompt_tokens": language_model.cumulated_prompt_tokens,
        "completion_tokens": language_model.cumulated_completion_tokens,
        "total_tokens": language_model.cumulated_tokens,
        "cost": language_model.cumulated_cost,  # US dollars
        # Calls given up after every attempt: the run went on without their answer.
        "failed_calls": language_model.cumulated_failed_calls,
        "model": model,
    }
    if proposals > 1:
        result["proposals"] = records
    # A proposal whose agent call raised has no messages: the file still holds lists.
    trajectory = trajectories if proposals > 1 else trajectories[0]
    write_json(results / "trajectories" / path.name, trajectory)
    write_json(results / "networks" / path.name, recorder.networks)
    write_json(path, result)
    print(f"test accuracy {accuracy:.3f}, cost ${result['cost']:.4f} -> {path}")


def parse_args(argv=None):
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
    parser.add_argument(
        "--proposals",
        type=int,
        default=1,
        choices=range(1, 11),
        metavar="K",
        help="proposals in one run, from 1 to 10",
    )
    parser.add_argument("--new-data", action="store_true", help="draw new rings")
    parser.add_argument("--projected-cost", type=float, required=True, help="USD per run")
    parser.add_argument("--cap-usd", type=float, default=CAP_USD)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(
        main(
            args.budget,
            args.seed,
            args.model,
            args.projected_cost,
            args.cap_usd,
            hidden=args.hidden,
            proposals=args.proposals,
            new_data=args.new_data,
        )
    )
