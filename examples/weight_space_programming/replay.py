"""Replay a run with several proposals without a language model, to get its networks.

    python replay.py rlm_h1_k6_b25_s0

The recorded messages of the agent stand in for the language model. All the rest runs
again: the sandbox, `propose`, `evaluate`, `submit` and the `fit`. Each proposal must
take the recorded number of agent turns and keep a network of the recorded size,
validation reward and test accuracy, and the counters of the optimizer must end at the
recorded totals, or the script stops and writes nothing. The network kept after each
proposal goes to `results/networks/`, under the name of the run, and `report.py` draws
the ones of `rlm_h1_k6_b25_s0`. No key and no cost: it takes about 2 minutes.

`rlm_h1_k6_b25_s2` does not replay: two of its snippets hit the time limit of the sandbox
when it was recorded, and how far they had gone was not saved.
"""

import argparse
import asyncio
import json
from unittest import mock

import task
from run_rlm import RESULTS
from run_rlm import make_optimizer
from run_rlm import write_json

from synalinks.src.optimizers.weight_space_programmer import COUNTERS

PER_PROPOSAL = ("agent_turns", "layer_widths", "val_reward", "test_accuracy")


def check(name, replayed, recorded):
    """Stop unless the proposals and the counters of a replay are the recorded ones."""
    pairs = zip(replayed["proposals"], recorded["proposals"], strict=True)
    compared = [(f"Proposal {n}", *pair, PER_PROPOSAL) for n, pair in enumerate(pairs, 1)]
    for part, new, old, keys in [*compared, ("The total", replayed, recorded, COUNTERS)]:
        for key in keys:
            if new[key] != old[key]:
                raise SystemExit(
                    f"{part} of {name} does not replay: {key} is {new[key]}, "
                    f"recorded as {old[key]}."
                )


async def main(name, results=RESULTS):
    recorded = json.loads((results / f"{name}.json").read_text())
    trajectories = json.loads((results / "trajectories" / f"{name}.json").read_text())
    replies = [
        {"choices": [{"message": message}]}
        for trajectory in trajectories
        for message in trajectory
        if message["role"] == "assistant"
    ]
    optimizer = make_optimizer("ollama/replay", recorded["budget"])
    recorder = task.Proposals(optimizer)
    # An MLP of `h` hidden units has 2h + h weights, then 2h + 2.
    hidden = (recorded["start_parameters"] - 2) // 5
    with mock.patch("litellm.acompletion", side_effect=replies):
        _, _, records, _ = await task.run(
            optimizer,
            recorded["seed"],
            hidden,
            len(trajectories),
            recorder,
            recorded.get("data_seed", task.DATA_SEED),
        )
    totals = {counter: getattr(optimizer, counter) for counter in COUNTERS}
    check(name, {"proposals": records, **totals}, recorded)
    path = results / "networks" / f"{name}.json"
    write_json(path, recorder.networks)
    print(f"{len(records)} proposals replayed as recorded -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", help="a run of `results/` with several proposals")
    asyncio.run(main(parser.parse_args().name))
