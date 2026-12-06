"""The random-search baseline: Gaussian perturbations of the parent's weights.

    python run_random_search.py --budget {10,25} --seed N

It needs no language model and no API key. The result goes to
`results/random_b<budget>_s<seed>.json`.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
from task import run

import synalinks
from synalinks.src.optimizers.weight_space_programmer import COUNTERS

STD = 0.1


class RandomSearch(synalinks.WeightSpaceProgrammer):
    """Keeps the best of `max_evaluations` random perturbations of the parent."""

    def __init__(self, seed, **kwargs):
        super().__init__(**kwargs)
        self.rng = np.random.default_rng(seed)

    async def _search(self, state):
        parent = state.candidates["parent"]
        for _ in range(self.max_evaluations):
            weights = [
                {**record, "values": self._perturb(record["values"])}
                for record in parent["weights"]
            ]
            candidate = await self._propose(parent["architecture"], weights)
            await self._evaluate(candidate["candidate_id"])
        best = state.best_evaluated
        return best[0] if best else None

    def _perturb(self, values):
        return (np.asarray(values) + self.rng.normal(0, STD, len(values))).tolist()


async def main(budget, seed):
    optimizer = RandomSearch(seed=seed, max_evaluations=budget)
    started = time.perf_counter()
    accuracy = await run(optimizer, seed)
    result = {
        "budget": budget,
        "seed": seed,
        "test_accuracy": accuracy,
        **{name: getattr(optimizer, name) for name in COUNTERS},
        "evaluate_seconds": optimizer.evaluate_seconds,
        "wall_seconds": time.perf_counter() - started,
    }
    path = Path(__file__).parent / "results" / f"random_b{budget}_s{seed}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(f"test accuracy {accuracy:.3f} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=[10, 25], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.budget, args.seed))
