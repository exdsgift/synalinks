"""The baselines without a language model, on hundreds of seeds.

    python many_seeds.py [--seeds 300] [--new-data-seeds 1000]

Three seeds say little about a baseline that costs nothing, and a run through the
framework takes about a minute. This is a NumPy copy of the loops of
`run_random_search.py`: it first repeats every `random_*` and `es_*` result of
`results/`, and stops if one test accuracy differs. It then writes the test accuracy after
each proposal to `results/many_seeds.json`, which `report.py` reads.

It adds three strategies to random search and the (1+1)-ES:
- `wide`: random search over weights drawn from N(0, 1), not around the start;
- `grow`: the (1+1)-ES, whose child also gets a new random unit half of the time;
- `add`: each child is the best network plus one random unit, kept only if it is better.

`es3` is the (1+1)-ES with a first step of 0.3 instead of 0.1. The last two can solve the
task from 1 hidden unit, and are also run on new draws of the rings: the replication of
`report.py` compares the language model with them.
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "numpy")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per run, one thread each

import numpy as np
import task

RESULTS = Path(__file__).parent / "results"
SIGMA = {"random": 0.1, "es": 0.1, "es3": 0.3, "grow": 0.3}  # the first step
STRATEGIES = {
    "random": "Random search",
    "wide": "Random search, N(0, 1) weights",
    "es": "(1+1)-ES",
    "es3": "(1+1)-ES, first step 0.3",
    "grow": "(1+1)-ES that adds units",
    "add": "Adding random units",
}
GROWING = ("grow", "add")
NEW_DATA = 1000  # the data seed of run `s` on new data is `NEW_DATA + s`


def arrays(data_seed=task.DATA_SEED):
    """`(points, ring index)` of the three splits, as the network reads them."""
    return [
        (
            np.array([[p.x0, p.x1] for p in x], dtype="float32"),
            np.array([task.LABELS.index(p.label) for p in y]),
        )
        for x, y in task.make_data(data_seed)
    ]


def start(seed, hidden):
    weights = task.starting_network(seed, hidden).get_weights()
    return [np.asarray(w, dtype="float64") for w in weights]


def accuracy(weights, split):
    points, ring = split
    # Keras computes in float32.
    kernel, bias, out_kernel, out_bias = (w.astype("float32") for w in weights)
    logits = np.maximum(points @ kernel + bias, 0) @ out_kernel + out_bias
    return float((logits.argmax(axis=1) == ring).mean())


def perturb(weights, rng, sigma):
    return [w + rng.normal(0, sigma, w.size).reshape(w.shape) for w in weights]


def add_unit(weights, rng):
    """The network with one more hidden unit, its five weights drawn from N(0, 1)."""
    kernel, bias, out_kernel, out_bias = weights
    return [
        np.column_stack([kernel, rng.normal(0, 1, 2)]),
        np.append(bias, rng.normal()),
        np.vstack([out_kernel, rng.normal(0, 1, 2)]),
        out_bias,
    ]


def search(strategy, parent, budget, rng, sigma, train):
    """The network that one proposal ends with, and the step it leaves to the next."""
    climbs = strategy not in ("random", "wide")
    best, reward = parent, accuracy(parent, train) if climbs else -1.0
    for _ in range(budget):
        if strategy == "random":
            child = perturb(parent, rng, sigma)
        elif strategy == "wide":
            child = [rng.normal(0, 1, w.shape) for w in parent]
        elif strategy == "add":
            child = add_unit(best, rng)
        else:
            grows = strategy == "grow" and rng.random() < 0.5
            child = perturb(add_unit(best, rng) if grows else best, rng, sigma)
        child_reward = accuracy(child, train)
        # A tie replaces the best network of the ES, as in `run_random_search.py`.
        ties = strategy in ("es", "es3", "grow")
        success = child_reward > reward or (ties and child_reward == reward)
        if success:
            best, reward = child, child_reward
        if ties:
            size = sum(w.size for w in best)
            sigma *= math.exp((success - 0.2) / math.sqrt(size + 1))
    return best, sigma


def keep(kept, child, rows):
    """The `(weights, reward, rows measured)` that the optimizer keeps after a proposal.

    It ranks by a lower confidence bound on the validation reward. It measures the kept
    network on the validation rows twice per proposal: as the parent, before it compares,
    and at the end of the epoch.
    """
    pool = [(*child, rows)]
    if kept:
        pool.insert(0, (*kept[:2], kept[2] + rows))
    weights, reward, count = max(pool, key=lambda c: c[1] - 0.25 / math.sqrt(c[2]))
    return weights, reward, count + rows


def run(strategy, budget, seed, hidden=task.HIDDEN, proposals=1, data_seed=0):
    """The test accuracy after each proposal."""
    train, val, test = arrays(data_seed)
    rng = np.random.default_rng(seed)
    parent, sigma = start(seed, hidden), SIGMA.get(strategy)
    kept, accuracies = None, []
    for _ in range(proposals):
        child, sigma = search(strategy, parent, budget, rng, sigma, train)
        kept = keep(kept, (child, accuracy(child, val)), len(val[1]))
        parent = kept[0]
        accuracies.append(round(accuracy(parent, test), 3))
    return accuracies


def check(results):
    """Stop unless the copy gives every committed result; return how many it gave."""
    paths = [*results.glob("random_*.json"), *results.glob("es_*.json")]
    for path in paths:
        recorded = json.loads(path.read_text())
        hidden = 1 if "_h1_" in path.stem else task.HIDDEN
        accuracies = run(
            path.stem.split("_")[0],
            recorded["budget"],
            recorded["seed"],
            hidden,
            len(recorded.get("proposals", [None])),
        )
        runs = recorded.get("proposals", [recorded])
        curve = [round(r["test_accuracy"], 3) for r in runs]
        if accuracies != curve:
            raise SystemExit(f"{path.stem} is {accuracies} here, recorded as {curve}.")
    return len(paths)


def conditions():
    """The `(strategy, budget, hidden, proposals)` of each condition, by its file key."""
    single = [(s, b, 8, 1) for b in (10, 25, 50) for s in ("random", "wide", "es", "es3")]
    small = [(s, 25, 1, k) for k in (1, 6) for s in ("random", "es", *GROWING)]
    several = [(s, 25, 8, 6) for s in ("random", "es", "es3", *GROWING)]
    return {f"{s}{task.variant(h, k)}_b{b}": (s, b, h, k) for s, b, h, k in
            [*single, *small, *several]}  # fmt: skip


def job(arguments):
    return run(*arguments)


def main(seeds, new_data_seeds, results=RESULTS):
    print(f"{check(results)} committed results repeated")
    output = {"fixed": {}, "new_data": {}}
    with ProcessPoolExecutor() as pool:
        for key, (strategy, budget, hidden, proposals) in conditions().items():
            sets = {"fixed": [(s, task.DATA_SEED) for s in range(seeds)]}
            if strategy in GROWING and (hidden, proposals) == (1, 6):
                sets["new_data"] = [(s, NEW_DATA + s) for s in range(new_data_seeds)]
            for name, pairs in sets.items():
                jobs = [(strategy, budget, s, hidden, proposals, d) for s, d in pairs]
                output[name][key] = list(pool.map(job, jobs, chunksize=10))
    path = results / "many_seeds.json"
    # One line per condition: a list per seed, with the accuracy after each proposal.
    lines = [
        f' "{name}": {{\n'
        + ",\n".join(f'  "{key}": {json.dumps(runs)}' for key, runs in group.items())
        + "\n }"
        for name, group in output.items()
    ]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"-> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--new-data-seeds", type=int, default=1000)
    args = parser.parse_args()
    main(args.seeds, args.new_data_seeds)
