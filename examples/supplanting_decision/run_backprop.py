"""The gradient-trained reference: Adam on the starting network, under JAX.

    python run_backprop.py --n {16,64,256,369} --seed N [--scaled]

It trains on the same rows as the other conditions: `n` labelled rows, half to train
and half to choose the learning rate (369 is every row outside the test set). It needs
no language model and no API key. The result goes to
`results/backprop_n<n>_s<seed>.json`.

`--scaled` maps each feature to 0..1 with the documented range that its description
gives the agent, and writes `results/backprop_scaled_n<n>_s<seed>.json`. It was added
after the language model runs: the criterion compares the raw inputs.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"  # before anything imports Keras

import keras
import numpy as np
import task

import guards

LEARNING_RATES = (1e-3, 3e-3, 1e-2)
EPOCHS = 500
# The (minimum, maximum) that the description of each feature documents, in order.
RANGES = np.array(
    [
        re.search(r"range ([\d.]+) to ([\d.]+)\.$", node["description"]).groups()
        for node in task.Features.get_schema()["properties"].values()
    ],
    dtype="float32",
)
RESULTS = Path(__file__).parent / "results"


def numpy_weights(seed):
    """The weights of `task.starting_network(seed)` as the other conditions get them.

    A process binds one Keras backend, and the same seed initializes the network
    differently under jax: a NumPy process draws the weights.
    """
    code = (
        "import json, task; "
        f"network = task.starting_network({seed}); "
        "print(json.dumps([w.tolist() for w in network.get_weights()]))"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parent,
        env={**os.environ, "KERAS_BACKEND": "numpy"},
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout
    return [np.array(w, dtype="float32") for w in json.loads(output)]


def arrays(split, scaled=False):
    """The features, in the order of `task.Features`, and the label indices."""
    x, y = split
    features = np.array([list(row.get_json().values()) for row in x], dtype="float32")
    if scaled:
        low, high = RANGES.T
        features = (features - low) / (high - low)
    return features, np.array([task.LABELS.index(row.label) for row in y], dtype="int32")


def predict(network, features):
    return np.argmax(network.predict(features, verbose=0), axis=1)


def main(n, seed, scaled=False, results=RESULTS):
    path = results / f"backprop{'_scaled' if scaled else ''}_n{n}_s{seed}.json"
    if path.exists():
        raise SystemExit(
            f"{path} exists: delete it, or move it to a subfolder of `results/`."
        )
    train, val = (arrays(split, scaled) for split in task.labelled_data(seed, n))
    x_test, y_test = arrays(task.test_data(), scaled)
    start = numpy_weights(seed)
    # The architecture only: `set_weights` replaces the jax initialization.
    network = task.starting_network(seed)
    val_accuracy, test_scores = {}, {}
    started = time.perf_counter()  # the training only, not the start of the processes
    for rate in LEARNING_RATES:
        network.set_weights(start)
        assert all(np.array_equal(a, b) for a, b in zip(network.get_weights(), start))
        network.compile(
            optimizer=keras.optimizers.Adam(rate),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        x, y = train
        network.fit(x, y, batch_size=len(x), epochs=EPOCHS, shuffle=False, verbose=0)
        val_accuracy[rate] = float(np.mean(predict(network, val[0]) == val[1]))
        predicted = predict(network, x_test)
        test_scores[rate] = task.scores(
            [task.LABELS[i] for i in y_test], [task.LABELS[i] for i in predicted]
        )
        print(f"lr {rate}: validation accuracy {val_accuracy[rate]:.3f}")
    # `max` keeps the first of a tie, the lowest rate: ties are common on few rows.
    best = max(LEARNING_RATES, key=val_accuracy.get)
    result = {
        "n": n,
        "seed": seed,
        "learning_rate": best,
        **test_scores[best],
        "validation_accuracy": val_accuracy,
        "test_scores": test_scores,  # every rate, to see what a tie-break chose
        "wall_seconds": time.perf_counter() - started,
    }
    guards.write_json(path, result)
    print(f"test accuracy {result['test_accuracy']:.3f} at lr {best} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[*task.SIZES, 369], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scaled", action="store_true")
    args = parser.parse_args()
    main(args.n, args.seed, args.scaled)
