"""The gradient-trained reference: Adam on the starting network, under JAX.

    python run_backprop.py --seed N [--hidden UNITS]

It needs no language model and no API key. The result goes to
`results/backprop_s<seed>.json`, or `backprop_h<units>_s<seed>.json` for a start other
than the default 8 hidden units.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"  # before anything imports Keras

import keras
import numpy as np
import task

LEARNING_RATES = (1e-3, 3e-3, 1e-2)
EPOCHS = 500
RESULTS = Path(__file__).parent / "results"


def numpy_weights(seed, hidden):
    """The weights of `task.starting_network(seed)` as the other conditions get them.

    A process binds one Keras backend, and the same seed initializes the network
    differently under jax: a NumPy process draws the weights.
    """
    code = (
        "import json, task; "
        f"network = task.starting_network({seed}, {hidden}); "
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


def arrays(split):
    """The features, in the order x0, x1, and the label indices of `task.LABELS`."""
    x, y = split
    features = np.array([[row.x0, row.x1] for row in x], dtype="float32")
    return features, np.array([task.LABELS.index(row.label) for row in y], dtype="int32")


def accuracy(network, split):
    x, y = split
    metrics = network.evaluate(x, y, batch_size=len(x), verbose=0, return_dict=True)
    return float(metrics["accuracy"])


def main(seed, hidden, results=RESULTS):
    started = time.perf_counter()
    train, val, test = (arrays(split) for split in task.make_data())
    start = numpy_weights(seed, hidden)
    # The architecture only: `set_weights` replaces the jax initialization.
    network = task.starting_network(seed, hidden)
    val_accuracy, test_accuracy = {}, {}
    for rate in LEARNING_RATES:
        network.set_weights(start)
        assert all(np.array_equal(a, b) for a, b in zip(network.get_weights(), start))
        network.compile(
            optimizer=keras.optimizers.Adam(rate),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        x, y = train
        network.fit(x, y, batch_size=len(x), epochs=EPOCHS, shuffle=False, verbose=0)
        val_accuracy[rate] = accuracy(network, val)
        test_accuracy[rate] = accuracy(network, test)
        print(f"lr {rate}: validation accuracy {val_accuracy[rate]:.3f}")
    # `max` keeps the first of a tie, the lowest rate: ties are common on 200 rows.
    best = max(LEARNING_RATES, key=val_accuracy.get)
    result = {
        "seed": seed,
        "learning_rate": best,
        "test_accuracy": test_accuracy[best],
        "validation_accuracy": val_accuracy,
        "wall_seconds": time.perf_counter() - started,
    }
    path = results / f"backprop{task.variant(hidden)}_s{seed}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(f"test accuracy {test_accuracy[best]:.3f} at lr {best} -> {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=task.HIDDEN, help="start units")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(args.seed, args.hidden)
