"""The methods without a language model, on hundreds of draws of the labelled rows.

    python many_draws.py [--draws 300]

The three seeds of an experiment draw three sets of N labelled rows, and at N = 16 one
lucky or unlucky set moves the mean by 0.1. This script draws hundreds, scores the same
200 test rows, and writes the test accuracies to `results/many_draws.json`, which
`report.py` reads. Seed `s` draws the rows of the committed runs of seed `s`. Each method
trains on the N / 2 training rows:
- `backprop` and `backprop_scaled`: a NumPy copy of `run_backprop.py`. The script writes
  nothing if a committed run at N = 16, 64 or 256 differs by more than one row. It computes in float64: on the raw values, float32 rounding alone moves
  one of those runs by 7 rows.
- `logistic`: logistic regression with an L2 penalty of 1 on standardized fields.

It also scores, on all 569 rows, the networks that the agent wrote without seeing a row
(budget 0), and a rule that needs no label and no language model: the mean of the ten
fields, each mapped to 0..1 by its documented range, is malignant above a cut.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "numpy")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per run, one thread each

import numpy as np
import task

RESULTS = Path(__file__).parent / "results"
LEARNING_RATES = (1e-3, 3e-3, 1e-2)  # of `run_backprop.py`, as the number of epochs
EPOCHS = 500
MALIGNANT, BENIGN = range(len(task.LABELS))


def arrays(split):
    """The features and the label indices of `(x, y)`."""
    x, y = split
    return (
        np.array([list(row.get_json().values()) for row in x]),
        np.array([task.LABELS.index(row.label) for row in y]),
    )


def scale(x):
    low, high = task.RANGES.T
    return (x - low) / (high - low)


def forward(weights, x):
    """The hidden activations and the logits."""
    kernel, bias, out_kernel, out_bias = weights
    hidden = np.maximum(x @ kernel + bias, 0)
    return hidden, hidden @ out_kernel + out_bias


def adam(weights, x, y, rate):
    """`weights` after `EPOCHS` full-batch steps of Keras's Adam on the cross-entropy."""
    weights = [w.copy() for w in weights]
    first, second = ([np.zeros_like(w) for w in weights] for _ in range(2))
    targets = np.eye(len(task.LABELS))[y]
    for step in range(1, EPOCHS + 1):
        hidden, logits = forward(weights, x)
        exps = np.exp(logits - logits.max(axis=1, keepdims=True))
        error = (exps / exps.sum(axis=1, keepdims=True) - targets) / len(x)
        back = (error @ weights[2].T) * (hidden > 0)
        gradients = (x.T @ back, back.sum(0), hidden.T @ error, error.sum(0))
        size = rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
        for w, m, v, g in zip(weights, first, second, gradients):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            w -= size * m / (np.sqrt(v) + 1e-7)
    return weights


def backprop(seed, n, scaled):
    """The test accuracy at the learning rate that is best on the validation rows."""
    splits = [arrays(split) for split in (*task.labelled_data(seed, n), task.test_data())]
    (x, y), val, test = ((scale(x) if scaled else x, y) for x, y in splits)
    start = [w.astype("float64") for w in task.starting_network(seed).get_weights()]
    best = -1.0, None
    for rate in LEARNING_RATES:
        weights = adam(start, x, y, rate)
        on_val, on_test = (
            float(np.mean(forward(weights, x)[1].argmax(axis=1) == y))
            for x, y in (val, test)
        )
        if on_val > best[0]:  # the lowest rate of a tie
            best = on_val, on_test
    return best[1]


def logistic_regression(x, y):
    """A function that predicts the label of each row, fitted by Newton's method."""
    if len(set(y)) == 1:
        return lambda rows: np.full(len(rows), y[0])
    center, spread = x.mean(axis=0), x.std(axis=0)

    def columns(rows):
        return np.column_stack([(rows - center) / spread, np.ones(len(rows))])

    design = columns(x)
    weights = np.zeros(design.shape[1])
    penalty = np.diag([1.0] * x.shape[1] + [0.0])  # none on the intercept
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ weights))
        gradient = design.T @ (p - y) + penalty @ weights
        hessian = (design.T * (p * (1 - p))) @ design + penalty
        weights -= np.linalg.solve(hessian, gradient)
    return lambda rows: (columns(rows) @ weights > 0).astype(int)


def job(arguments):
    method, seed, n = arguments
    if method.startswith("backprop"):
        return round(backprop(seed, n, scaled=method == "backprop_scaled"), 3)
    train, (x_test, y_test) = (
        arrays(split) for split in (task.labelled_data(seed, n)[0], task.test_data())
    )
    return round(float(np.mean(logistic_regression(*train)(x_test) == y_test)), 3)


def written_network(name):
    """The accuracy of the saved network of a run, on the test rows and on all rows."""
    network = json.loads((RESULTS / "networks" / f"{name}.json").read_text())
    layers = json.loads(network["architecture"])["config"]["layers"]
    activations = [
        layer["config"]["activation"]
        for layer in layers
        if layer["class_name"] == "Dense"
    ]
    if activations != ["relu", "linear"]:
        raise SystemExit(f"{name} is not a network with one ReLU layer: {activations}.")
    weights = [np.reshape(w["values"], w["shape"]) for w in network["weights"]]
    return tuple(
        float(np.mean(forward(weights, x)[1].argmax(axis=1) == y))
        for x, y in map(arrays, (task.test_data(), task.all_data()))
    )


def equal_weights():
    """The accuracy on all rows of the rule with no language model, by its cut."""
    x, y = arrays(task.all_data())
    score = scale(x).mean(axis=1)
    return {
        name: round(float(np.mean(np.where(score > cut, MALIGNANT, BENIGN) == y)), 3)
        for name, cut in (
            ("the middle of the ranges", 0.5),
            ("the median of the rows", np.median(score)),
        )
    }


def main(draws, results=RESULTS):
    jobs = [
        (method, seed, n)
        for method in ("backprop", "backprop_scaled", "logistic")
        for n in task.SIZES
        for seed in range(draws)
    ]
    with ProcessPoolExecutor() as pool:
        accuracies = list(pool.map(job, jobs, chunksize=5))
    output = {}
    for (method, seed, n), accuracy in zip(jobs, accuracies):
        output.setdefault(f"{method}_n{n}", []).append(accuracy)
        path = results / f"{method}_n{n}_s{seed}.json"
        if path.exists():
            recorded = json.loads(path.read_text())["test_accuracy"]
            if abs(accuracy - recorded) > 1.5 / task.TEST_SIZE:
                raise SystemExit(f"{path.stem} is {accuracy}, recorded as {recorded}.")
    output["written_without_rows"] = {
        path.stem: written_network(path.stem)
        for path in sorted((results / "networks").glob("rlm_b0_*.json"))
    }
    output["equal_weights"] = equal_weights()
    path = results / "many_draws.json"
    lines = [f' "{key}": {json.dumps(value)}' for key, value in output.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"-> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--draws", type=int, default=300)
    main(parser.parse_args().draws)
