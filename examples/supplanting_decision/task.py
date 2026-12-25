"""The fixed task of the supplanting experiment.

Diagnose a breast mass as malignant or benign from ten measurements of its cell nuclei
(Breast Cancer Wisconsin, Diagnostic). Every script imports this module, so that all
conditions share the data, the starting network, the program and the `fit` call. The
`Decision` that the network supplants reads the same `Features`.
"""

import asyncio
import csv
import functools
import os
import re
import time
from pathlib import Path
from typing import Literal

import numpy as np

import synalinks

CSV = Path(__file__).parent / "breast_cancer.csv"
DATA_SEED = 0  # the test set is the same for every run: the run seed does not touch it
TEST_SIZE = 200
SIZES = (16, 64, 256)  # the labelled rows of one run; the pool holds 369 in all
LABELS = ("malignant", "benign")  # output unit i stands for LABELS[i]
MAX_PARAMS = 1_000
QUESTION = "Is the breast mass malignant or benign?"
# The agent's settings. The model id is an argument of `run_rlm.py`. No temperature:
# reasoning models such as GPT-5.5 accept only their default.
MAX_ITERATIONS = 30
TIMEOUT = 60
CONCURRENCY = 8  # `Decision` calls in flight at once


# No docstrings below: the agent reads them as the description of the schema. The
# ranges are the "Min" and "Max" of the summary table of scikit-learn's `DESCR` (the
# UCI page documents no unit). They are taken over all 569 rows, test rows included:
# the features of the test set bound them, its labels do not appear. The unit of a
# size is not stated, and the two ratios have none.
class Features(synalinks.DataModel):
    radius_mean: float = synalinks.Field(
        description="Mean of the distances from the center of the nucleus to points "
        "on its perimeter. Unit not stated. Documented range 6.981 to 28.11."
    )
    texture_mean: float = synalinks.Field(
        description="Standard deviation of the gray-scale values of the nucleus. "
        "Unit not stated. Documented range 9.71 to 39.28."
    )
    perimeter_mean: float = synalinks.Field(
        description="Perimeter of the nucleus. Unit not stated. "
        "Documented range 43.79 to 188.5."
    )
    area_mean: float = synalinks.Field(
        description="Area of the nucleus. Unit not stated. "
        "Documented range 143.5 to 2501.0."
    )
    smoothness_mean: float = synalinks.Field(
        description="Local variation in radius lengths. Unit not stated. "
        "Documented range 0.053 to 0.163."
    )
    compactness_mean: float = synalinks.Field(
        description="Perimeter^2 / area - 1.0, so it has no unit. "
        "Documented range 0.019 to 0.345."
    )
    concavity_mean: float = synalinks.Field(
        description="Severity of the concave portions of the contour. Unit not stated. "
        "Documented range 0.0 to 0.427."
    )
    concave_points_mean: float = synalinks.Field(
        description="Number of concave portions of the contour. Unit not stated. "
        "Documented range 0.0 to 0.201."
    )
    symmetry_mean: float = synalinks.Field(
        description="Symmetry of the nucleus. Unit not stated. "
        "Documented range 0.106 to 0.304."
    )
    fractal_dimension_mean: float = synalinks.Field(
        description='"Coastline approximation" - 1, so it has no unit. '
        "Documented range 0.05 to 0.097."
    )


# The (minimum, maximum) that the description of each feature documents, in order.
RANGES = np.array(
    [
        re.search(r"range ([\d.]+) to ([\d.]+)\.$", node["description"]).groups()
        for node in Features.get_schema()["properties"].values()
    ],
    dtype="float32",
)


class Diagnosis(synalinks.DataModel):
    label: Literal["malignant", "benign"]


# What the network is for, and what each input unit means: the agent gets the field
# names and types only, so the descriptions of `Features` travel in this text. The
# `Decision` reads the same descriptions in the schema of its inputs.
DESCRIPTION = (
    "Diagnose a breast mass as malignant or benign from ten measurements of its cell "
    "nuclei. Input fields:\n"
    + "\n".join(
        f"- {name}: {node['description']}"
        for name, node in Features.get_schema()["properties"].items()
    )
)


@functools.cache
def _rows():
    with CSV.open() as file:
        return list(csv.DictReader(file))


def _split():
    """The indices of the fixed test set, stratified, and of the 369 rows left."""
    rows = _rows()
    labels = np.array([row["label"] for row in rows])
    rng = np.random.default_rng(DATA_SEED)
    test = []
    for label in LABELS:
        index = np.flatnonzero(labels == label)
        count = round(TEST_SIZE * len(index) / len(rows))
        test += rng.permutation(index)[:count].tolist()
    test = np.sort(test)
    return test, np.setdiff1d(np.arange(len(rows)), test)


def _data(indices):
    rows = _rows()
    names = Features.get_schema()["properties"]
    x = np.array(
        [Features(**{name: float(rows[i][name]) for name in names}) for i in indices],
        dtype="object",
    )
    y = np.array([Diagnosis(label=rows[i]["label"]) for i in indices], dtype="object")
    return x, y


def all_data():
    """The (x, y) of the 569 rows, test rows included."""
    return _data(range(len(_rows())))


def test_data():
    """The (x, y) of the fixed test set of 200 rows."""
    return _data(_split()[0])


def labelled_data(seed, n):
    """The (x, y) of the training batch and of the validation batch.

    `n` rows drawn with `seed` from the rows outside the test set, the first half
    for training and the rest for validation.
    """
    pool = _split()[1]
    if not 2 <= n <= len(pool):
        raise ValueError(f"`n` must be between 2 and {len(pool)}. Received: {n}")
    drawn = np.random.default_rng(seed).permutation(pool)[:n]
    return _data(drawn[: n // 2]), _data(drawn[n // 2 :])


def scores(truth, predictions):
    """The accuracy and the balanced accuracy; a missing prediction is a miss."""
    hits = np.array([t == p for t, p in zip(truth, predictions)])
    truth = np.array(truth)
    return {
        "test_accuracy": float(hits.mean()),
        "test_balanced_accuracy": float(
            np.mean([hits[truth == c].mean() for c in LABELS])
        ),
    }


def starting_network(seed):
    """The 106-parameter MLP every condition starts from, initialized with `seed`."""
    # Keras binds its backend when it is imported: numpy needs no accelerator.
    os.environ.setdefault("KERAS_BACKEND", "numpy")
    import keras

    keras.utils.set_random_seed(seed)
    return keras.Sequential(
        [
            keras.Input((len(Features.get_schema()["properties"]),), name="features"),
            keras.layers.Dense(8, activation="relu", name="hidden"),
            keras.layers.Dense(2, name="output"),
        ],
        name="network",
    )


async def build_program(seed):
    inputs = synalinks.Input(data_model=Features)
    outputs = await synalinks.NeuralNetwork(
        model=starting_network(seed),
        data_model=Diagnosis,
        max_params=MAX_PARAMS,
        description=DESCRIPTION,
    )(inputs)
    return synalinks.Program(inputs=inputs, outputs=outputs)


async def build_decision_program(language_model):
    inputs = synalinks.Input(data_model=Features)
    outputs = await synalinks.Decision(
        question=QUESTION,
        labels=list(LABELS),
        language_model=language_model,
        use_inputs_schema=True,  # the field descriptions reach the language model
    )(inputs)
    return synalinks.Program(inputs=inputs, outputs=outputs)


async def predict(program, x, field, concurrency=1):
    """The value of `field` that `program` outputs for each row of `x`, and the wall
    seconds of each call. A call that outputs nothing predicts `None`."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(row):
        async with semaphore:
            started = time.perf_counter()
            output = await program(row)
            seconds = time.perf_counter() - started
            return (None if output is None else output.get(field)), seconds

    predictions, seconds = zip(*await asyncio.gather(*(one(row) for row in x)))
    return list(predictions), list(seconds)


async def run(optimizer, seed, n):
    """Train the program with `optimizer` on `n` labelled rows.

    Returns its test scores with the mean seconds per prediction, and the network it
    ends with.
    """
    (x_train, y_train), (x_val, y_val) = labelled_data(seed, n)
    program = await build_program(seed)
    program.compile(reward=synalinks.rewards.ExactMatch(), optimizer=optimizer)
    # One epoch of one batch is one proposal, and every child is scored on the
    # whole validation split.
    await program.fit(
        x=x_train,
        y=y_train,
        validation_data=(x_val, y_val),
        validation_batch_size=len(x_val),
        batch_size=len(x_train),
        minibatch_size=None,
        epochs=1,
    )
    x_test, y_test = test_data()
    predictions, seconds = await predict(program, x_test, "label")
    (network,) = program.trainable_variables
    return (
        {
            **scores([row.label for row in y_test], predictions),
            "seconds_per_prediction": float(np.mean(seconds)),
        },
        {key: network.get(key) for key in ("architecture", "weights")},
    )
