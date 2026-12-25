"""The fixed task of the weight space programming experiment.

Classify a point as ring "a" (radius 1) or ring "b" (radius 2) of two noisy
concentric rings. Every script imports this module, so that all conditions share
the data, the starting network, the program and the `fit` call.
"""

import copy
import math
import os
from typing import Literal

import numpy as np

import synalinks
from synalinks.src.optimizers.weight_space_programmer import CONTENT_KEYS

# The same data for every run: the run seed does not touch it. Only the replication of the
# growth result draws new data.
DATA_SEED = 0
NOISE = 0.25  # standard deviation of the radius
SPLIT_SIZES = (200, 200, 1000)  # train, validation, test
LABELS = ("a", "b")
MAX_PARAMS = 1_000
HIDDEN = 8  # units of the hidden layer of the default starting network
DESCRIPTION = "Binary classification of points with two numeric features"
# The agent's settings. The model id is an argument of `run_rlm.py`. No temperature:
# reasoning models such as GPT-5.5 accept only their default.
MAX_ITERATIONS = 30
TIMEOUT = 60


# No docstrings below: the agent reads them as the description of the schema.
class Features(synalinks.DataModel):
    x0: float
    x1: float


class Label(synalinks.DataModel):
    label: Literal["a", "b"]


def _split(rng, size):
    """`size` points, half of each ring, in random order."""
    ring = rng.permutation(np.repeat([0, 1], size // 2))
    radius = rng.normal(1.0 + ring, NOISE)  # 1.0 for "a", 2.0 for "b"
    angle = rng.uniform(0, 2 * np.pi, size)
    points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    x = np.array([Features(x0=a, x1=b) for a, b in points.tolist()], dtype="object")
    y = np.array([Label(label=LABELS[i]) for i in ring.tolist()], dtype="object")
    return x, y


def make_data(data_seed=DATA_SEED):
    """The (x, y) of the train, validation and test splits."""
    rng = np.random.default_rng(data_seed)
    return [_split(rng, size) for size in SPLIT_SIZES]


def variant(hidden, proposals=1, new_data=False):
    """The tag a result file name gets when the start, the number of proposals or the data
    are not the default ones."""
    start = "" if hidden == HIDDEN else f"_h{hidden}"
    start += f"_k{proposals}" if proposals > 1 else ""
    return start + ("_new" if new_data else "")


def starting_network(seed, hidden=HIDDEN):
    """The MLP every condition starts from, initialized with `seed`.

    With the default `hidden` it has 42 parameters, with 1 unit it has 7.
    """
    # Keras binds its backend when it is imported: numpy needs no accelerator.
    os.environ.setdefault("KERAS_BACKEND", "numpy")
    import keras

    keras.utils.set_random_seed(seed)
    return keras.Sequential(
        [
            keras.Input((2,), name="features"),
            keras.layers.Dense(hidden, activation="relu", name="hidden"),
            keras.layers.Dense(2, name="output"),
        ],
        name="network",
    )


def network_size(weights):
    """`(parameters, layer widths)` of weight records: a Dense kernel is `[in, units]`."""
    widths = [record["shape"][1] for record in weights if len(record["shape"]) == 2]
    return sum(math.prod(record["shape"]) for record in weights), widths


def _size(program):
    parameters, widths = network_size(program.trainable_variables[0].get("weights"))
    return {"parameters": parameters, "layer_widths": widths}


class Proposals(synalinks.callbacks.Callback):
    """Keeps what each proposal, one epoch, leaves behind.

    The trainer runs the callbacks after the optimizer's `on_epoch_end`, which assigns
    the best child so far to the variable: the network kept is the one that the variable
    holds then. The optimizer overwrites its trajectory at every proposal, and its
    counters and its language model's cost are running totals.
    """

    def __init__(self, optimizer):
        super().__init__()
        self.optimizer = optimizer
        self.networks, self.records, self.trajectories = [], [], []
        self.cost = self.turns = 0

    def on_epoch_end(self, epoch, logs=None):
        variable = self.program.trainable_variables[0]
        network = {key: copy.deepcopy(variable.get(key)) for key in CONTENT_KEYS}
        parameters, widths = network_size(network["weights"])
        cost = getattr(self.optimizer.language_model, "cumulated_cost", 0.0)
        turns = self.optimizer.agent_turns
        self.networks.append(network)
        self.records.append(
            {
                "val_reward": float(logs["val_reward"]),
                "parameters": parameters,
                "layer_widths": widths,
                "cost": cost - self.cost,
                "agent_turns": turns - self.turns,
            }
        )
        self.trajectories.append(self.optimizer.last_trajectory or [])
        self.cost, self.turns = cost, turns


async def build_program(seed, hidden=HIDDEN):
    inputs = synalinks.Input(data_model=Features)
    outputs = await synalinks.NeuralNetwork(
        model=starting_network(seed, hidden),
        data_model=Label,
        max_params=MAX_PARAMS,
        description=DESCRIPTION,
    )(inputs)
    return synalinks.Program(inputs=inputs, outputs=outputs)


async def _test_accuracy(program, x, y):
    # One batch, as for validation.
    metrics = await program.evaluate(x=x, y=y, batch_size=len(x), verbose=0)
    return metrics["reward"]  # the mean of ExactMatch is the accuracy


async def run(
    optimizer, seed, hidden=HIDDEN, proposals=1, recorder=None, data_seed=DATA_SEED
):
    """Train the program with `optimizer`, and return its test accuracy, the size of the
    network it keeps next to the one it started from, a record of each proposal and its
    trajectory.

    The record of a proposal describes the network kept after it: test accuracy,
    validation reward and size, and the cost and agent turns of the proposal. With
    `population_size=1` each proposal starts from the best child so far. A caller that
    wants the networks themselves passes its own `recorder`.
    """
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = make_data(data_seed)
    program = await build_program(seed, hidden)
    start = _size(program)
    program.compile(reward=synalinks.rewards.ExactMatch(), optimizer=optimizer)
    recorder = recorder or Proposals(optimizer)
    # One epoch of one batch is one proposal, and every child is scored on the
    # whole validation split.
    await program.fit(
        x=x_train,
        y=y_train,
        validation_data=(x_val, y_val),
        validation_batch_size=len(x_val),  # one batch, as in the test evaluation below
        batch_size=len(x_train),
        minibatch_size=None,
        epochs=proposals,
        callbacks=[recorder],
    )
    # After `fit`, so that no test evaluation touches the training. The last network is
    # the one `fit` ended on: `on_train_end` assigns the best child, as `on_epoch_end`
    # did.
    accuracies = []
    for network in recorder.networks:
        program.trainable_variables[0].update(network)
        accuracies.append(await _test_accuracy(program, x_test, y_test))
    size = {"start_parameters": start["parameters"], **_size(program)}
    records = [{"test_accuracy": a, **r} for a, r in zip(accuracies, recorder.records)]
    return accuracies[-1], size, records, recorder.trajectories
