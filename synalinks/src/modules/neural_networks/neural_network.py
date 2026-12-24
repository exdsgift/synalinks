# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import numpy as np

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import DataModel
from synalinks.src.backend import Field
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend import SymbolicDataModel
from synalinks.src.backend import Trainable
from synalinks.src.backend.common.op_scope import SAMPLE_INDEX
from synalinks.src.modules.decision_models.decision_model import _resolve_ref
from synalinks.src.modules.module import Module
from synalinks.src.modules.neural_networks import keras_adapter


class WeightRecord(DataModel):
    """One weight array of the network."""

    path: str = Field(description="The path of the weight, for example `hidden/kernel`.")
    shape: list[int] = Field(description="The shape of the weight array.")
    values: list[float] = Field(
        description="The values of the weight array, flattened in row-major order."
    )


class KerasNetwork(Trainable):
    """A small Keras neural network, stored as JSON.

    The network maps a flat vector of numeric features to a vector of outputs.
    `architecture` is the serialized Keras config of the network, and `weights`
    holds one record per weight array, named by its path. A network is valid only
    if its records have exactly the paths and shapes the architecture builds, and
    all their values are finite numbers.
    """

    architecture: str = Field(
        description="The Keras config of the network, as a JSON string with sorted keys."
    )
    weights: list[WeightRecord] = Field(description="The weight arrays of the network.")


def _features(schema):
    """The names of the input fields, which must all be `int`, `float` or `bool`."""
    for name, node in schema["properties"].items():
        if node.get("type") not in ("integer", "number", "boolean"):
            raise ValueError(
                f"Input field {name!r} must be an int, a float or a bool "
                f"to be a feature. Received: {node}"
            )
    return list(schema["properties"])


def _decoder(schema):
    """The function that decodes a network output, and the output size it expects.

    One enum field is a classification and the output unit i stands for the i-th
    allowed value. Only `int` and `float` fields are a regression, with one output
    unit per field in schema order.
    """
    fields = {
        name: _resolve_ref(schema, node) for name, node in schema["properties"].items()
    }
    if len(fields) == 1 and "enum" in next(iter(fields.values())):
        ((name, node),) = fields.items()
        labels = node["enum"]
        return (lambda outputs: {name: labels[int(np.argmax(outputs))]}), len(labels)
    if all(node.get("type") in ("integer", "number") for node in fields.values()):
        is_int = [node["type"] == "integer" for node in fields.values()]
        return (
            lambda outputs: {
                name: round(float(value)) if integer else float(value)
                for name, value, integer in zip(fields, outputs, is_int)
            },
            len(fields),
        )
    raise ValueError(
        "The output data model must have one enum field, or only int and float "
        f"fields. Received: {schema}"
    )


@synalinks_export(["synalinks.modules.NeuralNetwork", "synalinks.NeuralNetwork"])
class NeuralNetwork(Module):
    """A small Keras network that runs inside a program.

    Example:

    ```python
    from typing import Literal

    import keras
    import synalinks

    class Features(synalinks.DataModel):
        x: float
        y: float

    class Label(synalinks.DataModel):
        label: Literal["low", "high"]

    mlp = keras.Sequential(
        [
            keras.Input((2,), name="features"),
            keras.layers.Dense(8, activation="relu", name="hidden"),
            keras.layers.Dense(2, name="output"),
        ]
    )
    inputs = synalinks.Input(data_model=Features)
    outputs = await synalinks.NeuralNetwork(model=mlp, data_model=Label)(inputs)
    program = synalinks.Program(inputs=inputs, outputs=outputs)
    ```

    Args:
        model (keras.Model): The network. Give either this, or `architecture`
            and `weights`.
        architecture (str): The Keras config of the network, as a JSON string.
        weights (list): The weight records of the network, each one a dict
            with a `path`, a `shape` and `values`.
        data_model (DataModel | SymbolicDataModel | JsonDataModel): The output
            data model. One enum field makes a classification, where the output
            unit i stands for the i-th allowed value. Only `int` and `float`
            fields make a regression, with one output unit per field.
            The module outputs `None` when an output unit is not finite.
            If not provided, use the `schema` argument.
        schema (dict): The output JSON schema.
            If not provided, use the `data_model` to infer it.
        max_params (int): The most weight values the network may hold.
        description (str): Optional. What the network is for. It is the
            description of the trainable variable, which optimizers read.
        name (str): Optional. The name of the module.
        trainable (bool): Whether the module's variable should be trainable.
    """

    def __init__(
        self,
        *,
        model=None,
        architecture=None,
        weights=None,
        data_model=None,
        schema=None,
        max_params=10_000,
        description="",
        name=None,
        trainable=True,
    ):
        super().__init__(name=name, description=description, trainable=trainable)
        given = (model is not None, architecture is not None, weights is not None)
        if given not in ((True, False, False), (False, True, True)):
            raise ValueError(
                "Provide either `model`, or both `architecture` and `weights`. "
                f"Received: model={model}, architecture={architecture}, "
                f"weights={weights}"
            )
        if model is not None:
            architecture, weights = keras_adapter.to_variable(model)
        if not schema and data_model:
            schema = data_model.get_schema()
        if not schema:
            raise ValueError("You should provide the `data_model` or `schema` argument")
        self.schema = schema
        self._max_params = max_params
        self.state = self.add_variable(
            initializer=KerasNetwork(
                architecture=architecture, weights=weights
            ).get_json(),
            data_model=KerasNetwork,
            name="state_" + self.name,
            description=description,
        )
        self._model = None
        self._built_architecture = None

    @property
    def input_size(self):
        return len(self._features)

    @property
    def output_size(self):
        return self._output_size

    @property
    def max_params(self):
        return self._max_params

    @property
    def input_schema(self):
        return self._input_schema

    @property
    def output_schema(self):
        return self.schema

    async def __call__(self, inputs, *args, **kwargs):
        if inputs is None and not self.built:
            # No schema to build from: the first real input builds the network.
            return None
        return await super().__call__(inputs, *args, **kwargs)

    async def build(self, inputs):
        self._input_schema = inputs.get_schema()
        self._features = _features(self._input_schema)
        self._decode, self._output_size = _decoder(self.schema)
        keras_adapter.build_network(
            self.state.get("architecture"),
            self.state.get("weights"),
            self.input_size,
            self.output_size,
            self.max_params,
        )

    async def call(self, inputs, training=False):
        if not inputs:
            return None
        data = inputs.get_json()
        features = np.array([[data[name] for name in self._features]], dtype=np.float32)
        architecture = self.state.get("architecture")
        weights = self.state.get("weights")
        if architecture != self._built_architecture:
            self._model = keras_adapter.build_network(
                architecture, weights, self.input_size, self.output_size, self.max_params
            )
            self._built_architecture = architecture
        else:
            keras_adapter.set_weights(self._model, weights)
        raw_outputs = keras_adapter.predict(self._model, features)[0]
        if not np.isfinite(raw_outputs).all():
            # Finite weights can still overflow on an input: no prediction, reward 0.
            return None
        outputs = self._decode(raw_outputs)
        if training:
            self.state.get("current_predictions").append(
                {
                    "inputs": {**data},
                    "outputs": {**outputs},
                    "reward": None,
                    "sample": SAMPLE_INDEX.get(),
                }
            )
        return JsonDataModel(json=outputs, schema=self.schema, name=self.name)

    async def compute_output_spec(self, inputs, training=False):
        return SymbolicDataModel(schema=self.schema, name=self.name)

    def get_config(self):
        # The network is read from the variable, which the optimizers update.
        return {
            "architecture": self.state.get("architecture"),
            "weights": self.state.get("weights"),
            "schema": self.schema,
            "max_params": self.max_params,
            "description": self.description,
            "name": self.name,
            "trainable": self.trainable,
        }
