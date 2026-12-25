# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import enum
import os
import subprocess
import sys
from typing import Literal
from unittest import mock

import numpy as np
import pytest

import synalinks
from synalinks.src import testing
from synalinks.src.backend import DataModel
from synalinks.src.modules.core.input_module import Input
from synalinks.src.modules.neural_networks import keras_adapter
from synalinks.src.modules.neural_networks.neural_network import KerasNetwork
from synalinks.src.modules.neural_networks.neural_network import NeuralNetwork
from synalinks.src.programs.program import Program

# Skip guard: Keras, jax and scipy come with the optional `synalinks[neural]` extra.
# Keras binds its backend when it is imported, so the environment is restored right
# after: a lingering KERAS_BACKEND would let other test modules import a real Keras
# where they expect none (keras_tuner_utils_test).
with mock.patch.dict(os.environ):
    os.environ.setdefault("KERAS_BACKEND", "numpy")
    pytest.importorskip("jax")
    pytest.importorskip("scipy")
    try:
        keras = keras_adapter._keras()
    except ImportError:
        pytest.skip("synalinks[neural] is not installed", allow_module_level=True)


class Features(DataModel):
    x: float
    y: float


class Label(DataModel):
    label: Literal["low", "high"]


class Level(enum.Enum):
    LOW = "low"
    HIGH = "high"


class EnumLabel(DataModel):
    level: Level


class Estimate(DataModel):
    count: int
    ratio: float


class Note(DataModel):
    note: str


class Mixed(DataModel):
    count: int
    ratio: float
    flag: bool


class Letter(DataModel):
    letter: Literal["a", "b", "c"]


class Annotated(DataModel):
    x: float
    note: str


def _linear(*weights, input_size=2, name="linear"):
    """A single `Dense` layer with the given kernel rows and no bias.

    Every layer and `Input` is named: Keras numbers auto-generated names across the
    models of one process, so unnamed identical networks would differ.
    """
    kernel = np.asarray(weights, dtype="float32").reshape(input_size, -1)
    model = keras.Sequential(
        [
            keras.Input((input_size,), name="features"),
            keras.layers.Dense(kernel.shape[1], use_bias=False, name="dense"),
        ],
        name=name,
    )
    model.set_weights([kernel])
    return model


def _random_mlp(seed=0):
    """A 2-4-2 network with random float32 weights, so every record is non-trivial."""
    model = keras.Sequential(
        [
            keras.Input((2,), name="features"),
            keras.layers.Dense(4, activation="relu", name="hidden"),
            keras.layers.Dense(2, name="output"),
        ],
        name="mlp",
    )
    rng = np.random.default_rng(seed)
    model.set_weights([rng.standard_normal(w.shape) for w in model.get_weights()])
    return model


def _bits(weights):
    """The float32 bit patterns of the values of the records."""
    values = [v for record in weights for v in record["values"]]
    return np.asarray(values, dtype=np.float32).view(np.uint32).tolist()


def _identity_2():
    return _linear([1, 0], [0, 1])


class NeuralNetworkTest(testing.TestCase):
    async def test_classifies_with_the_value_at_the_argmax(self):
        inputs = Input(data_model=Features)
        outputs = await NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")(
            inputs
        )
        program = Program(inputs=inputs, outputs=outputs, name="program")

        low = await program(Features(x=0.9, y=0.1))
        high = await program(Features(x=0.1, y=0.9))

        self.assertEqual(low.get("label"), "low")
        self.assertEqual(high.get("label"), "high")

    async def test_int_float_and_bool_fields_are_the_features_in_schema_order(self):
        inputs = Input(data_model=Mixed)
        outputs = await NeuralNetwork(
            model=_linear(*np.eye(3), input_size=3), data_model=Letter, name="nn"
        )(inputs)
        program = Program(inputs=inputs, outputs=outputs, name="program")

        letters = [
            (await program(Mixed(count=1, ratio=0.0, flag=False))).get("letter"),
            (await program(Mixed(count=0, ratio=1.0, flag=False))).get("letter"),
            (await program(Mixed(count=0, ratio=0.0, flag=True))).get("letter"),
        ]

        self.assertEqual(letters, ["a", "b", "c"])

    async def test_an_input_field_of_another_type_raises_at_build(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")

        with self.assertRaisesRegex(ValueError, "note"):
            await network(Input(data_model=Annotated))

    async def test_an_enum_given_through_a_ref_is_decoded(self):
        self.assertIn("$ref", str(EnumLabel.get_schema()))
        inputs = Input(data_model=Features)
        outputs = await NeuralNetwork(
            model=_identity_2(), data_model=EnumLabel, name="nn"
        )(inputs)
        program = Program(inputs=inputs, outputs=outputs, name="program")

        low = await program(Features(x=0.9, y=0.1))
        high = await program(Features(x=0.1, y=0.9))

        self.assertEqual(low.get("level"), "low")
        self.assertEqual(high.get("level"), "high")

    async def test_regression_returns_one_value_per_field_and_rounds_ints(self):
        inputs = Input(data_model=Features)
        outputs = await NeuralNetwork(
            model=_identity_2(), data_model=Estimate, name="nn"
        )(inputs)
        program = Program(inputs=inputs, outputs=outputs, name="program")

        result = await program(Features(x=2.6, y=0.25))

        self.assertEqual(result.get_json(), {"count": 3, "ratio": 0.25})
        self.assertIsInstance(result.get("count"), int)

    async def test_an_overflow_is_a_missing_prediction(self):
        # The weights are finite, and so is the output on zeros: only an input shows it.
        huge = _linear([3e38, 0], [0, 1])
        for data_model in (Label, Estimate):
            with self.subTest(data_model=data_model.__name__):
                network = NeuralNetwork(model=huge, data_model=data_model, name="nn")
                inputs = Input(data_model=Features)
                outputs = await network(inputs)
                program = Program(inputs=inputs, outputs=outputs, name="program")

                self.assertIsNone(await program(Features(x=10.0, y=0.0), training=True))
                self.assertEqual(network.state.get("current_predictions"), [])
                self.assertIsNotNone(await program(Features(x=0.0, y=1.0)))

    async def test_a_prediction_names_its_sample_when_another_is_missing(self):
        network = NeuralNetwork(
            model=_linear([3e38, 0], [0, 1]), data_model=Label, name="nn"
        )
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")

        await program.predict_on_batch(
            [Features(x=10.0, y=0.0), Features(x=0.0, y=1.0)], training=True
        )

        (prediction,) = network.state.get("current_predictions")
        self.assertEqual(prediction["sample"], 1)

    async def test_a_missing_input_is_a_missing_prediction(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")
        await network(Input(data_model=Features))

        self.assertIsNone(await network(None))

    async def test_a_missing_first_input_leaves_the_build_to_the_next_one(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")

        self.assertIsNone(await network(None))
        self.assertFalse(network.built)
        self.assertEqual((await network(Features(x=0.9, y=0.1))).get("label"), "low")

    async def test_a_weights_only_change_is_used_without_a_rebuild(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")
        x = Features(x=0.9, y=0.1)

        with mock.patch.object(
            keras_adapter, "build_network", wraps=keras_adapter.build_network
        ) as build:
            self.assertEqual((await program(x)).get("label"), "low")
            (kernel,) = network.state.get("weights")
            swapped = {**kernel, "values": [0.0, 1.0, 1.0, 0.0]}
            network.state.update({"weights": [swapped]})
            self.assertEqual((await program(x)).get("label"), "high")

        self.assertEqual(build.call_count, 1)

    async def test_an_architecture_change_rebuilds_the_network(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")
        x = Features(x=0.9, y=0.1)
        biased = keras.Sequential(
            [
                keras.Input((2,), name="features"),
                keras.layers.Dense(2, name="dense"),
            ],
            name="biased",
        )
        biased.set_weights([np.eye(2, dtype="float32"), np.array([0.0, 5.0], "float32")])
        architecture, weights = keras_adapter.to_variable(biased)

        with mock.patch.object(
            keras_adapter, "build_network", wraps=keras_adapter.build_network
        ) as build:
            self.assertEqual((await program(x)).get("label"), "low")
            network.state.update({"architecture": architecture, "weights": weights})
            self.assertEqual((await program(x)).get("label"), "high")

        self.assertEqual(build.call_count, 2)

    def test_the_description_is_the_state_variables_own(self):
        network = NeuralNetwork(
            model=_identity_2(),
            data_model=Label,
            description="Tell whether the speed is low or high.",
            name="nn",
        )

        self.assertEqual(
            network.state.description, "Tell whether the speed is low or high."
        )

    def test_an_empty_description_falls_back_to_the_keras_network_docstring(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")

        docstring = KerasNetwork.get_schema()["description"]
        self.assertTrue(docstring)
        self.assertEqual(network.state.description, docstring)

    async def test_builds_from_an_architecture_and_weights(self):
        architecture, weights = keras_adapter.to_variable(_identity_2())
        network = NeuralNetwork(
            architecture=architecture, weights=weights, data_model=Label, name="nn"
        )
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")

        result = await program(Features(x=0.1, y=0.9))

        self.assertEqual(result.get("label"), "high")

    def test_takes_either_a_model_or_an_architecture_with_weights(self):
        architecture, weights = keras_adapter.to_variable(_identity_2())
        for arguments in (
            {},
            {"architecture": architecture},
            {"weights": weights},
            {"model": _identity_2(), "architecture": architecture},
            {"model": _identity_2(), "architecture": architecture, "weights": weights},
        ):
            with self.subTest(arguments=list(arguments)):
                with self.assertRaises(ValueError):
                    NeuralNetwork(data_model=Label, name="nn", **arguments)

    def test_takes_a_schema_in_place_of_a_data_model(self):
        network = NeuralNetwork(model=_identity_2(), schema=Label.get_schema(), name="nn")

        self.assertEqual(network.output_schema, Label.get_schema())

    async def test_build_validates_the_stored_network_against_the_schemas(self):
        invalid = {
            "a network over max_params": (_identity_2(), Features, Label, 3),
            "a network with another input size": (_identity_2(), Mixed, Label, 10),
            "a network with another output size": (_identity_2(), Features, Letter, 10),
        }
        for case, (model, input_model, output_model, max_params) in invalid.items():
            with self.subTest(case):
                network = NeuralNetwork(
                    model=model, data_model=output_model, max_params=max_params, name="nn"
                )
                with self.assertRaises(keras_adapter.InvalidNetworkError):
                    await network(Input(data_model=input_model))

    async def test_an_output_data_model_that_is_neither_enum_nor_numeric_raises(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Note, name="nn")

        with self.assertRaisesRegex(ValueError, "enum"):
            await network(Input(data_model=Features))

    async def test_exposes_its_sizes_limits_and_schemas_once_built(self):
        network = NeuralNetwork(
            model=_identity_2(), data_model=Label, max_params=1_000, name="nn"
        )
        inputs = Input(data_model=Features)
        await network(inputs)

        self.assertEqual(network.input_size, 2)
        self.assertEqual(network.output_size, 2)
        self.assertEqual(network.max_params, 1_000)
        self.assertEqual(network.input_schema, inputs.get_schema())
        self.assertEqual(network.output_schema, Label.get_schema())

    async def test_training_appends_one_prediction_per_call(self):
        network = NeuralNetwork(model=_identity_2(), data_model=Label, name="nn")
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")
        x = Features(x=0.9, y=0.1)

        await program(x)
        self.assertEqual(network.state.get("current_predictions"), [])

        await program(x, training=True)
        self.assertEqual(
            network.state.get("current_predictions"),
            [
                {
                    "inputs": {"x": 0.9, "y": 0.1},
                    "outputs": {"label": "low"},
                    "reward": None,
                    "sample": None,
                }
            ],
        )

    def test_get_config_and_from_config_round_trip_the_current_network(self):
        network = NeuralNetwork(
            model=_random_mlp(),
            data_model=Label,
            max_params=1_000,
            description="Tell whether the speed is low or high.",
            name="nn",
        )
        # The config holds what the variable holds now, not what the module started with.
        weights = network.state.get("weights")
        weights[0]["values"] = [0.5] * len(weights[0]["values"])

        config = network.get_config()
        clone = NeuralNetwork.from_config(config)

        self.assertEqual(clone.get_config(), config)
        self.assertEqual(clone.state.get("weights"), weights)
        self.assertEqual(
            clone.state.get("architecture"), network.state.get("architecture")
        )
        self.assertEqual(clone.max_params, 1_000)
        self.assertEqual(
            clone.state.description, "Tell whether the speed is low or high."
        )

    async def test_program_save_and_load_restore_the_same_records(self):
        network = NeuralNetwork(model=_random_mlp(), data_model=Label, name="nn")
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")
        filepath = os.path.join(self.get_temp_dir(), "program.json")

        program.save(filepath)
        loaded = Program.load(filepath)

        restored = loaded.get_module("nn").state
        self.assertEqual(restored.get("architecture"), network.state.get("architecture"))
        self.assertEqual(restored.get("weights"), network.state.get("weights"))
        self.assertEqual(
            _bits(restored.get("weights")), _bits(network.state.get("weights"))
        )

    async def test_the_first_call_after_load_validates_through_build_network(self):
        network = NeuralNetwork(model=_random_mlp(), data_model=Label, name="nn")
        inputs = Input(data_model=Features)
        program = Program(inputs=inputs, outputs=await network(inputs), name="program")
        filepath = os.path.join(self.get_temp_dir(), "program.json")
        program.save(filepath)
        loaded = Program.load(filepath)
        x = Features(x=0.3, y=-1.2)

        with mock.patch.object(
            keras_adapter, "build_network", wraps=keras_adapter.build_network
        ) as build:
            first = await loaded(x)
            await loaded(x)

        self.assertEqual(build.call_count, 1)
        self.assertEqual(first.get_json(), (await program(x)).get_json())

    def test_is_exported_in_the_public_api(self):
        self.assertIs(synalinks.NeuralNetwork, NeuralNetwork)
        self.assertIs(synalinks.modules.NeuralNetwork, NeuralNetwork)

    def test_synalinks_imports_without_keras(self):
        # A `None` entry in `sys.modules` makes `import keras` raise an ImportError.
        code = "import sys; sys.modules['keras'] = None; import synalinks"
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
