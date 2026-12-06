# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import copy
import json
import os
import subprocess
import sys
import textwrap
from unittest import mock

import numpy as np
import pytest
from absl.testing import parameterized

from synalinks.src import testing
from synalinks.src.modules.neural import keras_adapter
from synalinks.src.modules.neural.keras_adapter import InvalidNetworkError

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

serialization_lib = keras.src.saving.serialization_lib

# The adapter imports nothing from synalinks, so a child interpreter loads the file
# directly and skips the slow `import synalinks`.
_LOAD_ADAPTER = textwrap.dedent(f"""
    import importlib.util
    path = {keras_adapter.__file__!r}
    spec = importlib.util.spec_from_file_location("keras_adapter", path)
    keras_adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keras_adapter)
""")


def _mlp(*units, input_size=3, use_bias=True, name="mlp"):
    """A Sequential of Dense layers. Every layer is named, so equal calls build equal
    networks: Keras numbers auto-generated names across models."""
    layers = [keras.Input((input_size,), name="features")]
    for i, width in enumerate(units):
        layers.append(
            keras.layers.Dense(
                width,
                activation="relu" if i < len(units) - 1 else None,
                use_bias=use_bias,
                name=f"dense_{i}",
            )
        )
    return keras.Sequential(layers, name=name)


def _with_random_weights(model, seed=0):
    rng = np.random.default_rng(seed)
    model.set_weights(
        [rng.standard_normal(w.shape).astype("float32") for w in model.get_weights()]
    )
    return model


def _network(*units, **kwargs):
    """The architecture and records of an MLP with random weights."""
    return keras_adapter.to_variable(_with_random_weights(_mlp(*units, **kwargs)))


def _with_unfit_dropout(architecture):
    """The architecture with a `Dropout(rate=2.0)` appended: Keras refuses to build it."""
    config = json.loads(architecture)
    dropout = keras.saving.serialize_keras_object(keras.layers.Dropout(0.5))
    dropout["config"]["rate"] = 2.0
    config["config"]["layers"].append(dropout)
    return json.dumps(config, sort_keys=True)


def _blow_up():
    """A network whose output on zeros is infinite: exp(100) overflows float32."""
    model = keras.Sequential(
        [
            keras.Input((3,), name="features"),
            keras.layers.Dense(2, activation="exponential", name="dense"),
        ],
        name="blow_up",
    )
    model.set_weights([np.zeros((3, 2), "float32"), np.full(2, 100.0, "float32")])
    return keras_adapter.to_variable(model)


def _bits(values):
    """The float32 bit patterns of `values`."""
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def _run(code, **env):
    """Run `code` in a fresh interpreter, so no Keras state leaks between tests."""
    child_env = {k: v for k, v in os.environ.items() if k != "KERAS_BACKEND"}
    child_env.update(env)
    result = subprocess.run(
        [sys.executable, "-c", _LOAD_ADAPTER + textwrap.dedent(code)],
        env=child_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


class KerasLoaderTest(testing.TestCase):
    def test_defaults_to_the_numpy_backend(self):
        out = _run("print(keras_adapter._keras().config.backend())")
        self.assertEqual(out, "numpy")

    def test_keeps_a_preset_backend(self):
        out = _run("print(keras_adapter._keras().config.backend())", KERAS_BACKEND="jax")
        self.assertEqual(out, "jax")

    def test_leaves_an_already_imported_keras_untouched(self):
        out = _run("""
            import os
            os.environ["KERAS_BACKEND"] = "jax"
            import keras
            del os.environ["KERAS_BACKEND"]
            module = keras_adapter._keras()
            print(module is keras, "KERAS_BACKEND" in os.environ, module.config.backend())
        """)
        self.assertEqual(out, "True False jax")

    def test_names_disable_keras_backend_when_keras_is_the_stub(self):
        out = _run("""
            import synalinks
            synalinks.disable_keras_backend()
            try:
                keras_adapter._keras()
            except RuntimeError as error:
                print(error)
        """)
        self.assertIn("disable_keras_backend", out)

    @parameterized.parameters("keras", "jax", "scipy")
    def test_names_the_extra_when_a_dependency_is_missing(self, missing):
        out = _run(f"""
            import sys
            class Blocker:
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] == {missing!r}:
                        raise ImportError(name)
            sys.meta_path.insert(0, Blocker())
            try:
                keras_adapter._keras()
            except ImportError as error:
                print(error)
        """)
        self.assertIn("synalinks[neural]", out)


class ToVariableTest(testing.TestCase):
    def test_records_hold_the_weights_bit_for_bit(self):
        model = _with_random_weights(_mlp(4, 2))
        _, records = keras_adapter.to_variable(model)
        weights = model.get_weights()
        self.assertEqual([r["path"] for r in records], [w.path for w in model.weights])
        self.assertEqual([r["shape"] for r in records], [list(w.shape) for w in weights])
        for record, weight in zip(records, weights):
            self.assertEqual(set(record), {"path", "shape", "values"})
            self.assertIsInstance(record["values"], list)
            self.assertTrue(
                np.array_equal(_bits(record["values"]), _bits(weight.ravel()))
            )

    def test_identical_networks_give_the_same_architecture(self):
        first, _ = keras_adapter.to_variable(_mlp(4, 2))
        second, _ = keras_adapter.to_variable(_mlp(4, 2))
        self.assertEqual(first, second)
        self.assertEqual(first, json.dumps(json.loads(first), sort_keys=True))

    def test_paths_do_not_depend_on_how_the_model_was_built(self):
        model = _mlp(4, 2)
        rebuilt = keras.Sequential.from_config(model.get_config())
        # `from_config` drops the "mlp/" prefix from the weight paths.
        self.assertNotEqual(
            [w.path for w in model.weights], [w.path for w in rebuilt.weights]
        )
        paths = lambda m: [r["path"] for r in keras_adapter.to_variable(m)[1]]
        self.assertEqual(paths(model), paths(rebuilt))

    def test_a_compiled_model_converts_without_its_compile_config(self):
        model = _with_random_weights(_mlp(4, 2))
        before = keras_adapter.to_variable(model)
        model.compile(optimizer="adam", loss="mse")
        after = keras_adapter.to_variable(model)
        self.assertEqual(after, before)
        self.assertNotIn("compile_config", json.loads(after[0]))


def _build(architecture, records, input_size=3, output_size=2, max_params=1000):
    return keras_adapter.build_network(
        architecture, records, input_size, output_size, max_params
    )


class BuildNetworkTest(testing.TestCase):
    def assert_refused_before_keras(self, architecture, records, **kwargs):
        """Checks 1 to 4 refuse without creating a Keras object."""
        real = serialization_lib.deserialize_keras_object
        with mock.patch.object(
            serialization_lib, "deserialize_keras_object", wraps=real
        ) as spy:
            with self.assertRaises(InvalidNetworkError):
                _build(architecture, records, **kwargs)
        spy.assert_not_called()

    def test_a_valid_network_is_rebuilt(self):
        source = _with_random_weights(_mlp(4, 2))
        architecture, records = keras_adapter.to_variable(source)
        model = _build(architecture, records, max_params=26)
        features = np.array([[1.0, -2.0, 0.5]], dtype="float32")
        self.assertIsInstance(model, keras.Model)
        self.assertTrue(
            np.array_equal(
                keras.ops.convert_to_numpy(model(features)),
                keras.ops.convert_to_numpy(source(features)),
            )
        )

    def test_a_functional_network_is_rebuilt(self):
        inputs = keras.Input((3,), name="features")
        hidden = keras.layers.Dense(4, activation="relu", name="hidden")(inputs)
        outputs = keras.layers.Dense(2, name="output")(hidden)
        source = _with_random_weights(keras.Model(inputs, outputs, name="net"))
        architecture, records = keras_adapter.to_variable(source)
        model = _build(architecture, records)
        features = np.array([[1.0, -2.0, 0.5]], dtype="float32")
        self.assertTrue(
            np.array_equal(
                keras.ops.convert_to_numpy(model(features)),
                keras.ops.convert_to_numpy(source(features)),
            )
        )

    def test_a_non_json_architecture_is_refused(self):
        _, records = _network(4, 2)
        self.assert_refused_before_keras("{not json", records)

    def test_an_architecture_over_65536_bytes_is_refused(self):
        architecture, records = _network(4, 2)
        # Trailing whitespace is valid JSON, so only the size can be refused.
        self.assertIsInstance(_build(architecture.ljust(65_536), records), keras.Model)
        self.assert_refused_before_keras(architecture.ljust(65_537), records)

    def test_the_size_limit_counts_utf8_bytes(self):
        architecture, records = _network(4, 2)

        def named(length):
            # The input layer's name is not part of any weight path.
            config = json.loads(architecture)
            config["config"]["layers"][0]["config"]["name"] = "é" * length
            return json.dumps(config, ensure_ascii=False)

        self.assertIsInstance(_build(named(1_000), records), keras.Model)
        self.assert_refused_before_keras(named(40_000), records)

    def test_records_over_max_params_are_refused(self):
        architecture, records = _network(4, 2)
        self.assert_refused_before_keras(architecture, records, max_params=25)

    @parameterized.parameters(float("nan"), float("inf"), float("-inf"), 1e39, 10**400)
    def test_a_value_that_is_not_a_finite_float32_is_refused(self, value):
        architecture, records = _network(4, 2)
        records[0]["values"][0] = value
        self.assert_refused_before_keras(architecture, records)

    @parameterized.parameters(("1.0",), (None,), (True,), ([1.0],))
    def test_a_non_numeric_value_is_refused(self, value):
        architecture, records = _network(4, 2)
        records[0]["values"][0] = value
        self.assert_refused_before_keras(architecture, records)

    @parameterized.parameters(([-3, -4],), ([3.0, 4.0],), ([True, 12],), ([0, 4],))
    def test_a_shape_that_is_not_positive_ints_is_refused(self, shape):
        architecture, records = _network(4, 2)
        records[0]["shape"] = shape
        if 0 in shape:
            records[0]["values"] = []
        self.assert_refused_before_keras(architecture, records)

    def test_a_values_length_that_differs_from_the_shape_is_refused(self):
        architecture, records = _network(4, 2)
        records[0]["values"].pop()
        self.assert_refused_before_keras(architecture, records)

    @parameterized.parameters(3, None)
    def test_a_path_that_is_not_a_string_is_refused(self, path):
        architecture, records = _network(4, 2)
        records[0]["path"] = path
        self.assert_refused_before_keras(architecture, records)

    def test_a_record_without_values_is_refused(self):
        architecture, records = _network(4, 2)
        del records[0]["values"]
        self.assert_refused_before_keras(architecture, records)

    def test_an_error_from_keras_is_wrapped(self):
        architecture, records = _network(4, 2)
        with self.assertRaisesRegex(InvalidNetworkError, "Keras refused"):
            _build(_with_unfit_dropout(architecture), records)

    def test_deserialization_runs_in_safe_mode_even_after_unsafe_was_enabled(self):
        out = _run("""
            keras = keras_adapter._keras()
            from keras.src.saving import serialization_lib as lib
            network = keras.Sequential(
                [keras.Input((3,), name="in"), keras.layers.Dense(2, name="out")],
                name="net",
            )
            architecture, records = keras_adapter.to_variable(network)
            keras.config.enable_unsafe_deserialization()
            seen = []
            real = lib.deserialize_keras_object
            def spy(*args, **kwargs):
                seen.append(lib.in_safe_mode())
                return real(*args, **kwargs)
            lib.deserialize_keras_object = spy
            print("outside the scope:", lib.in_safe_mode())
            keras_adapter.build_network(architecture, records, 3, 2, 100)
            keras_adapter.to_variable(network)
            print(set(seen))
        """)
        # The spy also sees the recursive calls for the layers: all in safe mode.
        self.assertEqual(out, "outside the scope: False\n{True}")

    def test_a_missing_and_an_extra_path_are_named_by_one_error(self):
        architecture, records = _network(4, 2)
        missing = records.pop(1)["path"]
        records.append({"path": "ghost/kernel", "shape": [1], "values": [0.0]})
        with self.assertRaises(InvalidNetworkError) as context:
            _build(architecture, records)
        self.assertIn(missing, str(context.exception))
        self.assertIn("ghost/kernel", str(context.exception))

    def test_a_wrong_shape_is_refused(self):
        architecture, records = _network(4, 2)
        records[0]["shape"] = [4, 3]  # same number of values as the (3, 4) kernel
        with self.assertRaises(InvalidNetworkError) as context:
            _build(architecture, records)
        # The message names the weight and the shape the network expects.
        self.assertIn(records[0]["path"], str(context.exception))
        self.assertIn("[3, 4]", str(context.exception))

    @parameterized.parameters((5, 2), (3, 5))
    def test_a_size_mismatch_is_refused(self, input_size, output_size):
        architecture, records = _network(4, 2)
        with self.assertRaises(InvalidNetworkError):
            _build(architecture, records, input_size, output_size)

    def test_a_non_finite_forward_pass_is_refused(self):
        architecture, records = _blow_up()
        with self.assertRaises(InvalidNetworkError):
            _build(architecture, records, max_params=100)

    def test_checks_run_in_order(self):
        architecture, records = _network(4, 2)
        nan = copy.deepcopy(records)
        nan[0]["values"][0] = float("nan")
        extra = records + [{"path": "ghost/kernel", "shape": [1], "values": [0.0]}]
        blow_up, blow_up_records = _blow_up()
        unfit = _with_unfit_dropout(architecture)
        cases = {
            "1 before 4": ("{not json", nan, {}, "JSON"),
            "4 before 5": (unfit, nan, {}, "finite float32"),
            "5 before 6": (unfit, extra, {}, "Keras refused"),
            "6 before 7": (architecture, extra, {"input_size": 5}, "weight paths"),
            "7 before 8": (
                blow_up,
                blow_up_records,
                {"input_size": 5, "max_params": 100},
                "takes inputs",
            ),
        }
        for name, (arch, recs, kwargs, message) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(InvalidNetworkError, message):
                    _build(arch, recs, **kwargs)


class WeightsAndPredictionTest(testing.TestCase):
    def test_set_weights_assigns_records_by_path_in_any_order(self):
        architecture, records = _network(4, 2)
        zeros = [{**r, "values": [0.0] * len(r["values"])} for r in records]
        model = _build(architecture, zeros)
        keras_adapter.set_weights(model, records[::-1])
        variables = {variable.path: variable for variable in model.weights}
        for record in records:
            values = variables[record["path"]].numpy().ravel()
            self.assertTrue(np.array_equal(_bits(values), _bits(record["values"])))

    def test_records_survive_a_round_trip_bit_for_bit(self):
        architecture, records = _network(4, 2)
        smallest, largest = 1.401298464324817e-45, 3.4028234663852886e38
        records[0]["values"][:5] = [0.0, -0.0, smallest, largest, -largest]
        _, again = keras_adapter.to_variable(_build(architecture, records))
        self.assertEqual([r["path"] for r in again], [r["path"] for r in records])
        self.assertEqual([r["shape"] for r in again], [r["shape"] for r in records])
        for before, after in zip(records, again):
            self.assertTrue(
                np.array_equal(_bits(before["values"]), _bits(after["values"]))
            )

    def test_predict_returns_numpy_outputs_in_inference_mode(self):
        model = keras.Sequential(
            [
                keras.Input((3,), name="features"),
                keras.layers.Dense(2, use_bias=False, name="dense"),
                keras.layers.Dropout(0.99, name="dropout"),
            ]
        )
        model.set_weights([np.array([[1, 0], [0, 1], [1, 1]], dtype="float32")])
        outputs = keras_adapter.predict(model, np.array([[1, 2, 3]], dtype="float32"))
        self.assertIsInstance(outputs, np.ndarray)
        self.assertEqual(outputs.tolist(), [[4.0, 5.0]])
