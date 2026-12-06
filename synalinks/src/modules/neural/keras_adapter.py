# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

"""Convert Keras networks to and from the records a `NeuralNetwork` stores.

This is the only library module that imports Keras, and it does so lazily, so
importing synalinks never needs the optional `synalinks[neural]` extra.
"""

import functools
import json
import math
import os
import sys

import numpy as np

_MAX_ARCHITECTURE_BYTES = 65_536
_FLOAT32_MAX = float(np.finfo(np.float32).max)


class InvalidNetworkError(ValueError):
    """The architecture or the weights describe a network that is refused."""


@functools.cache
def _keras():
    """Import Keras on first use and return the module.

    Keras defaults to the TensorFlow backend, which is not a synalinks
    dependency, so the NumPy backend is set unless Keras is already loaded or
    the user chose a backend: everything this module does is inference, which
    every backend supports.

    Raises:
        ImportError: Keras, jax or scipy is missing.
        RuntimeError: `synalinks.disable_keras_backend()` replaced Keras with
            a stub.
    """
    if "keras" not in sys.modules:
        os.environ.setdefault("KERAS_BACKEND", "numpy")
    try:
        import keras
    except ImportError as error:
        raise ImportError(
            f"NeuralNetwork needs Keras, jax and scipy ({error}). "
            "Install them with `pip install 'synalinks[neural]'`."
        ) from error
    if not hasattr(keras, "Model"):
        raise RuntimeError(
            "NeuralNetwork needs the real Keras, but `synalinks.disable_keras_backend()` "
            "replaced it with a stub. Import keras before calling that function."
        )
    return keras


def _serialization():
    """The Keras serialization module.

    `SafeModeScope` is private Keras API, so it is reached from this one place.
    """
    _keras()
    from keras.src.saving import serialization_lib

    return serialization_lib


def _deserialize(config):
    """Rebuild a network from its config, refusing code that is not plain data."""
    serialization = _serialization()
    with serialization.SafeModeScope(True):
        if not serialization.in_safe_mode():
            raise RuntimeError("Keras safe mode did not activate: SafeModeScope changed.")
        return serialization.deserialize_keras_object(config)


def to_variable(model):
    """Convert a Keras model to an architecture string and weight records.

    The config holds no weight values, so the model is rebuilt from it once and
    the user's weights are copied in. The rebuild gives the weight paths that
    `build_network` finds again, whatever way the user built the model.

    Args:
        model (keras.Model): The network. Its compile state is ignored.

    Returns:
        tuple: The config as a JSON string with sorted keys, and one
            `{"path", "shape", "values"}` record per weight, with the float32
            values flattened row-major.
    """
    config = _serialization().serialize_keras_object(model)
    config.pop("compile_config", None)
    # Keras consumes the config it deserializes (a Functional's is emptied), so the
    # string is written first and the rebuild reads a copy of it.
    architecture = json.dumps(config, sort_keys=True)
    rebuilt = _deserialize(json.loads(architecture))
    rebuilt.set_weights(model.get_weights())
    records = []
    for variable in rebuilt.weights:
        values = np.asarray(variable.numpy(), dtype=np.float32)
        records.append(
            {
                "path": variable.path,
                "shape": list(values.shape),
                "values": values.ravel().tolist(),
            }
        )
    return architecture, records


def set_weights(model, weights):
    """Assign weight records to the model's variables by path, as float32.

    Args:
        model (keras.Model): The network.
        weights (list[dict]): `{"path", "shape", "values"}` records.
    """
    variables = {variable.path: variable for variable in model.weights}
    for record in weights:
        values = np.asarray(record["values"], dtype=np.float32)
        variables[record["path"]].assign(values.reshape(record["shape"]))


def predict(model, features):
    """Run the network in inference mode.

    Args:
        model (keras.Model): The network.
        features (numpy.ndarray): The inputs, one row per sample.

    Returns:
        numpy.ndarray: The outputs.
    """
    return _keras().ops.convert_to_numpy(model(features, training=False))


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_architecture(architecture):
    """Check 1: the architecture is small enough and is JSON."""
    if len(architecture.encode("utf-8")) > _MAX_ARCHITECTURE_BYTES:
        raise InvalidNetworkError(
            f"The architecture is over {_MAX_ARCHITECTURE_BYTES} bytes."
        )
    try:
        return json.loads(architecture)
    except json.JSONDecodeError as error:
        raise InvalidNetworkError(
            f"The architecture is not valid JSON: {error}."
        ) from error


def _check_records(weights, max_params):
    """Check 4: the records are well formed, finite and at most `max_params` values."""
    total = 0
    for record in weights:
        if not (isinstance(record, dict) and isinstance(record.get("path"), str)):
            raise InvalidNetworkError("Every weight record needs a string `path`.")
        path, shape, values = record["path"], record.get("shape"), record.get("values")
        if not (
            isinstance(shape, list)
            and all(
                isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in shape
            )
        ):
            raise InvalidNetworkError(f"The shape of `{path}` must be positive integers.")
        if not (isinstance(values, list) and all(_is_number(v) for v in values)):
            raise InvalidNetworkError(f"The values of `{path}` must be numbers.")
        if len(values) != math.prod(shape):
            raise InvalidNetworkError(
                f"`{path}` has {len(values)} values for the shape {shape}."
            )
        total += len(values)
        if total > max_params:
            raise InvalidNetworkError(f"The weights hold more than {max_params} values.")
        # A comparison is False for NaN, and does not overflow on a huge int.
        if not all(abs(v) <= _FLOAT32_MAX for v in values):
            raise InvalidNetworkError(
                f"The values of `{path}` must be finite float32 numbers."
            )


def _check_paths_and_shapes(model, weights):
    """Check 6: the records are exactly the network's weights, with the same shapes."""
    shapes = {variable.path: tuple(variable.shape) for variable in model.weights}
    records = {record["path"]: record for record in weights}
    missing = sorted(shapes.keys() - records.keys())
    extra = sorted(records.keys() - shapes.keys())
    if missing or extra:
        raise InvalidNetworkError(
            f"The weight paths do not match the network: "
            f"missing {missing}, extra {extra}."
        )
    for path, record in records.items():
        if tuple(record["shape"]) != shapes[path]:
            raise InvalidNetworkError(
                f"`{path}` has the shape {record['shape']}, "
                f"the network expects {list(shapes[path])}."
            )


def _check_sizes(model, input_size, output_size):
    """Check 7: the network maps `input_size` features to `output_size` outputs."""
    if model.input_shape != (None, input_size):
        raise InvalidNetworkError(
            f"The network takes inputs of shape {model.input_shape}, "
            f"expected (None, {input_size})."
        )
    if model.output_shape != (None, output_size):
        raise InvalidNetworkError(
            f"The network gives outputs of shape {model.output_shape}, "
            f"expected (None, {output_size})."
        )


def _check_forward_pass(model, input_size):
    """Check 8: a row of zeros goes through the network and comes out finite."""
    outputs = predict(model, np.zeros((1, input_size), dtype=np.float32))
    if not np.isfinite(outputs).all():
        raise InvalidNetworkError("The forward pass on zeros returned non-finite output.")


def build_network(architecture, weights, input_size, output_size, max_params):
    """Rebuild a network from an architecture and weights, or refuse it.

    The checks run in this order, and the first failure raises. No Keras object
    exists before the architecture is deserialized (check 5), and Keras errors
    in checks 5 to 8 are wrapped.

    1. The architecture is at most 65,536 bytes of UTF-8 and is JSON.
    4. The records are well formed and finite, and hold at most `max_params`
       values together.
    5. Keras deserializes the architecture in safe mode.
    6. The record paths and shapes are the network's.
    7. The network's input and output sizes are `input_size` and `output_size`.
    8. A forward pass on zeros is finite.

    Args:
        architecture (str): The Keras config as JSON.
        weights (list[dict]): `{"path", "shape", "values"}` records.
        input_size (int): The number of features the network takes.
        output_size (int): The number of outputs the network gives.
        max_params (int): The most weight values the network may hold.

    Returns:
        keras.Model: The network, with the weights assigned.

    Raises:
        InvalidNetworkError: A check failed.
    """
    config = _check_architecture(architecture)
    _check_records(weights, max_params)
    try:
        model = _deserialize(config)
        _check_paths_and_shapes(model, weights)
        _check_sizes(model, input_size, output_size)
        set_weights(model, weights)
        _check_forward_pass(model, input_size)
    except InvalidNetworkError:
        raise
    except Exception as error:
        raise InvalidNetworkError(f"Keras refused the network: {error}") from error
    return model
