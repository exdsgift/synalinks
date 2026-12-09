# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

"""Convert Keras networks to and from the records a `NeuralNetwork` stores.

This is the only library module that imports Keras, and it does so lazily, so
importing synalinks never needs the optional `synalinks[neural]` extra.
"""

import collections
import functools
import json
import math
import os
import sys

import numpy as np

_MAX_ARCHITECTURE_BYTES = 65_536
_FLOAT32_MAX = float(np.finfo(np.float32).max)

# The allowlists are literals, because this module does not import Keras when it loads.
# They are pinned to Keras 3.16.0: a newer Keras that adds a name needs an entry here.
# Each maps a class name to the `module` Keras writes for it. `module` is required and
# must equal that value: Keras imports any `keras.*` module it is given, and loads an
# object without a `module` through its legacy path.
ALLOWED_CONTAINERS = {"Functional": "keras.src.models.functional", "Sequential": "keras"}
ALLOWED_POLICIES = {"DTypePolicy": "keras"}
ALLOWED_INITIALIZERS = dict.fromkeys(
    (
        "Constant",
        "GlorotNormal",
        "GlorotUniform",
        "HeNormal",
        "HeUniform",
        "Identity",
        "LecunNormal",
        "LecunUniform",
        "Ones",
        "Orthogonal",
        "RandomNormal",
        "RandomUniform",
        "TruncatedNormal",
        "VarianceScaling",
        "Zeros",
    ),
    "keras.initializers",
)
# The built-in activations, but `glu` (it halves the width, which the count does not
# follow) and `threshold` (it takes two required arguments, so a name cannot run it).
ALLOWED_ACTIVATIONS = frozenset(
    {
        "celu",
        "elu",
        "exponential",
        "gelu",
        "hard_shrink",
        "hard_sigmoid",
        "hard_silu",
        "hard_swish",
        "hard_tanh",
        "leaky_relu",
        "linear",
        "log_sigmoid",
        "log_softmax",
        "mish",
        "relu",
        "relu6",
        "selu",
        "sigmoid",
        "silu",
        "soft_shrink",
        "softmax",
        "softplus",
        "softsign",
        "sparse_plus",
        "sparse_sigmoid",
        "sparsemax",
        "squareplus",
        "swish",
        "tanh",
        "tanh_shrink",
    }
)

_INPUT_LAYER = "InputLayer"
_FLOAT32 = "float32"
# Config keys that must be null: they add weights at build time, which the count misses.
_NULL_KEYS = frozenset({"lora_rank", "quantization_config"})
# The keys of a Keras object that are checked by position, not as plain values.
_STRUCTURE_KEYS = frozenset(
    {"class_name", "module", "registered_name", "config", "build_config", "inbound_nodes"}
)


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


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _units(config):
    units = config.get("units")
    if not _is_positive_int(units):
        raise InvalidNetworkError(f"`units` must be a positive integer, got {units!r}.")
    return units


def _input_width(config, width):
    shape = config.get("batch_shape")
    if not (
        isinstance(shape, list)
        and len(shape) == 2
        and shape[0] is None
        and _is_positive_int(shape[1])
    ):
        raise InvalidNetworkError(
            f"The `batch_shape` of an InputLayer must be [null, n] with n a positive "
            f"integer, got {shape!r}."
        )
    return shape[1]


def _dense_params(config, width):
    units = _units(config)
    # Keras reads `use_bias` as a truth value, and builds the bias when it is true.
    return width * units + (units if config.get("use_bias", True) else 0)


def _dense_width(config, width):
    return _units(config)


def _no_params(config, width):
    return 0


def _same_width(config, width):
    return width


# One entry per layer class. `module` and `keys` are the module and the config keys the
# pinned Keras writes for it; `params` and `width` give its parameter count and its
# output width from its config and its input width. `_check_config` reads layers only
# here, so a new layer is one entry and its tests.
ALLOWED_LAYERS = {
    "InputLayer": {
        "module": "keras.layers",
        "keys": frozenset(
            {"batch_shape", "dtype", "name", "optional", "ragged", "sparse"}
        ),
        "params": _no_params,
        "width": _input_width,
    },
    "Dense": {
        "module": "keras.layers",
        "keys": frozenset(
            {
                "activation",
                "bias_constraint",
                "bias_initializer",
                "bias_regularizer",
                "dtype",
                "kernel_constraint",
                "kernel_initializer",
                "kernel_regularizer",
                "lora_rank",
                "name",
                "quantization_config",
                "trainable",
                "units",
                "use_bias",
            }
        ),
        "params": _dense_params,
        "width": _dense_width,
    },
    "Dropout": {
        "module": "keras.layers",
        "keys": frozenset({"dtype", "name", "noise_shape", "rate", "seed", "trainable"}),
        "params": _no_params,
        "width": _same_width,
    },
    "Activation": {
        "module": "keras.layers",
        "keys": frozenset({"activation", "dtype", "name", "trainable"}),
        "params": _no_params,
        "width": _same_width,
    },
    "ReLU": {
        "module": "keras.layers",
        "keys": frozenset(
            {"dtype", "max_value", "name", "negative_slope", "threshold", "trainable"}
        ),
        "params": _no_params,
        "width": _same_width,
    },
}


_LAYER_MODULES = {name: entry["module"] for name, entry in ALLOWED_LAYERS.items()}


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


def _check_plain(where, value):
    """Positions: an object with a `class_name` is refused wherever no rule names it."""
    if isinstance(value, dict):
        if "class_name" in value:
            raise InvalidNetworkError(
                f"`{where}` holds an object of class {value['class_name']!r}, "
                "which is not allowed there."
            )
        for key, item in value.items():
            _check_plain(f"{where}.{key}", item)
    elif isinstance(value, list):
        for item in value:
            _check_plain(where, item)


def _check_object(obj, allowed, kind):
    """Names: the class is in `allowed`, the module is the one `allowed` pins for it, and
    the registered name is null or the class. The other keys are plain values.

    Returns the class name.
    """
    if not isinstance(obj, dict):
        raise InvalidNetworkError(f"A {kind} must be an object, got {obj!r}.")
    name = obj.get("class_name")
    if not (isinstance(name, str) and name in allowed):
        raise InvalidNetworkError(f"The {kind} class {name!r} is not allowed.")
    if obj.get("module") != allowed[name]:
        raise InvalidNetworkError(
            f"The module of {name} must be {allowed[name]!r}, got {obj.get('module')!r}."
        )
    if obj.get("registered_name") not in (None, name):
        raise InvalidNetworkError(
            f"The registered_name of {name} must be null or {name!r}."
        )
    for key, value in obj.items():
        if key not in _STRUCTURE_KEYS:
            _check_plain(f"{name}.{key}", value)
    return name


def _check_dtype(value):
    """The dtype is float32: bare (an InputLayer, a tensor) or as a `DTypePolicy`."""
    if isinstance(value, dict):
        _check_object(value, ALLOWED_POLICIES, "dtype policy")
        value, expected = value.get("config"), {"name": _FLOAT32}
    else:
        expected = _FLOAT32
    if value != expected:
        raise InvalidNetworkError(f"The dtype must be {_FLOAT32}, got {value!r}.")


def _check_value(key, value):
    """One value of a layer's config: its key says what it may be."""
    if key == "dtype":
        _check_dtype(value)
    elif key.endswith("_initializer"):
        _check_object(value, ALLOWED_INITIALIZERS, key)
        _check_plain(key, value.get("config"))
    elif key == "activation":
        if not (isinstance(value, str) and value in ALLOWED_ACTIVATIONS):
            raise InvalidNetworkError(
                f"`activation` must be the name of a built-in activation, got {value!r}."
            )
    elif key.endswith(("_regularizer", "_constraint")) or key in _NULL_KEYS:
        if value is not None:
            raise InvalidNetworkError(f"`{key}` must be null, got {value!r}.")
    else:
        _check_plain(key, value)


def _check_build_config(build_config, width, where):
    """Keras builds weights from `input_shape`, so it must be the width the walk found.

    `input_shape` may be null, as in the config of a stock Functional.
    """
    if build_config is None:
        return
    if not (isinstance(build_config, dict) and build_config.keys() <= {"input_shape"}):
        raise InvalidNetworkError(
            f"The build_config of {where} may only hold `input_shape`."
        )
    shape = build_config.get("input_shape")
    if shape is not None and shape != [None, width]:
        raise InvalidNetworkError(
            f"The build_config input_shape of {where} is {shape}, "
            f"the network gives it [null, {width}]: set it to that, or to null."
        )


def _check_layer(layer, width):
    """Check one layer against its `ALLOWED_LAYERS` entry, given its input width.

    Returns its parameter count and its output width.
    """
    name = _check_object(layer, _LAYER_MODULES, "layer")
    entry = ALLOWED_LAYERS[name]
    config = layer.get("config")
    if not isinstance(config, dict):
        raise InvalidNetworkError(f"The config of {name} must be an object.")
    unknown = sorted(config.keys() - entry["keys"])
    if unknown:
        raise InvalidNetworkError(
            f"{name} has config keys that are not allowed: {unknown}."
        )
    for key, value in config.items():
        _check_value(key, value)
    if width is None:
        if name != _INPUT_LAYER:
            raise InvalidNetworkError(
                f"The input width of {name} cannot be determined: "
                "it is not connected to the InputLayer."
            )
        width = entry["width"](config, None)
    _check_build_config(layer.get("build_config"), width, name)
    return entry["params"](config, width), entry["width"](config, width)


def _check_sequential(layers):
    """A Sequential connects its layers in order: the InputLayer must come first."""
    params, width = 0, None
    for layer in layers:
        layer_params, width = _check_layer(layer, width)
        params += layer_params
    return params


def _check_endpoint(value, names, key):
    if not (
        isinstance(value, list)
        and len(value) == 3
        and isinstance(value[0], str)
        and value[0] in names
        and value[1:] == [0, 0]
    ):
        raise InvalidNetworkError(f"`{key}` must be [name, 0, 0] with name in {names}.")


def _inbound_tensor(layer, by_name):
    """The config of the one `__keras_tensor__` a Functional layer reads, or None."""
    name, nodes = layer["name"], layer.get("inbound_nodes")
    if layer.get("class_name") == _INPUT_LAYER:
        if nodes:
            raise InvalidNetworkError(
                f"The InputLayer {name!r} cannot have inbound nodes."
            )
        return None
    node = nodes[0] if isinstance(nodes, list) and len(nodes) == 1 else None
    args = node.get("args") if isinstance(node, dict) else None
    if not (isinstance(args, list) and len(args) == 1):
        raise InvalidNetworkError(
            f"The layer {name!r} must read exactly one input tensor."
        )
    _check_plain(f"{name}.kwargs", {k: v for k, v in node.items() if k != "args"})
    tensor = args[0]
    config = tensor.get("config") if isinstance(tensor, dict) else None
    if not (isinstance(config, dict) and tensor.get("class_name") == "__keras_tensor__"):
        raise InvalidNetworkError(f"The layer {name!r} must read a `__keras_tensor__`.")
    history = config.get("keras_history")
    if not (isinstance(history, list) and len(history) == 3 and history[1:] == [0, 0]):
        raise InvalidNetworkError(f"The keras_history of {name!r} must be [name, 0, 0].")
    if not (isinstance(history[0], str) and history[0] in by_name):
        raise InvalidNetworkError(
            f"The layer {name!r} reads {history[0]!r}, which is not a layer."
        )
    _check_dtype(config.get("dtype"))
    return config


def _check_functional(body, layers):
    """A Functional connects its layers through their `__keras_tensor__` entries.

    Widths flow from the InputLayer, so a layer that is not connected to it, or that
    reads a layer that is not, has no input width and is refused.
    """
    by_name = {}
    for layer in layers:
        name = layer.get("name")
        if not isinstance(name, str) or name in by_name:
            raise InvalidNetworkError(
                f"Layer names must be unique strings, got {name!r}."
            )
        by_name[name] = layer
    tensors = {name: _inbound_tensor(layer, by_name) for name, layer in by_name.items()}
    widths, params, pending = {}, 0, list(by_name)
    while pending:
        ready = [
            name
            for name in pending
            if tensors[name] is None or tensors[name]["keras_history"][0] in widths
        ]
        if not ready:
            raise InvalidNetworkError(
                f"The input width of {pending} cannot be determined: "
                "they are not connected to the InputLayer."
            )
        for name in ready:
            tensor, width = tensors[name], None
            if tensor is not None:
                width = widths[tensor["keras_history"][0]]
                shape = tensor.get("shape")
                if shape != [None, width]:
                    raise InvalidNetworkError(
                        f"The tensor read by {name!r} has the shape {shape}, "
                        f"the network gives it [null, {width}]."
                    )
            layer_params, widths[name] = _check_layer(by_name[name], width)
            params += layer_params
        pending = [name for name in pending if name not in ready]
    inputs = [
        name for name, layer in by_name.items() if layer["class_name"] == _INPUT_LAYER
    ]
    _check_endpoint(body.get("input_layers"), inputs, "input_layers")
    _check_endpoint(body.get("output_layers"), list(by_name), "output_layers")
    return params


def _check_config(config):
    """Check 2: every object is allowed, in its place, with shapes that agree.

    Returns the parameter count, computed from the config alone.
    """
    container = _check_object(config, ALLOWED_CONTAINERS, "container")
    body = config.get("config")
    if not isinstance(body, dict):
        raise InvalidNetworkError(f"The config of the {container} must be an object.")
    layers = body.get("layers")
    if not (
        isinstance(layers, list) and all(isinstance(layer, dict) for layer in layers)
    ):
        raise InvalidNetworkError("`layers` must be a list of objects.")
    inputs = [layer for layer in layers if layer.get("class_name") == _INPUT_LAYER]
    if len(inputs) != 1:
        raise InvalidNetworkError(
            f"A network needs exactly one InputLayer, found {len(inputs)}."
        )
    for key, value in body.items():
        if key == "dtype":
            _check_dtype(value)
        elif key != "layers":
            _check_plain(key, value)
    if container == "Sequential":
        params = _check_sequential(layers)
    else:
        params = _check_functional(body, layers)
    input_width = ALLOWED_LAYERS[_INPUT_LAYER]["width"](inputs[0]["config"], None)
    _check_build_config(config.get("build_config"), input_width, container)
    return params


def _check_records(weights, max_params):
    """Check 4: the records are well formed, finite and at most `max_params` values."""
    total = 0
    for record in weights:
        if not (isinstance(record, dict) and isinstance(record.get("path"), str)):
            raise InvalidNetworkError("Every weight record needs a string `path`.")
        path, shape, values = record["path"], record.get("shape"), record.get("values")
        if not (isinstance(shape, list) and all(_is_positive_int(n) for n in shape)):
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
    counts = collections.Counter(record["path"] for record in weights)
    repeated = sorted(path for path, count in counts.items() if count > 1)
    if repeated:
        raise InvalidNetworkError(f"The weight paths {repeated} appear more than once.")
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
    2. Every object in it is on an allowlist, in its place, and its shapes agree.
    3. The parameter count computed from it is at most `max_params`.
    4. The records are well formed and finite, and hold at most `max_params`
       values together.
    5. Keras deserializes the architecture in safe mode.
    6. The record paths are unique and are the network's, with the same shapes.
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
    try:
        config = _check_architecture(architecture)
        parameters = _check_config(config)
    except RecursionError as error:
        raise InvalidNetworkError("The architecture is nested too deeply.") from error
    if parameters > max_params:
        raise InvalidNetworkError(
            f"The network has {parameters} parameters, over the limit of {max_params}."
        )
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
