# Keras 3 facts: NumPy backend, safe mode, config and weight paths

Research for ticket `03-keras-research` (weight-space programming, SynaLinks/synalinks#390).

**Question.** Which Keras 3 facts constrain the design of a `NeuralNetwork` module
(small `keras.Model`, NumPy backend, inference only) and a `KerasNetwork` variable stored as
JSON (`model.get_config()` + weights keyed by path, rebuilt with `from_config` in safe mode)?

**Method.** Read the Keras source of the installed wheels (keras 3.16.0, the latest on PyPI,
and keras 3.15.1, the version already in `uv.lock` via the `keras-tuner` dev dep). Cited lines
are from the 3.16.0 wheel; the same files live at `keras/src/...` in
[github.com/keras-team/keras](https://github.com/keras-team/keras) (tag `v3.16.0`). Ran checks
in a throwaway `uv` venv (Python 3.13, macOS x86_64) with `KERAS_BACKEND=numpy`. Every check
below was also run on 3.15.1 with the same result unless said otherwise. Security advisories
come from `gh api repos/keras-team/keras/security-advisories`.

---

## 1. The NumPy backend is not dependency-free

`keras`' declared deps are `absl-py, numpy, rich, namex, h5py, optree, ml-dtypes, packaging`
(wheel `METADATA`). But importing keras with `KERAS_BACKEND=numpy` **also needs `scipy` and
`jax`/`jaxlib`**. A fresh venv with only `keras` failed in this order:

```
ModuleNotFoundError: No module named 'scipy'   # keras/src/backend/numpy/ops/linalg.py:2  import scipy.linalg as sl
ModuleNotFoundError: No module named 'jax'     # keras/src/backend/numpy/ops/math.py:5   from keras.src.backend.jax.ops.math import fft
```

`keras/src/backend/numpy/ops/nn.py:3-5` does `import jax` / `from jax import lax` at module
level. NumPy-backend convolutions run through `jax.lax.conv_general_dilated` (`nn.py:721,779`)
and transposed convs through `jax.lax.conv_transpose` (`nn.py:864`). Because these imports sit at
module level, **any** `import keras` on the numpy backend needs jax, even for a Dense-only model.
Keras 3.15.1 is the same (`backend/numpy/nn.py:3`, `math.py:5`, `linalg.py:2`; 3.16 just moved
them into the `ops/` subpackage).

Other facts:
- With no `KERAS_BACKEND` and the default `~/.keras/keras.json`, the backend is `"tensorflow"`
  (`backend/config.py:17`). Without TF installed, `import keras` fails
  (`ModuleNotFoundError: No module named 'tensorflow'`, from `keras/src/tree/optree_impl.py:13`).
- **jaxlib on Intel macOS:** the newest jaxlib with a `macosx_x86_64` wheel is **0.4.38**
  (`uv pip install "jax>=0.6"` → "jaxlib==0.6.0 has no wheels with a matching platform tag
  (e.g., `macosx_15_0_x86_64`)"). That works with keras 3.16, but it is a frozen, old jax on
  Intel Macs. Size on disk: jaxlib about 427 MB, scipy 75 MB, keras 8 MB.
- scipy 1.18.1 is already in `uv.lock`. jax and jaxlib are not.

**Inference works; training does not.** `keras/src/backend/numpy/trainer.py:166`:
`raise NotImplementedError("fit not implemented for NumPy backend.")`. `predict` (`:169`),
`predict_on_batch` (`:323`) and `model(x)` work. Check output:

```
keras 3.16.0 backend numpy floatx float32
predict shape (4, 2) <class 'numpy.ndarray'> float32 call type <class 'numpy.ndarray'> allclose True
fit error: NotImplementedError fit not implemented for NumPy backend.
```

Both `model.predict(x)` and `model(x)` return a plain `np.ndarray`. These layers worked for
inference on numpy: Dense, Conv1D, MaxPooling1D, GlobalAveragePooling1D, LSTM, GRU,
LayerNormalization, BatchNormalization, Dropout, MultiHeadAttention, Embedding:

```
LSTM ok (2, 3)   GRU ok (2, 3)   Conv1D ok (2, 4, 2)   MaxPooling1D ok (2, 3, 4)
LayerNormalization ok (2, 6, 4)  BatchNormalization ok (2, 6, 4)  Dropout ok (2, 6, 4)
MultiHeadAttention ok (2, 6, 4)  Embedding ok (1, 3, 4)
```

`predict` is deterministic: Dropout is off unless `training=True` (`predict → [[1,1,1,1]]`;
`m(z, training=True) → [[10,0,0,0]]`).

## 2. `KERAS_BACKEND`: when it is read, and what happens if Keras is already imported

`backend/config.py` reads the backend **once, at import time of `keras.src.backend.config`**:
1. Default `_BACKEND = "tensorflow"` (`:17`).
2. Overridden by `$KERAS_HOME/keras.json` (or `~/.keras/keras.json`) `"backend"` (`:472-510`).
3. Overridden by the `KERAS_BACKEND` env var (`:535-539`). The env var wins.

Changing `os.environ` after the first import has no effect. Check (`c5.py`):

```
first import backend: jax
after env change + re-import: jax same module: True
```

The only way to switch afterwards is `keras.config.set_backend()`
(`keras/src/utils/backend_utils.py:146-200`). It deletes every `keras*` entry from
`sys.modules` and re-imports. Its own docstring calls this "dangerous": existing layers and
tensors become unusable. A library must not call it.

**Side effects of the first import:**
- It creates `~/.keras/` and writes `keras.json` if missing (`config.py:513-533`). The written
  file says `"backend": "tensorflow"` even when `KERAS_BACKEND=numpy`, because the env var is
  applied after the write. `KERAS_HOME` redirects the directory (`:455-463`).
- **`floatx` comes from the user's `keras.json`.** With `{"floatx": "float16"}` in it, a new
  `Dense` builds float16 weights, and the config records `DTypePolicy float16`:
  ```
  backend numpy floatx from user keras.json: float16
  kernel dtype float16 config dtype {... 'class_name': 'DTypePolicy', 'config': {'name': 'float16'} ...}
  ```

**Interaction with existing synalinks code.** `synalinks/src/utils/keras_backend.py`
(`disable_keras_backend()`) puts a **stub** `keras` module in `sys.modules` so `keras_tuner`
can import without a real backend. It is a no-op if `keras` is already imported. If it runs
before real keras is imported, real Keras becomes unreachable in that process and
`NeuralNetwork` would break. The two features exclude each other in one process.

## 3. Safe mode: how it works and what it rejects

**API surface (3.15.1 and 3.16.0):**
- `keras.Model.from_config(config, custom_objects=None)` (`models/model.py:1046`) takes **no
  `safe_mode` argument**. Passing one raises
  `TypeError: Model.from_config() got an unexpected keyword argument 'safe_mode'`.
- `keras.saving.deserialize_keras_object(config, custom_objects=None, safe_mode=True)`
  (`saving/serialization_lib.py:493`). Default is safe.
- `keras.config.enable_unsafe_deserialization()` (`serialization_lib.py:184-187`) turns safe
  mode off **globally** for the whole process.
- `SafeModeScope(safe_mode=True)` (`serialization_lib.py:81-93`) is **not public**. It is only
  importable as `keras.src.saving.serialization_lib.SafeModeScope`. Neither `keras.saving` nor
  `keras.config` exports it (checked with `dir()`).
- `keras.models.model_from_json(json_string, custom_objects=None)` (`models/model.py:1280`)
  calls `deserialize_keras_object` with the default `safe_mode=True`.

**What safe mode blocks:** only **Python-bytecode lambdas** (`class_name == "__lambda__"`),
both in `Lambda` layers (`layers/core/lambda_layer.py:171-201,218-220`) and in generic
functions (`serialization_lib.py:752-760`). `Lambda.from_config` fails closed: when no
`safe_mode` is passed it uses the ambient scope and treats "unset" as safe
(`lambda_layer.py:184-194`). So a plain `Model.from_config` already refuses a bytecode
Lambda:

```
Model.from_config default -> ValueError Requested the deserialization of a `Lambda` layer whose `function` is a Python lambda. ...
deserialize safe -> ValueError ...
deserialize unsafe -> LOADED
```

**What safe mode does NOT block:**
- A `Lambda` that wraps a **named** Keras function. `Lambda(keras.activations.relu)` serializes
  as `{'module': 'keras.activations', 'class_name': 'function', 'config': 'relu'}` and loads
  in safe mode (`named-fn Lambda Model.from_config -> LOADED`). Refusing *all* Lambda layers
  therefore needs our own check of the config.
- **Precedence gotcha:** the ambient scope beats the explicit argument
  (`serialization_lib.py:595-596`:
  `safe_mode = safe_scope_arg if safe_scope_arg is not None else safe_mode`). If anything in the
  process calls `keras.config.enable_unsafe_deserialization()`, then
  `deserialize_keras_object(..., safe_mode=True)` **still loads bytecode lambdas**. Wrapping the
  call in `SafeModeScope(True)` restores the refusal:
  ```
  in_safe_mode after enable_unsafe: False
  explicit safe_mode=True under global unsafe -> LOADED (explicit arg overridden!)
  SafeModeScope(True) under global unsafe -> ValueError Requested the deserialization of a `Lambda` layer ...
  in_safe_mode after scope: False   # scope restores the previous value
  ```

**Class resolution (independent of safe mode)**, `_retrieve_class_or_fn`
(`serialization_lib.py:932-1012`):
- Registered custom objects (`register_keras_serializable` / `custom_objects` /
  `custom_object_scope`) come first.
- `keras.*` names resolve through the export table. `NON_MODELING_APIS` (`:36`) is refused.
- `importlib.import_module` runs only for packages `keras`, `keras_hub`, `keras_cv`,
  `keras_nlp`, and the result must be a `KerasSaveable` subclass (`:997-1012`).
- Anything else raises `TypeError: Could not locate class 'Evil' ...` (checked with
  `module: "os"`). Swapping an activation for `builtins.eval` also failed to deserialize.

**Known bypasses (published advisories)**, all about loading `.keras`/`.h5` *files*:

| Advisory | Issue | Patched |
|---|---|---|
| CVE-2025-1550 / GHSA-48g7-3x6r-xfhp | ACE via crafted config | 3.9.0 |
| CVE-2025-8747 / GHSA-c9rc-mg46-23w3 | bypass of the above | 3.11.0 |
| CVE-2025-9905 / GHSA-36rr-ww3j-vrjv | `.h5` ignores safe_mode | 3.11.3 |
| CVE-2025-12058 / GHSA-qg93-c7p6-gg7f | `StringLookup`/`IndexLookup` vocabulary path → file read / SSRF at load | none listed |
| CVE-2026-1669 / GHSA-3m4q-jmj6-r34q | HDF5 external storage file disclosure | none listed |
| GHSA-h9wx-xjg7-vr2f (2026-12-04) | `TFSMLayer` RCE with safe_mode on | "≤3.16.0 / 3.16.0" (inconsistent, treat as open) |

Our path uses no files and no HDF5. The **layer classes** that touch files or foreign code
(`TFSMLayer`, `StringLookup`/`IndexLookup`/`TextVectorization` with path vocabularies,
`TorchModuleWrapper`, `JaxLayer`, `FlaxLayer`, `Lambda`) are still reachable from a plain
config. That calls for an allowlist.

## 4. Weight naming: `variable.path`

`Variable.__init__` sets `self._path = f"{current_path()}/{name}"` from the active name scope,
or just `name` (`backend/common/variables.py:156-160`). The `path` property is at `:356`.
Paths come from layer names, so they follow layer naming.

Functional model (`c1.py`):
```
auto layer names: ['input_layer', 'conv1d', 'global_average_pooling1d', 'dense', 'dense_1']
var paths: [('conv1d/kernel', (3, 3, 4), 'float32'), ('conv1d/bias', (4,), 'float32'),
            ('dense/kernel', (4, 5), 'float32'), ('dense/bias', (5,), 'float32'),
            ('dense_1/kernel', (5, 2), 'float32'), ('dense_1/bias', (2,), 'float32')]
second build names: ['input_layer_1', 'conv1d_1', 'global_average_pooling1d_1', 'dense_2', 'dense_3']
second paths: ['conv1d_1/kernel', ..., 'dense_3/kernel', 'dense_3/bias']
rebuilt names ['input_layer', 'conv1d', 'global_average_pooling1d', 'dense', 'dense_1']
rebuilt paths ['conv1d/kernel', 'conv1d/bias', 'dense/kernel', 'dense/bias', 'dense_1/kernel', 'dense_1/bias']
path mismatch: set()
rebuilt allclose True
```

- **Auto-generated names depend on process history.** Building the same architecture a second
  time gives `dense_2`, `dense_3`, and so on. `get_config()` stores the names that were
  actually given, and `from_config` **re-uses them verbatim**, even when they were taken
  earlier in the process. Two rebuilds from one config both produced `h/kernel`, so the
  config, not the process, decides the names.
- **Paths depend on how the model was built.** A `Sequential` built with an `Input` creates
  its variables inside the model's name scope. `Sequential.from_config` builds them through
  `build_from_config` outside that scope (`models/sequential.py:368-400`):
  ```
  original Sequential(name="seq"):     ['seq/h/kernel', 'seq/h/bias', 'seq/o/kernel', 'seq/o/bias']
  Sequential.from_config(get_config): ['h/kernel', 'h/bias', 'o/kernel', 'o/bias']   (built? False)
  deserialize_keras_object(serialize_keras_object(seq)): ['seq/h/kernel', 'seq/h/bias']  (stable on a 2nd round)
  ```
  Nested sub-models add a prefix: `['inner/d/kernel', 'inner/d/bias', 'head/kernel', 'head/bias']`.
  An unrelated BatchNorm Sequential got `sequential_1/bn/gamma ...`.
- **`Model.from_config` cannot load a Sequential config.** It raises
  `ValueError: Unrecognized keyword arguments passed to Model: {'layers': ...}`. Only
  `Sequential.from_config`, or `deserialize_keras_object` on a `serialize_keras_object` dict
  (which carries `module`/`class_name`/`build_config`), handles both kinds. Functional configs
  go through `functional_from_config` (`model.py:1046-1084`).

**Get and set by path.** There is no public `model.get_variable(path)`. Build the map
yourself:
`{v.path: v for v in model.weights}` → `v.assign(np.asarray(val, dtype=v.dtype))`.
`assign` checks shapes (`ValueError: The shape of the target variable and the shape of the
target value in variable.assign(value) must match`). `model.set_weights(list)` /
`get_weights()` are positional, in `model.weights` order (`set_weights positional allclose
True`). `v.numpy()` returns `np.ndarray`. `v.trainable` tells BN moving stats apart:
```
BN paths [('.../bn/gamma', True), ('.../bn/beta', True), ('.../bn/moving_mean', False), ('.../bn/moving_variance', False)]
```

## 5. Counting parameters

`Layer.count_params()` (`layers/layer.py:1888-1902`) returns
`summary_utils.count_params(self.weights)`, so it **includes non-trainable** weights (BN with
4 features → 16). It raises if the model is not built:
`ValueError: You tried to call count_params on layer 'sequential', but the layer isn't built.`
For trainable-only counts, sum `np.prod(v.shape)` over `model.trainable_weights`. Example:
the Conv1D+Dense model above gives `count_params 77`.

## 6. JSON-serializability of `get_config()`

`json.dumps(model.get_config())` works directly for functional and Sequential models
(3,937 bytes for the 77-parameter model). Top-level keys are
`['name','trainable','layers','input_layers','output_layers']` for functional and
`['name','trainable','dtype','layers']` for Sequential. Each layer entry includes `module`,
`class_name`, `config`, `registered_name`, and `build_config`. The `config` holds the explicit
`DTypePolicy` and initializers. `Model.to_json()` (`model.py:780-796`) =
`json.dumps(serialize_keras_object(self))`, which adds `build_config` and `compile_config`.

Weights through JSON: `np.asarray(v).tolist()` → `json.dumps` → `np.asarray(..., dtype="float32")`
is **bit-exact** for float32 (`exact True`), because every float32 is exactly representable as
a Python float and `repr` round-trips. Cost is about 10 to 20 bytes of text per parameter, so
this only suits small networks.

## 7. Version and licence

- PyPI latest: **keras 3.16.0**, licence **Apache-2.0**. jax/jaxlib: Apache-2.0. scipy:
  BSD-3-Clause. All compatible with synalinks' Apache-2.0.
- `uv.lock` already resolves keras **3.15.1** (through `keras-tuner>=1.4`, a dev dep). Every
  behaviour above is identical on 3.15.1 and 3.16.0.
- Keras requires Python ≥3.11 (`Requires-Python`). Synalinks supports 3.12 to 3.14. jaxlib
  wheel coverage for 3.14 and Intel macOS is the likely constraint (see §1).

---

## Implications for our design

1. **Dependencies.** Add `keras>=3.16.0,<4` (newest; carries all listed advisory fixes up to
   CVE-2025-12060). Add **`jax` (+jaxlib) and `scipy`** too, because the numpy backend
   imports them unconditionally. Put them in an optional extra (e.g. `synalinks[neural]`) rather
   than core deps, since jaxlib is large and stuck at 0.4.38 on Intel Macs. Import keras
   **lazily** inside `NeuralNetwork`/`KerasNetwork` code paths, with a clear error naming the
   extra.
2. **Setting the backend.** In `synalinks/__init__.py`, call
   `os.environ.setdefault("KERAS_BACKEND", "numpy")` **only if `"keras" not in sys.modules`**.
   Use `setdefault` so a user's explicit `KERAS_BACKEND` wins. Never call
   `keras.config.set_backend`. When building a network, check `keras.backend.backend()`. Since
   the config and weights are backend-agnostic, either accept any backend for inference or
   raise a clear error if it is not numpy. Also detect the `disable_keras_backend()` stub (the
   real module has `keras.layers`) and raise.
3. **Isolate from `~/.keras/keras.json`.** It can set `floatx` to float16 or float64. Don't
   rely on `floatx`: store the dtype per layer (already in `DTypePolicy` inside the config) and
   cast on assign with `v.dtype`. Feed inputs as `float32` arrays. Expect `predict` to return
   `np.ndarray`, and convert to lists for DataModels.
4. **Canonical storage format:** `{"config": serialize_keras_object(model), "weights": {path: nested list}}`.
   - Use `keras.saving.serialize_keras_object` / `deserialize_keras_object` (not
     `get_config` + `Model.from_config`), so Sequential and Functional both round-trip and keep
     `build_config` (the model comes back built).
   - **Canonicalize paths at creation:** build the model, serialize it, deserialize it once,
     and take paths and values from *that* instance. Otherwise Sequential/nested prefixes can
     differ between the original and the rebuilt object (`seq/h/kernel` vs `h/kernel`).
   - On load, check that `set(stored_paths) == {v.path for v in model.weights}` and that each
     shape matches before `assign`. Fail loudly on any mismatch rather than falling back to
     positional `set_weights`.
5. **Safe load recipe:**
   ```python
   from keras.src.saving.serialization_lib import SafeModeScope  # private; pin keras <4
   _check_allowlist(cfg)   # recursive walk: every {"class_name": ...} must be in an allowlist
                           # of keras.layers built-ins (Dense, Conv1D, ..., InputLayer, DTypePolicy,
                           # initializers, activations as named strings); explicitly reject
                           # Lambda, TFSMLayer, TorchModuleWrapper, JaxLayer, FlaxLayer,
                           # StringLookup/IndexLookup/TextVectorization, any "__lambda__",
                           # and any non-keras "module".
   with SafeModeScope(True):          # beats a stray enable_unsafe_deserialization()
       model = keras.saving.deserialize_keras_object(cfg, safe_mode=True, custom_objects={})
   ```
   Verified on JSON-round-tripped configs (without the allowlist step):
   `Functional True ['h/kernel', 'h/bias', 'o/kernel', 'o/bias'] 23` and
   `Sequential True ['seq/h/kernel', 'seq/h/bias'] 15` (class, built, paths, count_params).
   Safe mode alone does **not** refuse a `Lambda` wrapping a named function, and does not
   survive a global `enable_unsafe_deserialization()`. That is why both the allowlist and the
   scope are needed. `SafeModeScope` is private API: keep a fallback (check `in_safe_mode()`
   and raise if it is `False`) or pin the minor version range and test it.
6. **Layer naming.** Ask users (and our examples) to give **explicit layer names**. Auto-names
   (`dense_2`) depend on how many layers the process has already built, so two identical
   networks made at different times get different keys. Once stored, names are stable because
   `from_config` re-uses them. Don't put a model's weights under a different config's keys.
7. **Parameter count.** Use `model.count_params()` (includes non-trainable BN stats) on a
   built model. For the "trainable" view, sum over `model.trainable_weights`. Only trainable
   weights should be exposed to optimizers. Keep non-trainable ones (moving mean and variance)
   in the JSON too.
8. **Precision and size.** float32 → JSON list → float32 is bit-exact, but text is about 15
   bytes per param. Cap network size (e.g. warn above about 100k params). Store `dtype` with
   each weight if non-float32 layers are allowed.
9. **No training in Keras.** `fit` raises on numpy. Weight updates have to come from our own
   optimizers writing values through `assign`. That suits weight-space programming, where the
   LM proposes the weights.
