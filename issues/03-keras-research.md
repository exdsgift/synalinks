# Keras 3 facts: NumPy backend, safe mode, config and weight paths

Type: research
Status: resolved
Blocked by:

## Question

Which Keras 3 facts constrain the design? Specifically: what the NumPy backend supports for inference (layers, `predict`/`__call__`, limits); how `KERAS_BACKEND` must be set and what happens if Keras was already imported; how `safe_mode` works with `keras.Model.from_config` / `deserialize_keras_object` and what exactly it rejects (Lambda, custom objects); the stable naming of weights (`variable.path`, e.g. `dense_1/kernel`) and how to get/set weights by path; how to count parameters; JSON-serializability of `get_config()`; version to pin and licence compatibility.

## Context pointer
Findings: branch `research/keras-facts`, file `research/keras-facts.md` (commit 0f6ebb3). Check scripts were in the session scratchpad (`krscripts/c1.py`–`c7.py`).

## Answer

- NumPy backend needs `jax`+`jaxlib` and `scipy` (module-level imports); inference works for common layers, `fit` raises NotImplementedError. On Intel macOS jaxlib tops out at 0.4.38.
- `KERAS_BACKEND` is read once at first import: `setdefault` before any keras import; `~/.keras/keras.json` can force float16; conflicts with the existing `disable_keras_backend()` stub.
- Safe mode is weak: `Model.from_config` has no `safe_mode`; use `deserialize_keras_object` under `SafeModeScope(True)`; it only blocks bytecode lambdas, so we need our own layer allowlist (no Lambda, TFSMLayer, StringLookup file paths, Torch/Jax wrappers).
- Weight paths drift by construction route (auto-names, Sequential/nested prefixes); canonicalize with one serialize→deserialize pass, then key by path with set + shape checks. float32↔JSON is bit-exact (~15 bytes/param). `count_params` includes non-trainable weights.
- Pin `keras>=3.16.0,<4` (Apache-2.0); suggest an optional extra (keras, jax, scipy) with lazy import.
