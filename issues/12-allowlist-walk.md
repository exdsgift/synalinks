# 12: Harden build_network with the allowlist walk and parameter count

**What to build:** a network config that uses anything outside the allowlist (layer, container, dtype policy, initializer, activation, config key, module) is refused before any Keras object exists, with an error naming the offending item, and an oversized network is refused from its computed parameter count before deserialization.

**Lands in:** PR 2 · Must · spec item 6 (`_check_config`, the allowlists, checks 2-3), item 9 (literal lists, checks 2 and 3)

**Blocked by:** 11 (Neural extra and Keras adapter happy path)

**Status:** done (branch `claude/t12-allowlist-da1c96`, commits `6357e9f7` and `f592d588`; reviewed by the master on 2026-12-06)

- [x] The allowlists are literals in the adapter; every listed initializer and activation resolves in Keras, and the `get_config()` keys of each allowlisted layer are in its `ALLOWED_LAYERS` entry
- [x] Layers are read only through the `ALLOWED_LAYERS` table, one entry per class with its keys, parameter count and output width (spec item 6, amended 2026-12-06): adding a layer is one entry and its tests
- [x] A stock `Dense` config with its default initializers and policy passes, and so does a `Functional` config with the same layers
- [x] One failing test per check-2 rule listed in item 9
- [x] `Dense(units=2**31)` is refused by the count and `deserialize_keras_object` is never called (spy)
- [x] The computed count equals `count_params()` for MLPs of several depths and widths, with and without bias, with `Dropout`, `Activation` and `ReLU`
- [x] `build_network` runs checks 2 and 3 between checks 1 and 4
- [x] Every `build_config` and `__keras_tensor__` shape equals the width the walk computed, so a small parameter count cannot allocate a large kernel (spec item 6, Graph rule, amended 2026-12-06)
- [x] Check 6 also refuses a record path that appears twice (spec item 6, amended 2026-12-06)

## Notes from ticket 11 (2026-12-06)

- From ticket 11: a `Dense` whose `build_config.input_shape` is `[null, 5000000]` behind a 3-feature `InputLayer` builds an 80 MB kernel although the computed count is 16; the two new criteria above close it. A spy on `deserialize_keras_object` cannot assert "called once": Keras calls it recursively per layer; "never called" works.

## Review by the master (2026-12-06)

- First commit `6357e9f7` on `claude/t12-allowlist-da1c96`: table and walk as specified, 131 tests green. Open before `done`: `module` required and pinned to what Keras 3.16.0 writes (spec item 6, Names, amended), because `keras.src.*` modules get imported and objects without `module` take the legacy path.
- Recorded in the spec: bare `"float32"` dtype where Keras writes it, null `input_shape` on a Functional container, `glu` and `threshold` left out of the activations.
