# 13: NeuralNetwork module with KerasNetwork state

**What to build:** a user puts a small Keras network inside a Synalinks program (CUJ 1). `NeuralNetwork` takes a Keras model, or an architecture plus weights, keeps them in a `KerasNetwork` trainable variable, maps numeric input fields to features, decodes the output to an enum label or to numeric fields, and survives program save and load.

**Lands in:** PR 2 · Must · spec items 5, 7, 8, 10, 13

**Blocked by:** 11 (Neural extra and Keras adapter happy path)

**Status:** done (branch `claude/t13-neural-network-2685eb`, commits `b8c500b0` core fix and `7b722e9b` module; reviewed by the master on 2026-12-06)

- [x] A program built with the functional API builds and runs
- [x] `int`/`float`/`bool` fields give the feature order; any other input field raises `ValueError` at build
- [x] Classification returns the allowed value at the argmax, also for an enum given through `$ref`; regression returns one value per field, rounding `int` fields
- [x] A weights-only change is used on the next call without a rebuild; an architecture change rebuilds (spy on the adapter)
- [x] The description is the state variable's own; an empty one falls back to the `KerasNetwork` docstring
- [x] Program save/load restores identical records, and the first call after load validates through `build_network` (spy)
- [x] `get_config`/`from_config` round trip; `training=True` appends one prediction
- [x] Exported as `synalinks.NeuralNetwork` and `synalinks.modules.NeuralNetwork`; `./shell/api_gen.sh` leaves no diff

## Notes from ticket 11 (2026-12-06)

- Use the skip guard as ticket 11 wrote it, inside `mock.patch.dict(os.environ)` (spec item 9, amended), and name every layer and `Input` in tests: Keras numbers auto-generated names across models, so unnamed identical networks differ.

## Note from the master (2026-12-06)

- `Module._maybe_build` calls `len()` on a single `SymbolicDataModel`, so a custom `build(self, inputs)` with one input fails on the first functional call; no existing module hits it. Fixed in its own commit inside this ticket (`module.py` one line + a regression test in `module_test.py`), so it can also go upstream as a separate small PR.
- Second core bug, worked around locally: the default `Module.get_build_config` stores the symbolic input itself, so its schema is lost on `Program.load`. `NeuralNetwork` overrides `get_build_config` to store `{"input_schema": ...}`, the format the default `build_from_config` already reads. The core fix is a separate small upstream PR.
