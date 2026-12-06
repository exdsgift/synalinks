# 11: Neural extra and Keras adapter happy path

**What to build:** with `synalinks[neural]` installed, a Keras MLP turns into an architecture string plus flat weight records and back into a working model, and a model can be built from supplied architecture and weights through every check that does not need the allowlist. Without the extra, the user gets an `ImportError` naming `synalinks[neural]`; under `disable_keras_backend()`, a `RuntimeError` naming that function.

**Lands in:** PR 2 · Must · spec items 3, 4, 6 (all but `_check_config` and checks 2-3), 9 (the matching tests)

**Blocked by:** None (can start immediately)

**Status:** done (branch `claude/t11-keras-adapter-83dd0a`, commit `54e3d16`; reviewed by the master on 2026-12-06)

- [x] The `neural` extra and the `dev` group carry Keras, jax (with the Intel-macOS marker) and scipy; the lock is regenerated and the base dependencies do not change
- [x] Every Keras test module starts with the skip guard of item 9
- [x] `_keras()` sets the NumPy backend only when unset, keeps a preset value, leaves an already imported Keras untouched, and raises the two errors above (subprocess tests)
- [x] `to_variable`: an `Input`-built Sequential and its rebuild give the same paths; two identical networks give the same architecture string; non-default weights are copied bit for bit; a compiled model converts
- [x] `build_network` runs checks 1 and 4-8 in order, each failing with a one-sentence `InvalidNetworkError`; Keras errors in checks 5-8 are wrapped; no Keras object exists before check 5
- [x] Check 5 deserializes in safe mode even after `enable_unsafe_deserialization()` (subprocess, spy)
- [x] Records → model → records is bit-exact for float32
