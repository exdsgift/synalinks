# Test strategy: unit, functional and smoke tests

Type: grilling
Status: resolved
Blocked by: 05, 06, 09

## Question

What is the concrete list of tests per component, at each of the three levels (unit with mocks in CI; functional end-to-end with a scripted mocked LM in CI; smoke with a real LM, marked, outside CI)? Which properties must each test pin (round-trip, unsafe-config rejection, path/shape/max_params checks, budget enforcement, restoration after failure, no validation leakage, a full `compile()`/`fit()`)? How are the scripted LM responses built so the functional tests stay readable?

## Answer

- Test list per component, as agreed (one test pins every issue property and every decision of 05, 06, 09):
  - `build_network` (unit): valid net → model; non-allowlisted layer (Lambda, TFSMLayer) → `InvalidNetworkError`; broken config → readable error; missing/extra weight path → error; wrong shape → error; I/O mismatch vs data models → error; over `max_params` → error; weights → records → weights bit-exact; keras-tuner stub instead of Keras → clear error.
  - `KerasNetwork` (unit): `get_config`/`from_config` round trip; program save/load; `description` not changeable via candidate.
  - `NeuralNetwork` (unit): int/float/bool → feature vector in schema order; unsupported field → error at build; classification decoder (argmax → label); regression decoder; cache: weights-only change → no rebuild, architecture change → rebuild.
  - `WeightSpaceProgrammer` (unit): budget enforced (n+1 rejected); `max_evaluations=0` → evaluate always rejected; invalid candidate costs no budget; variable restored when evaluate fails; evaluate never receives validation data; sandbox holds no labelled data; patch applied on base candidate; `probe` costs no budget and returns no score; fallback chain without submit; cost counters; config round trip.
  - Functional (scripted mocked LM, in CI): `compile()` → `fit()` on XOR with a scripted agent (propose → evaluate → submit): variable changed, candidate population grew, metrics present; variant without submit triggers the fallback.
  - Smoke (real LM, outside CI): short XOR run with the cheap model; runs end to end and beats chance.
- Scripted LM: a small helper colocated with the optimizer tests that turns a list of Python snippets into `litellm.acompletion` responses; moved to `synalinks/src/testing/` only if other tests need it.
- Smoke gating: `@pytest.mark.skipif(not os.getenv("OPENROUTER_API_KEY"), ...)`; reuses the experiment script code.
- Where tests run: Linux container locally (official Python image, repo mounted; wheels exist for lancedb and jaxlib on Linux x86_64) for the TDD loop; the fork's GitHub Actions CI before every PR. Fallback: CI only if Docker is unavailable.
- Gotcha: pytest `filterwarnings = "error"`: an unexpected Keras warning fails tests; handle explicitly.

## Amended by the Stage 8 review (2026-12-06)

Decided by the user after the Stage 8 intermediate zoom out: level (c) has no separate smoke-test file. The experiment's pilot run (`run_rlm.py --budget 25 --seed 0` with the cheap model) is the smoke test: it must finish and write its result and trajectory. Tests of `probe`, patches and the `on_batch_begin` override are dropped with those features; a test subclass overriding `_search` checks the shared lock and fallback.

## Amended by the Stage 9 review (2026-12-06)

- One skip guard for every Keras-dependent test module: `os.environ.setdefault("KERAS_BACKEND", "numpy")`, `importorskip("jax")` and `importorskip("scipy")`, then `_keras()` inside `try/except ImportError: pytest.skip(...)`. A bare `importorskip("keras")` would skip silently, because Keras defaults to TensorFlow.
- `scripted_agent` adds `usage` to every response, and can script the RLM's closing call.
- New tests:
  - one per config-walk rule;
  - safe mode still on after `enable_unsafe_deserialization()`;
  - `to_variable` keeps the user's values;
  - the sandbox cannot read a host temporary file;
  - the order of the `evaluate` contract;
  - `optimizers.get` works;
  - PR 1 tests live in `lm_metrics_test.py` with its fakes.
- Local container: `--privileged`, `fuse3`, repository mounted at `/work`. Otherwise the sandbox tests are verified only in fork CI, which runs on the fork's `main`.
