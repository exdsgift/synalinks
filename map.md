# Map: Weight Space Programming Hackathon (Synalinks, issue #390)

Label: wayfinder:map

## Status

Destination reached on 2026-12-06: every design decision is taken. Remaining items below are execution-phase details, decided during `/to-tickets` or after the pilot run.

Spec drafted with EGM on 2026-12-06: [docs/designs/weight_space_programming.md](../../docs/designs/weight_space_programming.md) (status Reviewed). `/egm:egm-review` done on 2026-12-06: Stages 5-9 completed, Stage 7 and Stage 9 findings resolved, Stage 8 cuts applied (reports in [review/](review/)); decisions taken there are recorded as amendments in tickets 05-09. Tickets written with `/to-tickets` on 2026-12-06: implementation tickets 10-24 (see Implementation). Next: implementation in TDD, from the frontier.

## Destination

A complete, implementation-ready **spec + ticket plan + test strategy** for adding weight-space programming to Synalinks: the `NeuralNetwork` module, the `KerasNetwork` trainable variable, the RLM-based optimizer, their unit and functional tests, the reproducible experiment and the README. Nothing left to decide before implementation starts (then `/to-tickets` + TDD).

## Notes

- Domain: Synalinks framework (Keras-like, LM as optimizer, variables are JSON). Source of truth for the challenge: https://github.com/SynaLinks/synalinks/issues/390 and https://synalinks.com/en/hackathon/subject. Glossary: [CONTEXT.md](CONTEXT.md).
- Code lives on a branch of the fork `exdsgift/synalinks` (public, Apache-2.0); pieces go upstream as PRs (integration prizes, 4 × €50).
- Scope: the three core pieces only; extensions stay out (see Out of scope).
- Tests on three levels: (a) unit tests with mocks in CI; (b) functional end-to-end tests with a scripted mocked LM (`@patch("litellm.acompletion")`, as in `rlm_agent_test.py`) in CI; (c) the experiment's pilot run with a real LM, outside CI, is the smoke test (Stage 8).
- Code standard (user, standing): clean, lean, atomic code; abstractions and components used correctly (each with a clear, single responsibility and a narrow interface); every change starts by defining its scope; modular so that new implementations and fixes touch one place. Design tickets (05, 06, 07) also consult `mattpocock-skills:codebase-design` and must name each component's responsibility, interface and seams. Follow the repo's existing conventions (Keras-like Module/Variable/Optimizer patterns, colocated `*_test.py`, ruff + black 90 cols).
- Workflow (user, standing): Elephant-Goldfish Model (Google EGM plugin, `/egm:*`). The **master session** is the Elephant: it holds the map, works HITL grilling tickets with the user, drafts the spec (`/egm:egm-draft`) and dispatches work. **Goldfish** = fresh-context subagents reviewing the spec (`/egm:egm-review`) with no access to the conversation. **Worker sessions** (own worktree, one writer per file set) take AFK research tickets now and, after `/to-tickets`, implementation tickets in TDD; the master checks each worker's diff before marking work done.
- Where the plan lives: this folder is a git worktree of the orphan branch `plan/wsp-hackathon` on the fork (pushed to `origin`), inside the main checkout's gitignored `.scratch/`. Save changes with a commit here and `git push`. Raw copies of web pages in `research/` stay local (`.gitignore`).
- Skills for grilling tickets: `mattpocock-skills:grilling` + `mattpocock-skills:domain-modeling`; research tickets: `mattpocock-skills:research`.
- Rules read on 2026-12-07 (https://synalinks.com/en/hackathon/rules, and the French text, which prevails). Articles 2 and 5.2 allow "only" open weights models whose license permits derivatives. 5.3 ties this to edited weights, but the wording does not say whether it covers the agent's LM; the experiment uses `openai/gpt-5.5`. The subject, the hackathon page and issue #390 (no comments) name no LLM. Settled on 2026-12-07: the organizer (Yoan, on Discord) said closed models may be used too, so the `openai/gpt-5.5` runs stand. The submission form is not published yet: it will be posted on the hackathon page and on Discord.
- Packaging, decided by the user on 2026-12-08 after rereading the rules (EN and FR), the subject and the hackathon page: the submission is the branch `feat/neural-network` of the fork, not `main`, which is left to follow upstream (the fork also holds unrelated work). The rules ask only for a public Apache-2.0 repository accessible to the jury plus the form (art. 4, 8.2) and the disclosure of prior building blocks (5.1). PR #4 (spec) now targets `feat/neural-network`; PR #3 stays open and unmerged, since CI runs only on PRs to `main`. At submission: a tag and a GitHub Release on the last commit, with short notes and the compare link `SynaLinks/synalinks main...exdsgift:feat/neural-network`; the form gets the Release link. The fork's default branch stays `main`. For the integration prizes, a separate upstream PR with the library only (no submission README), after asking Yoan whether he wants it whole or split.
- Presentation, decided by the user on 2026-12-08: no paper-style report; the root README summary (exdsgift/synalinks#9) and the two experiment READMEs are the write-up. Do not propose it again.
- Deadlines (Paris): registration + Discord by 2026-12-18 23:59 (done by the user on 2026-12-08: form and Discord; the form asks for the GitHub account that publishes the repository, `exdsgift`); submission 2027-01-15 23:59. Judging: innovation 30, execution 25, fit 20, reproducibility 15, clarity 10.

## Implementation

Tickets 10-24 in [issues/](issues/), one file each, with **Lands in** (pull request, Must/Should, spec items) and **Blocked by**. The frontier is every ticket whose blockers are done; at the start, 10 and 11.

- PR 1: 10. PR 2: 11, 12, 13, 14 (Should). PR 3: 15, 16, 17 (Should). PR 4 (hackathon branch only): 18, 19, 20 (HITL), 21 (Should), 22, 23 (HITL), 24.
- Shortest path to the first real run: 11 → 13 → 15 → 16 → 19 → 20. The pilot (20) also waits for the allowlist (12), because it deserializes agent-written configs on the host and safe mode alone is rejected (spec, Alternative K).
- Done: 10 (PR 1 merged into the fork as exdsgift/synalinks#2), 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 (20 the pilot with the user: Haiku 5.5, test accuracy 0.976 for $0.0099; the full set runs on Sonnet 5.5 with budget 10; 12 to 22 merged into `feat/neural-network`, last at `8f765727`, which includes `main` and so ticket 10; examples, optimizers, neural and metrics tests: 487 passed at `b4199060`, example tests 14 passed at `8f765727`, docs build clean; random search, backprop and `report.py` run end to end; backprop: test accuracy 0.972 at seed 0; random search: test accuracy 0.513 at budget 10 seed 0, 0.578 at budget 25 seed 1). Workers start from the branch of the tickets they depend on; the spec's amendments from ticket 11 (`to_variable`, `build_config` shapes, duplicate paths, skip guard, layer names) are in the main checkout and not yet committed, so briefs point to the spec by absolute path.
- Definition of done for every AFK ticket: written test-first; `./shell/lint.sh` clean; `uvx black --line-length 90` and `uvx ruff format` on the touched files only; Keras and sandbox tests pass in the Linux container of the spec's Verification Plan, or in fork CI; the master session reviews the diff before the ticket's Status becomes `done`. The full `./shell/test.sh` runs before each pull request.

## Decisions so far

- [26: Rings with several proposals per run](issues/26-multi-proposal-run.md): both criteria met, A (default start 0.725 → 0.894 after 6 proposals, random 0.737) and B (1-unit start grew in 3 of 3 seeds, 0.897 vs backprop 0.617); $8.47; READMEs in exdsgift/synalinks#8, merged on 2026-12-08 as `49b70f96`
- [25: Demo: a network supplants a Decision](issues/25-supplanting-demo.md): criterion met (b25 +0.085 and +0.018 over backprop at N = 16 and 64, −0.040 from the `Decision`); $5.14; limits stated in both READMEs (`53c990b8`).
- [24: Experiment README and root README section](issues/24-experiment-readmes.md): both READMEs committed (`daccb634`); every rerun command checked as written.
- [23: Full experiment runs](issues/23-full-experiment-runs.md): delivered set on `openai/gpt-5.5`, all conditions on `467e1e43` after merging upstream `main`; verdict Met (b25 0.717 vs b0 0.504 and random 0.537); no flagged snippet. The pre-sync set (`c86e09b8`, b25 0.661) also met it and is archived.

<!-- one line per resolved ticket -->

- [Weight-space programming: what the papers actually did](issues/01-paper-research.md): blog-post origin, no RLM; host-counted forward-pass budget and no-fitting rule to copy; sandbox + labelled data would void the budget; experiment needs prior-free task, ablations, controls, equal-budget search baseline, sweep ≥3 seeds.
- [Synalinks internals the three pieces must plug into](issues/02-synalinks-code-research.md): small extension surface; program load breaks on dict-valued variable fields; evaluate must restore in `finally`; RLM host tools JSON-only and fixed at construction; optimizer LM not counted in metrics; copy `PythonSynthesis`.
- [Keras 3 facts: NumPy backend, safe mode, config and weight paths](issues/03-keras-research.md): NumPy backend needs jax+scipy; backend fixed at first import; safe mode needs our own layer allowlist; canonicalize weight paths via serialize→deserialize; pin keras>=3.16,<4.
- [LLM, cost budget and available time](issues/04-llm-and-time-budget.md): cheap LM for dev, strong LM for final runs, likely via OpenRouter (key not yet available, mocks until then); €30 cap; ~6 h/week (≈35 h).
- [KerasNetwork variable schema and NeuralNetwork module API](issues/05-variable-and-module-design.md): architecture as string + flat weight records; Keras as optional extra `synalinks[neural]` (amended in Stage 7; confirmed by the user on 2026-12-06 after the maintainers' answer), lazy import and lazy backend default; one module with internal output decoders; single `build_network` validator with layer allowlist; all Keras in one internal file; stub detected with clear error.
- [RLM optimizer design: agent, tools, budget, safety](issues/06-optimizer-design.md): `WeightSpaceProgrammer`; no labelled data in sandbox; host tools propose (free) / evaluate (budgeted, per-class accuracy) / submit(id); agent call behind a `_search` seam; fallback chain; own cost counters + `lm_metrics` fix (Stage 9, D2 a); Net2Net as prompt hint.
- [Original contributions beyond the core](issues/09-original-contributions.md): no agent-written text across proposals, `description` user-only (amends 05); patches, `probe` and history of attempts cut in Stage 8.
- [Test strategy: unit, functional and smoke tests](issues/07-test-strategy.md): per-component unit list, scripted-LM functional `fit()` on XOR, pilot run as smoke test (Stage 8); Linux container locally + fork CI.
- [Experiment design: task, baselines, metrics, reproducibility](issues/08-experiment-design.md): synthetic prior-free classifier, MLP <300 params, train/val/test split; one proposal per run, budgets 0/25 × 3 seeds (10 after the pilot if the cap allows); random search (`_search` subclass, Must) and JAX-backprop baselines; parameters fixed in Stage 9 (D3); cap checked before each run; pre-registered ≥10-point criterion; packaged in `examples/weight_space_programming/`.

## Not yet specified

- The loader fix for dict-valued variable fields, as its own small PR, if implementation hits it.
- Small upstream core fixes, each its own small PR like SynaLinks/synalinks#496 (the `_maybe_build` fix, merged). Decided 2026-12-07. Branches made on 2026-12-08 from upstream `main` `ae87c4ba`, test-first, reviewed by the master, pushed to the fork, opened upstream on 2026-12-08 with the user's OK:
  - `Module.get_build_config` saved the symbolic input, not its schema (ticket 13; worked around in `NeuralNetwork`): `34569dca`, branch `fix/build-config-schema`, SynaLinks/synalinks#499, merged upstream on 2026-12-08 as `c6e9cebc`. Now merged upstream: the `NeuralNetwork` override can go once `feat/neural-network` merges upstream `main` again.
  - OMEGA masked the variable recursively, emptying nested records such as a `KerasNetwork`'s weights (OMEGA probe, 2026-12-07): `1166ef21`, branch `fix/omega-top-level-mask`, SynaLinks/synalinks#500, merged upstream on 2026-12-08 as `8fcb19c0`. Not fixed, wider: OMEGA and `optimizer.py` strip `Trainable` keys with a recursive `out_mask` (about 15 call sites), so a nested field named like one of them would be lost.
  - A `MirageSandbox` left the host process's working directory at `/`, because libfuse `chdir("/")`s the process while mounting (CI of PR #3, 2026-12-08; `keras_tuner_utils_test` fixed on our side in `5ba5703d`): `132aff48` and `1fe841a1` (test docstring), branch `fix/sandbox-host-cwd`, SynaLinks/synalinks#501, merged upstream on 2026-12-08 as `530a04df`.
  - No fix needed: the Trainer averaging batch means (ticket 18) was fixed upstream by `beb9b76c` (2026-11-03), already in `feat/neural-network`; no release carries it yet (latest tag v0.7.1). Our comment saying otherwise in the rings `task.py` is removed in PR #7 (`0916419a`).
  - Seen in passing, not acted on: `Program.build_from_config` calls `_build_by_run_for_single_pos_arg` and `_build_by_run_for_kwargs`, defined nowhere.

## Out of scope

- Extensions from the issue's "welcome directions": pure NumPy variant with `from_keras`/`to_keras`, other agent scaffolds, generalizing the optimizer to Instructions/PythonScript (OMEGA benchmark), feature-label translation adapter, networks replacing Generator/ChainOfThought. Networks replacing a Decision came back as a second experiment: [25: Demo: a network supplants a Decision](issues/25-supplanting-demo.md). Out because the destination is the three core pieces; revisit as a fresh effort.
