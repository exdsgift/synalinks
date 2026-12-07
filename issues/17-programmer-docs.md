# 17: WeightSpaceProgrammer API docs (Should)

**What to build:** the documentation site has the `WeightSpaceProgrammer` page under Optimizers API.

**Lands in:** PR 3 · Should · spec items 17, 12 (PR 3 part)

**Blocked by:** 16 (RLM agent search)

**Status:** done (branch `claude/t17-optimizer-docs-bf0d0a`, commit `b22b10ec`; reviewed by the master on 2026-12-07; merged into `feat/neural-network` at `b4199060`)

- [x] mkdocstrings page with the note that the agent cannot import Keras in the Apple-silicon microVM sandbox; the Optimizers API index lists it; the navigation has the entry
- [x] `uv run zensical build --clean` builds
