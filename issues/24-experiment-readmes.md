# 24: Experiment README and root README section

**What to build:** a jury member can read what was done, what came out and how to rerun it, from the root README down to the experiment's own README.

**Lands in:** PR 4 · Must · spec items 18, 25

**Blocked by:** 23 (Full experiment runs)

**Status:** done

- [x] The experiment README holds everything item 18 lists, including the link to the commit that fixed the success criterion and the agent's description and `WSP_INSTRUCTIONS` quoted exactly
- [x] The root README section holds everything item 25 lists, including the disclosure of Synalinks as prior work with the list of files and pull requests this work adds
- [x] Every rerun command in the README runs as written

## Outcome (2026-12-07)

Committed as `daccb634` "docs: add the weight space programming README and the jury section" on `feat/neural-network`, not pushed.

- `examples/weight_space_programming/README.md` covers every point of spec item 18:
  - the criterion, with a link to commit `74aed07`;
  - the fixed setup;
  - the description and `WSP_INSTRUCTIONS`, printed from the module, so exactly what the agent receives;
  - the results with the plots, and the cost with the ECB rate of 1.0801;
  - the flagged `lstsq` snippet and its review;
  - the agent's behaviour, the limits and the model ids;
  - the microVM note and the rerun commands.
- The root `README.md` opens with the jury section of item 25. It lists fork PRs #1 and #2 and the files of the branch.
- Every rerun command was run as written in a clean copy without `results/`:
  - random search 10 and 25 and backprop reproduce the committed numbers exactly;
  - one LM run (b0 s0, $0.08) works but gives 0.500 instead of 0.511, because the LM is not deterministic, and the README now says so;
  - `report.py` runs, and `uv run pytest` passes (15).

  The Docker line is interactive (`-it … bash`), so I checked its non-interactive equivalent.
- On the user's request, the README does not mention the provider trouble from before the final set.
