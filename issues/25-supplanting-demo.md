# 25: Demo: a network supplants a Decision

**Question:** design a second experiment in which a `NeuralNetwork`, written by the `WeightSpaceProgrammer`, does the job of an LM-driven `Decision` inside a program. The point is to raise the jury's innovation score (30%) with direction "networks supplanting Synalinks modules" of the subject (§6).

**Type:** grilling (HITL), with `mattpocock-skills:grilling` and `mattpocock-skills:domain-modeling`.

**Status:** done (2026-12-08): exdsgift/synalinks#5 merged into `feat/neural-network`, root README section in `53c990b8`

## Answer so far

Round 1 (2026-12-07):
- **Claim:** stories A and B together on one task.
  - **A, supplanting:** the network matches the `Decision`'s accuracy with no LM call per prediction.
  - **B, domain prior with few labels:** the agent reads the meaning of the fields and beats backprop when labels are few.
  - **C, reward without gradients:** not attempted.
- **Input:** numeric tabular data whose field names carry meaning. Text is out, because the agent cannot hand-write weights over hundreds of embedding dimensions it never sees.
- **Data:** a real public dataset, not a synthetic one.
- **Form:** a demo script in its own example folder, separate from `examples/weight_space_programming/`. A library API, such as a helper that supplants a `Decision`, comes only if the demo works, as a separate decision.

Round 2 (2026-12-07):
- **Conditions:**
  1. `Decision` zero-shot (one LM call per row);
  2. WSP budget 0;
  3. WSP budget 25 with N labelled rows;
  4. backprop on the same N rows;
  5. backprop on all training rows, as the ceiling.

  A `Decision` optimized with OMEGA on the same N rows is optional, only if the budget allows.
- **Label sweep:** N ∈ {16, 64, 256}, 3 seeds. N = 8 is added if backprop already matches the agent at 16.
- **LM:** the same model for the agent and the `Decision`. Nothing is spent until the organizer answers on rule 5.2: `openai/gpt-5.5` if it is allowed, otherwise the same open-weights model for both.
- **Metrics:**
  - test accuracy, balanced if the classes are unbalanced;
  - cost per 1,000 predictions;
  - latency per prediction;
  - one-off training cost;
  - plus the agent's network explained in words.
- **Information:** one data model, with the same field names and descriptions, for the `Decision` and the network.
- **Dataset:** Breast Cancer Wisconsin (Diagnostic), the 10 "mean" features. It has 569 rows (212 malignant, 357 benign), no missing values, the CC BY 4.0 licence from UCI, and it is bundled in scikit-learn. Candidates and sources are in [research/demo-datasets.md](../research/demo-datasets.md), kept locally.
  - Risk: the data is close to linear, so backprop may already do well at N = 16.
  - Open detail: scikit-learn is only a transitive dependency, through mlflow. Either declare it or ship the CSV with the CC BY attribution.

Round 3 (2026-12-07):
- **Input scale:** raw values. Each field's description gives its unit and its documented range, taken from the dataset's public documentation, not from rows; it is the same text for the agent and the `Decision`. The allowlist has no `Normalization` layer, so the agent scales inside its first layer.
- **Labelled rows:** N/2 form the training batch (`evaluate`) and N/2 the validation batch (survival), for the agent and backprop alike. Backprop picks its learning rate on the validation half, as `run_backprop.py` does.
- **Network:** starts as a 10→8→2 MLP (106 parameters), with `max_params` 1,000 and one proposal per run.
- **Criterion**, fixed in a commit before any LM run. Met if, on the mean of 3 seeds:
  1. WSP budget 25 ≥ backprop at N = 16 and at N = 64;
  2. WSP budget 25 at N = 64 ≥ `Decision` zero-shot − 0.05.
- **Splits:** a fixed, stratified test set of 200 rows, drawn with a data seed and shared by every condition. The N labelled rows are drawn from the remaining 369. The `Decision` runs once over the 200 test rows.
- **Implementation:** a worker session, test-first, on its own branch, reviewed by the master before merging. Implementation may start before the organizer answers; only the LM runs wait.

Mechanical choices, by the master:
- **Folder:** `examples/supplanting_decision/`.
- **Output:** a `Diagnosis` data model with `label: Literal["malignant", "benign"]`.
- **Cost cap:** the €30 cap ($32.40) is shared with `examples/weight_space_programming/`, so the demo's cap check also counts the costs recorded there, plus the $1.90 spent outside both `results/` folders.
- **Latency:** wall time per prediction on the host, for the network (NumPy backend) and for the `Decision` (one LM call).

After the runs (2026-12-07, decided by the user on the master's recommendations):
- **Result:** criterion met on `openai/gpt-5.5` ($5.14 including the excluded run): WSP b25 beats backprop by +0.085 at N = 16 and +0.018 at N = 64, and is −0.040 from the `Decision` at N = 64.
- **Excluded run:** `rlm_b25_n256_s0` loaded the dataset from scikit-learn inside the sandbox. It was moved to `results/excluded/` (its cost still counts) and redone in a venv without scikit-learn; the network and the CSV are unreachable from the sandbox.
- **Memorization:** stated as a limit only. Some trajectories quote the true class means, though none at N = 16 or 64. Renaming the fields would not separate meaning from memory; that needs a dataset the model cannot have seen, which is a new design, not planned before the deadline.
- **`FieldSpec` without descriptions:** not changed now, because it would change the agent's prompt and the delivered runs. The demo passes the descriptions in the network's `description`; this goes in the root README's departures.
- **Imports in the sandbox:** not restricted now; stated in the README. The demo runs in a venv without scikit-learn. An import allowlist in the sandbox is future work.
- **OMEGA baseline:** not done. It needs a library fix, and it sees labelled rows while our agent does not.
- **PRs:** both worker branches go to `feat/neural-network` while PR #3 is open, and are merged with a merge commit, so the link to the criterion commit stays valid.
