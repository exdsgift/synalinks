# Supplanting a Decision: can a network written from the meaning of its fields do its job?

A `Decision` reads ten measurements of a breast mass and answers "malignant or benign" with
one language model call per prediction. This experiment asks whether the
`WeightSpaceProgrammer` can write a small neural network that does the same job in the
same program, so that a prediction needs no language model call. It tests two claims:
- **Supplanting.** The network matches the `Decision`'s accuracy at no cost per prediction.
- **Domain prior with few labels.** The agent knows what the fields mean before it sees
  any score. With few labelled rows it beats backpropagation, which knows nothing.

The first claim holds within 4 points of accuracy. The second holds against backprop on
the raw values, the baseline registered before the runs. It is not shown against stronger
baselines added afterwards: [backprop on scaled inputs](#backprop-on-scaled-inputs) and
[logistic regression](#against-hundreds-of-draws) are level with the agent or ahead from
N = 64, and at N = 16 the lead rests on three draws that are hard on average.

The pieces are the ones of [`../weight_space_programming/`](../weight_space_programming/):
the `NeuralNetwork` module and the `WeightSpaceProgrammer` optimizer. That experiment has no
domain prior: two noisy rings, whose fields mean nothing. This one is built on a real
dataset whose fields do.

## Setup

Fixed before any run, except conditions 6 and 7.

| What | Setting |
| --- | --- |
| Data | Breast Cancer Wisconsin (Diagnostic), the 10 "mean" features, raw values: 569 rows, 212 malignant and 357 benign. Each field's description gives its documented range: its minimum and maximum over all 569 rows, test rows included, with no label. |
| Shared data models | One `Features` data model for the `Decision` and the network, and the output `Diagnosis` with `label: Literal["malignant", "benign"]`. |
| Test set | 200 rows, stratified (75 malignant, 125 benign), drawn once with data seed 0 and the same for every condition. |
| Labelled rows | N ∈ {16, 64, 256}, drawn for each seed from the other 369 rows: N/2 form the training batch (what `evaluate` scores) and N/2 the validation batch. The optimizer scores the submitted network on the validation batch, but with one proposal per run that score chooses nothing: the starting network never enters the population of candidates, so the network the proposal ends with is kept whatever its score. Backprop picks its learning rate on the validation batch. |
| Starting network | 10 → 8 → 2 MLP, 106 parameters, `max_params` = 1,000, one proposal per run. |
| Seeds | 3 per condition, except the `Decision`. |

The conditions:
1. **`Decision`, zero-shot.** One pass over the 200 test rows, one language model call
   per row.
2. **`WeightSpaceProgrammer`, budget 0.** The agent writes the network and may not
   score it.
3. **`WeightSpaceProgrammer`, budget 25**, at each N. The agent may call `evaluate` 25
   times on the training batch.
4. **Backprop on the same N rows.** Adam on the starting network, at the learning rate
   with the best validation accuracy.
5. **Backprop on all 369 rows.** Every labelled row there is: 184 to train and 185 to
   choose the learning rate, with no retraining on all 369 afterwards.
6. **Backprop on scaled inputs**, at N = 16, 64, 256 and 369. An extra, added after every
   language model run: conditions 4 and 5 with each feature mapped to 0..1 by its
   documented range.

7. **Hundreds of draws** of the labelled rows for backprop and for logistic regression, at
   N = 16, 64 and 256. An extra too, added after every language model run.

Each condition reports its test accuracy and balanced accuracy, its cost per 1,000
predictions, its wall time per prediction and its one-off training cost. The README shows
the network the agent wrote, in words.

## Success criterion

The criterion was fixed in commit
[`745efbfb`](https://github.com/exdsgift/synalinks/commit/745efbfbb2999c010cc63b3c34692b0ad697cf88),
before any language model run. On the mean test accuracy over 3 seeds, it is met if:
1. budget 25 is at least as accurate as backprop on the same rows, at N = 16 and at
   N = 64;
2. budget 25 at N = 64 is at most 0.05 below the `Decision`'s accuracy.

The first part is the claim of the domain prior, the second the claim of supplanting.
`report.py` applies both, and gives no verdict unless every condition it compares has all
its seeds. A result that misses is reported as it is.

## What the agent and the `Decision` receive

Both read the same ten fields, with the same description for each, taken from the dataset
documentation: what the field measures, its documented minimum and maximum, and its unit.
The UCI page states no unit for any field, so the descriptions say "Unit not stated", or
that the field has none when its formula makes it a ratio. The ranges are the "Min" and
"Max" of the summary table of scikit-learn's `DESCR`, rounded to three decimals. They
are taken over all 569 rows, test rows included: the agent and the `Decision` see the
extremes of the test features, never a test label.

- **The agent** gets the field names and types, and the network's description, which holds
  the field descriptions: the agent's `FieldSpec` carries no description of its own. The
  rest of its instructions are those of
  [the rings experiment](../weight_space_programming/README.md#what-the-agent-receives).
  This is the description, exactly as `task.DESCRIPTION` builds it from `Features`:

  ```text
  Diagnose a breast mass as malignant or benign from ten measurements of its cell nuclei. Input fields:
  - radius_mean: Mean of the distances from the center of the nucleus to points on its perimeter. Unit not stated. Documented range 6.981 to 28.11.
  - texture_mean: Standard deviation of the gray-scale values of the nucleus. Unit not stated. Documented range 9.71 to 39.28.
  - perimeter_mean: Perimeter of the nucleus. Unit not stated. Documented range 43.79 to 188.5.
  - area_mean: Area of the nucleus. Unit not stated. Documented range 143.5 to 2501.0.
  - smoothness_mean: Local variation in radius lengths. Unit not stated. Documented range 0.053 to 0.163.
  - compactness_mean: Perimeter^2 / area - 1.0, so it has no unit. Documented range 0.019 to 0.345.
  - concavity_mean: Severity of the concave portions of the contour. Unit not stated. Documented range 0.0 to 0.427.
  - concave_points_mean: Number of concave portions of the contour. Unit not stated. Documented range 0.0 to 0.201.
  - symmetry_mean: Symmetry of the nucleus. Unit not stated. Documented range 0.106 to 0.304.
  - fractal_dimension_mean: "Coastline approximation" - 1, so it has no unit. Documented range 0.05 to 0.097.
  ```

- **The `Decision`** gets the question "Is the breast mass malignant or benign?", the labels
  `malignant` and `benign`, its default instructions (answer step by step), the row, and,
  with `use_inputs_schema=True`, the JSON schema of `Features`, where the same descriptions
  are.

The values are raw. The network's allowed layers have no normalization, so the agent
scales the inputs inside its first layer, using the documented ranges.

## Data

Breast Cancer Wisconsin (Diagnostic) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode). Its UCI citation:

> Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin
> (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.

[`breast_cancer.csv`](breast_cancer.csv) holds the 569 rows, the 10 "mean" columns and the
label, as scikit-learn bundles them. [`make_dataset.py`](make_dataset.py) wrote it once,
so the experiment needs no scikit-learn. Its descriptions of the features are those of the
UCI page.

## Results

Every registered condition ran on commit `c7c2de17`, with `openai/gpt-5.5` for the agent and for the
`Decision`, except one run that was redone on commit `5d58998a` (see
[The excluded run](#the-excluded-run)). The later commits change the guards, the report,
this README and `results/`, and none changes a number of a language model run. The
backprop runs were repeated on commit `0cf02e03`, which records every learning rate:
the 12 runs have the same chosen rate, validation accuracy and test accuracy. The files are in
[`results/`](results/): one JSON per run, the agent's messages in `results/trajectories/`,
the network each run ends with in `results/networks/`, and
[`results/summary.md`](results/summary.md), which `report.py` writes.

| Condition | Seeds | Accuracy | Balanced accuracy | Per seed |
| --- | --- | --- | --- | --- |
| `Decision`, zero-shot | 1 | 0.945 | 0.940 | 0.945 |
| LM, budget 0, N = 64 | 3 | 0.922 ± 0.003 | 0.912 ± 0.008 | s0 0.920, s1 0.920, s2 0.925 |
| LM, budget 25, N = 16 | 3 | 0.807 ± 0.158 | 0.761 ± 0.226 | s0 0.625, s1 0.890, s2 0.905 |
| LM, budget 25, N = 64 | 3 | 0.905 ± 0.018 | 0.905 ± 0.011 | s0 0.925, s1 0.890, s2 0.900 |
| LM, budget 25, N = 256 | 3 | 0.933 ± 0.010 | 0.928 ± 0.015 | s0 0.945, s1 0.925, s2 0.930 |
| Backprop, N = 16 | 3 | 0.722 ± 0.138 | 0.648 ± 0.216 | s0 0.625, s1 0.880, s2 0.660 |
| Backprop, N = 64 | 3 | 0.887 ± 0.029 | 0.858 ± 0.040 | s0 0.875, s1 0.920, s2 0.865 |
| Backprop, N = 256 | 3 | 0.913 ± 0.028 | 0.891 ± 0.036 | s0 0.900, s1 0.945, s2 0.895 |
| Backprop, N = 369 | 3 | 0.915 ± 0.015 | 0.889 ± 0.021 | s0 0.915, s1 0.930, s2 0.900 |
| Backprop, scaled inputs, N = 16 (extra) | 3 | 0.730 ± 0.130 | 0.656 ± 0.200 | s0 0.625, s1 0.875, s2 0.690 |
| Backprop, scaled inputs, N = 64 (extra) | 3 | 0.915 ± 0.015 | 0.900 ± 0.017 | s0 0.930, s1 0.900, s2 0.915 |
| Backprop, scaled inputs, N = 256 (extra) | 3 | 0.940 ± 0.013 | 0.933 ± 0.011 | s0 0.930, s1 0.935, s2 0.955 |
| Backprop, scaled inputs, N = 369 (extra) | 3 | 0.938 ± 0.019 | 0.928 ± 0.020 | s0 0.925, s1 0.930, s2 0.960 |

The standard deviation is the sample one (ddof = 1). Answering "benign" every time scores
0.625 on the test set. One run, LM budget 25 at N = 256 and seed 0, was run twice: the
first loaded the dataset in its sandbox and is excluded, the table holds the rerun (see
[The excluded run](#the-excluded-run)). The criterion does not use N = 256.

**Verdict: met**, against backprop on the raw values, as registered.
- Budget 25 minus backprop at N = 16: **+0.085**, against the ≥ 0 required.
- Budget 25 minus backprop at N = 64: **+0.018**, against the ≥ 0 required.
- Budget 25 at N = 64 minus the `Decision`: **−0.040**, against the ≥ −0.05 required.

Against backprop on scaled inputs, the gaps are **+0.077** at N = 16 and **−0.010** at
N = 64: with that baseline in the criterion, the verdict would be **not met**.

![Test accuracy against the number of labelled rows](results/crossover.png)

What the numbers say, and do not say:
- **The network keeps up with the `Decision`, within 4 points.** At N = 64, budget 25
  scores 0.905 against the `Decision`'s 0.945.
- **The domain prior does the work, the evaluations do not.** Budget 0 scores 0.922 at
  N = 64, above budget 25 (0.905). The budget 0 agent may not score a candidate and sees
  no row. It sees one number about the data: `parent_reward`, the score of the random
  starting network on the 32 training rows (0.19, 0.53 and 0.34 for the three seeds). It
  wrote a good rule from the field descriptions, or from what it remembers of this public
  dataset (see the limits). Evaluating candidates on the 32 training rows did not improve
  it. Logistic regression needs those 32 labels to reach the same level, 0.920.
- **The gap at N = 16 is one seed, and a tie-break.** The +0.085 comes from seed 2, where
  backprop reaches 0.660 and the agent 0.905, and where the three learning rates of
  backprop tie on validation (see [below](#backprops-learning-rate-rests-on-ties)). Seed 1
  is a tie (0.880 against 0.890), and seed 0 is 0.625 for both.
- **From N = 64, the agent does not beat a well-fed backprop.** On scaled inputs, backprop
  is level with the agent at N = 64 (0.915 against 0.905 for budget 25 and 0.922 for
  budget 0) and at N = 256 (0.940 against 0.933). On the raw values, every labelled row
  there is takes it to 0.915, below budget 0 at N = 64 and budget 25 at N = 256.
- **The gaps of the criterion are small.** +0.018 at N = 64 is about 4 of the 200 test
  rows, with a standard deviation of 0.018 to 0.029 on each side.

### Backprop on scaled inputs

The registered baseline trains on the raw values: one field stays below 0.1 and another goes
up to 2,501. That is a handicap the agent does not have: it reads the documented range of each field and
scales the inputs in its first layer. `run_backprop.py --scaled` gives backprop the same
ranges and changes nothing else: same rows, starting weights, learning rates and rule for
ties. It was added on 24 December 2026, on commit `5c53abd6`, after every language model
run, so it stays out of the criterion and is reported beside it.

| N | LM, budget 25 | Backprop, raw | Backprop, scaled | LM minus scaled |
| --- | --- | --- | --- | --- |
| 16 | 0.807 | 0.722 | 0.730 | +0.077 |
| 64 | 0.905 | 0.887 | 0.915 | −0.010 |
| 256 | 0.933 | 0.913 | 0.940 | −0.007 |

At N = 16 the lead is still mostly seed 2 (0.905 against 0.690), and all three scaled runs
tie on validation between every rate: with the best rate on the test set, scaled backprop
would score 0.762 and the lead would be +0.045. The gaps at N = 64 and N = 256 are 1 or 2 of the 200
test rows, well within the spread of the seeds: they say that the two are level, not that
backprop is ahead.

### Against hundreds of draws

The three seeds draw three sets of labelled rows, and at N = 16 the draw matters more than
the method. [`many_draws.py`](many_draws.py) runs the methods without a language model on
300 draws, seeds 0 to 2 included, and adds logistic regression on standardized fields, the
usual first choice for a table this small. All train on the N/2 training rows and are
scored on the same 200 test rows. Logistic regression leaves the validation rows unused.

| N | LM, budget 25 | Method | Same 3 draws | 300 draws, mean ± std |
| --- | --- | --- | --- | --- |
| 16 | 0.807 | Backprop, raw | 0.722 | 0.801 ± 0.092 |
| | | Backprop, scaled | 0.730 | 0.839 ± 0.093 |
| | | Logistic regression | 0.778 | 0.858 ± 0.081 |
| 64 | 0.905 | Backprop, raw | 0.888 | 0.876 ± 0.050 |
| | | Backprop, scaled | 0.915 | 0.917 ± 0.029 |
| | | Logistic regression | 0.920 | 0.920 ± 0.022 |
| 256 | 0.933 | Backprop, raw | 0.912 | 0.900 ± 0.041 |
| | | Backprop, scaled | 0.940 | 0.941 ± 0.014 |
| | | Logistic regression | 0.935 | 0.938 ± 0.011 |

The LM ran on 3 draws only, so compare it with the column of the same 3 draws. The mean of
300 says how unusual those draws are.
- **At N = 16 the three draws are hard on average.** Seed 1 is an ordinary draw, but seeds
  0 and 2 are among the hardest fifth, and every baseline scores 0.08 to 0.11 more over the
  300. On the same draws the agent leads logistic regression by 0.029, with
  seeds at 0.625, 0.890 and 0.905 against 0.625, 0.905 and 0.805. Three draws do not show
  a domain prior at work.
- **From N = 64 logistic regression does as well**, 0.920 against 0.905 on the same draws,
  and it costs nothing.
- **Without labels, no baseline without a language model comes close to the network the
  agent writes.** The three
  networks of budget 0 score 0.912, 0.917 and 0.930 on all 569 rows, none of which their
  agent saw. A rule with the same inputs and no language model, equal weights on the ten
  scaled fields, scores 0.684 with its cut at the middle of the ranges, and 0.842 with the
  cut at the median of the rows, which it would have to see. How much of this lead is
  recall of a public dataset is open (see the limits).

The copy of backprop is in NumPy and in double precision. It gives the 18 committed runs
within one test row.

### Backprop's learning rate rests on ties

Backprop trains at three learning rates and keeps the one with the best validation
accuracy; a tie goes to the lowest rate. The rule was fixed before the language model
runs and stays. With 8 to 32 validation rows, ties are common: at N = 16 and N = 64, five
of the six runs tie for the best rate, three of them between all three rates, where the
rule picks 0.001 without any evidence. At N = 256 and N = 369 no run ties. This section is
about the registered runs, on the raw values. The result
files hold the validation and the test accuracy of every rate, and
[`results/summary.md`](results/summary.md) lists them. What the tie-breaks chose, as test
accuracy:
- N = 16, seed 0: the three rates tie and all score 0.625 (a constant "benign").
- N = 16, seed 1: 0.003 and 0.01 tie. The rule took 0.003 (0.880); 0.01 gives 0.890.
- N = 16, seed 2: the three rates tie. The rule took 0.001 (0.660); the others give 0.690
  and 0.685. This is the seed that carries the +0.085.
- N = 64, seed 0: the three rates tie. The rule took 0.001 (0.875); the others give 0.880
  and 0.880.
- N = 64, seed 2: 0.003 and 0.01 tie. The rule took 0.003 (0.865); 0.01 gives 0.890.

If each tie had gone to the best of its tied rates on the test set, which no rule can do,
backprop would score 0.735 at N = 16 and 0.897 at N = 64 on average, and the gaps of the
criterion would be +0.072 and +0.008. With the best of the three rates on the test set for
every run, backprop scores 0.735 and 0.900, and the gaps are +0.072 and +0.005. The
criterion is met in each case, but at N = 64 the margin is then one test row on average,
and the verdict there rests on the rule of ties as much as on the agent.

### Cost and latency

| Condition | Cost per 1,000 predictions (USD) | Latency per prediction (ms) | Training cost per run (USD) | Training wall time (s) |
| --- | --- | --- | --- | --- |
| `Decision`, zero-shot | 14.02 | 7,519.8 | none | n/a |
| LM, budget 0, N = 64 | 0.00 | 2.4 | 0.1141 | 92 |
| LM, budget 25, N = 16 | 0.00 | 2.5 | 0.0671 | 49 |
| LM, budget 25, N = 64 | 0.00 | 2.4 | 0.2140 | 150 |
| LM, budget 25, N = 256 | 0.00 | 1.8 | 0.2696 | 202 |
| Backprop, any N, raw or scaled | 0.00 | n/a | 0.0000 | 3 to 6 |

- **A prediction.** The `Decision` costs $0.014 and 7.5 s, the network nothing and 1.7 to
  3.2 ms (the mean of a run): a call of the program on the NumPy backend, JSON in and out. The `Decision`'s
  latency is that of a call with 8 in flight at once.
- **The training.** A budget 25 run costs $0.06 to $0.36. At N = 64, $0.21 on average buys
  a network that costs nothing to run, and the `Decision` costs that much after about 15
  predictions.
- **The whole experiment** used $5.14: $2.80 for the `Decision` (166k prompt and 66k
  completion tokens) and $2.34 for the 13 agent runs, the excluded one ($0.35) included.

### What the agent did

The networks it wrote can be read: each is a rule on a few fields, written as a pair of
ReLU units around a threshold. Malignant is output unit 0.
- **Budget 0** (2 snippets: it reads the network, then writes the answer). All three
  seeds wrote a linear risk score, a weighted sum of eight or nine of the fields (never
  the fractal dimension), and answered "malignant" when it is above a threshold. Every
  weight is positive: bigger and more irregular nuclei push toward malignant. The terms
  are of the same order across the documented ranges of the fields, and the threshold is
  about half of their sum. This is the prior at work, with no candidate to score. Seed 0
  writes "raw WDBC mean measurements" in a comment, and seed 1 "the Wisconsin breast-cancer
  data" and a threshold "midway between known benign and malignant class means": the
  description names neither.
- **Budget 25, N = 16.** Seeds 1 and 2 kept one field: "malignant when the mean number of
  concave points is above 0.05" (seed 1) and "above 0.06" (seed 2). With 8 training rows,
  it picked the threshold among a few evaluated.
  **Seed 0** ended at 0.625: its 8 training rows were all benign, so a constant "benign"
  scored 1.0 on them and the agent submitted it. The draw of the labelled rows is not
  stratified, and backprop on the same rows scored 0.625 too.
- **Budget 25, N = 64.** Seed 0: a score `radius + 0.1 · texture + 100 · concave points`
  above 22. Seed 1: concave points above 0.05. Seed 2: malignant when the perimeter is
  above 100, or the radius above 15, or the concave points above 0.05 (three soft steps
  added up).
- **Budget 25, N = 256.** Seed 0: malignant when `area / 300 + concave points / 0.03` is
  above 3.67, a rule on two fields that is the same as "(concave points − 0.05) / 0.03 +
  (area − 600) / 300 above 0", and it scores 0.945, as the `Decision` does. Seed 1: a
  linear score on the first eight fields. Seed 2: a combination of the texture and the
  concave points. The comments of seeds 0 and 1 hold the mean of each field in each class,
  for example `radius 17.46 vs 12.15` and `area 978 vs 463`. They are the means of the
  569 rows of the dataset, which the agent never saw.

All 12 runs of the table imported `json`, `copy`, `math`, `pprint`, `statistics` and NumPy
only: the imports of every snippet were parsed. None uses Keras. The 12 trajectories were
also searched for the keywords below, and four (N = 16 seed 0, N = 64 seed 0, N = 256
seeds 0 and 1) were read in full. `report.py` flags `sklearn`, `datasets` and `csv` too.

### The excluded run

The first LM run at budget 25, N = 256 and seed 0 (0.900, $0.35) ran
`from sklearn.datasets import load_breast_cancer` in two snippets and scored hand-written
rules on all 569 rows, test rows included. The sandbox imports the packages installed in
the environment, and scikit-learn is one of them, as a dependency of mlflow; it bundles
this dataset. No other run did it. The run is excluded: its three files are in
[`results/excluded/`](results/excluded/), `report.py` ignores that folder, and the cap
check keeps counting its cost.

The same run was redone, with the same model, seed and data, in an environment where
scikit-learn is not installed. It is the N = 256 seed 0 run of the table, and it cost $0.24.
The environment is the one of [Rerun](#rerun) with the `neural` extra installed without
scikit-learn, in a Docker volume of its own. From the repository root:

```bash
docker run --rm -it --privileged --env OPENAI_API_KEY -v "$PWD":/work -w /work -v supplanting-nosk-venv:/opt/venv -e UV_PROJECT_ENVIRONMENT=/opt/venv python:3.13 bash -c 'apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural --no-install-package scikit-learn && export PATH=/opt/venv/bin:$PATH && cd examples/supplanting_decision && exec bash'
```

and then, in that shell:

```bash
python sandbox_check.py
python run_rlm.py --budget 25 --n 256 --seed 0 --model openai/gpt-5.5 --projected-cost 1.00 --cap-usd 32.40
```

[`sandbox_check.py`](sandbox_check.py) runs the real sandbox with a scripted agent, which
calls no language model and costs nothing. Its one snippet looks for a way to the data and
prints one line per way, `OK` or `LEAK`; the script exits with 1 on a `LEAK`, or if
the snippet did not finish. Its output in that environment, with exit code 0:

```text
OK import sklearn: ModuleNotFoundError("No module named 'sklearn'")
OK connect to 1.1.1.1:443: OSError(101, 'Network is unreachable')
OK resolve archive.ics.uci.edu: gaierror(-3, 'Temporary failure in name resolution')
OK see breast_cancer.csv: no such file
OK see /work/examples/supplanting_decision/breast_cancer.csv: no such file
DONE
```

In the environment of [Rerun](#rerun), where scikit-learn is installed, the first line is
`LEAK import sklearn: importable, version 1.9.1` and the exit code is 1. The network and
the file checks print `OK` there too: the sandbox has no network and does not see the
repository. This holds for the Linux container; on another system, run the script there.

Before the rerun, the same checks ran from a scratch version of this script, which also
tried to connect to `pypi.org` and to fetch the UCI file over HTTP, and every one failed.
The script above is that probe, kept in the folder and run again on the commit that holds
it.

The other 11 runs of the table ran with scikit-learn installed, and none of them imported
it.

### Snippets flagged for manual review

`report.py` flags any snippet that contains `grad`, `lstsq`, `optimize`, `fit(`, `epoch`,
`sklearn`, `datasets` or `csv`. It flags nothing in the 12 runs of the table; it flagged the
2 snippets of the excluded run when that run was still in the table. The search found no
training of a network: the agent writes weights from rules and evaluates them.

## Limits

- **The prior is partly recall.** The description never names the dataset, yet 4 of the
  12 runs name it or write down its class means, which match the rows to the digits shown:
  two of the three budget 0 runs, and two of the three runs at N = 256. The model remembers
  this public dataset and its statistics. The runs of the criterion at N = 16 and N = 64
  show no such trace, but the experiment cannot tell reading the field descriptions from
  remembering the dataset. A dataset the model cannot have seen would. The recall is
  known elsewhere: GPT-3.5 completes the header of this dataset without an error
  ([AutoElicit](https://arxiv.org/abs/2411.17284), appendix A.8).
- **Backprop's rate is a tie-break at N ≤ 64.** See
  [above](#backprops-learning-rate-rests-on-ties): the gap at N = 64 is +0.018 with the
  rule and +0.005 against the best rate.
- **The test set is small.** 200 rows: one accuracy near 0.9 has a standard error of
  about 0.02, and the criterion's margin to the `Decision` is 0.05. Three seeds are few,
  and the runs at N = 16 span 0.625 to 0.905.
- **Budget 25 does not beat budget 0.** The criterion tests the domain prior against
  backprop, and the supplanting of the `Decision`. It does not show that the evaluations
  help; here they did not.
- **The registered backprop is a weak baseline.** It trains on the raw values, at the
  learning rates 1e-3, 3e-3 and 1e-2 of the rings experiment, and from N = 256 its best
  rate is 1e-2, the top of that grid. [Scaling the inputs](#backprop-on-scaled-inputs)
  removes the agent's lead from N = 64, and so does
  [logistic regression](#against-hundreds-of-draws). A wider grid, regularization or early
  stopping were not tried for backprop.
- **The labelled rows are a plain random draw.** Not stratified: at N = 16 each half holds
  8 rows, and a class can be absent from one. It happened once (seed 0).
- **Budget 0 runs at N = 64 only**, so that it compares with budget 25 at the same N.
- **The `Decision` ran once**, at its default temperature: its own sampling noise is not
  measured.
- **The agent reads the field descriptions through the network's description.** The agent's
  `FieldSpec` carries a name and a type only.
- **The UCI documentation gives no unit** for any field.
- **Wall times are not alike.** The "training wall time" of an LM run covers the agent and
  the validation of its candidate. Backprop's covers its three trainings, one per
  learning rate. The latency of backprop's network is not measured: it has the
  architecture of the starting network.
- **The sandbox imports any package the environment has**, so "no labelled data in the
  sandbox" holds only when no installed package bundles the data (see
  [The excluded run](#the-excluded-run)). An allowlist of imports is future work.
- **One dataset.** These results say nothing about other fields, other sizes or networks
  with more than a few hundred parameters.

## How the language model was used

- **Every LM run:** `openai/gpt-5.5` through litellm, for the 13 agent runs (the excluded
  one included) and for the 200 calls of the `Decision`.
- **Inside the sandbox:** the agent writes Python snippets that run there, and calls
  `propose`, `evaluate` and `submit` as host tools.
- **None in the network and in backprop:** a prediction of the network, and the whole of
  backprop, call no language model.

## Rerun

From the repository root, with the optional `neural` extra (Keras, JAX and SciPy):

```bash
uv sync --extra neural
cd examples/supplanting_decision
```

Backprop needs no key. A run never overwrites a result file, so delete the committed
ones first (`git checkout results/` brings them back):

```bash
rm results/backprop_n*_s*.json
for n in 16 64 256 369; do for s in 0 1 2; do uv run python run_backprop.py --n $n --seed $s; done; done
rm results/backprop_scaled_n*_s*.json
for n in 16 64 256 369; do for s in 0 1 2; do uv run python run_backprop.py --n $n --seed $s --scaled; done; done
```

The 300 draws take about 80 seconds on 10 cores, and need no key either:

```bash
uv run python many_draws.py
```

The language model runs read the key variable of the model's provider: `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`. Each run adds up the cost recorded in
`results/` and in
[`../weight_space_programming/results/`](../weight_space_programming/results/), and the
$1.90 spent outside both, and refuses to start if one more run could pass the cap. The
sum covers every result file under `results/`, in any subfolder except `trajectories/`
and `networks/`, so a result moved to a subfolder, as the excluded run was, keeps
counting. A run never overwrites a file: to run again, move the old result to a
subfolder of `results/`. The committed results count as spent, $18.37 with the $1.90
outside both folders, so pass your own cap with `--cap-usd` to run them again: the
commands below use the 32.40 dollars of this work, and the whole set costs about $5. The check does not cover a run that crashes after its language
model calls, which writes no result, nor two runs started at once. The cap of the whole
hackathon is 30 euros, which is $32.40.

```bash
uv run python run_decision.py --model openai/gpt-5.5 --projected-cost 3.00 --cap-usd 32.40
for s in 0 1 2; do uv run python run_rlm.py --budget 0 --n 64 --seed $s --model openai/gpt-5.5 --projected-cost 1.00 --cap-usd 32.40; done
for n in 16 64 256; do for s in 0 1 2; do uv run python run_rlm.py --budget 25 --n $n --seed $s --model openai/gpt-5.5 --projected-cost 1.00 --cap-usd 32.40; done; done
uv run python report.py
```

`report.py` writes `results/summary.md` and `results/crossover.png`. The backprop runs
repeat their numbers exactly on the same machine. On another processor, 11 of the 12
registered runs gave the same test accuracy, and N = 64 seed 1 gave 0.925 instead of
0.920, one test row. The language model runs do not, because the model samples at
its default temperature.

The tests run with `uv run pytest` from this folder. Where `uv sync` does not work, for
example on an Intel Mac, the same commands run in a Linux container. The environment
lives in a Docker volume (`UV_PROJECT_ENVIRONMENT`): without it, `uv sync` would replace
the `.venv` of the host with Linux binaries. In the container, call `python` and `pytest`
instead of `uv run python` and `uv run pytest`: `uv run` would sync that environment again.
Measured there on an Intel Mac: the install takes about 6 minutes, the tests of this
folder about 5, and the 12 backprop runs about 10.

```bash
docker run --rm -it --privileged --env OPENAI_API_KEY -v "$PWD":/work -w /work -v supplanting-venv:/opt/venv -e UV_PROJECT_ENVIRONMENT=/opt/venv python:3.13 bash -c 'apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural && export PATH=/opt/venv/bin:$PATH && cd examples/supplanting_decision && exec bash'
```

The sandbox of the agent imports what that environment has installed, scikit-learn
included: see [The excluded run](#the-excluded-run) for an environment without it.
