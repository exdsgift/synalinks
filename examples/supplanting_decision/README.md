# Supplanting a Decision: can a network written from the meaning of its fields do its job?

A `Decision` reads ten measurements of a breast mass and answers "malignant or benign" with
one language model call per prediction. This experiment asks whether the
`WeightSpaceProgrammer` can write a small neural network that does the same job in the
same program, so that a prediction needs no language model call. It tests two claims:
- **Supplanting.** The network matches the `Decision`'s accuracy at no cost per prediction.
- **Domain prior with few labels.** The agent knows what the fields mean before it sees
  any score. With few labelled rows it beats backpropagation, which knows nothing.

The pieces are the ones of [`../weight_space_programming/`](../weight_space_programming/):
the `NeuralNetwork` module and the `WeightSpaceProgrammer` optimizer. That experiment has no
domain prior: two noisy rings, whose fields mean nothing. This one is built on a real
dataset whose fields do.

## Setup

Fixed before any run.

| What | Setting |
| --- | --- |
| Data | Breast Cancer Wisconsin (Diagnostic), the 10 "mean" features, raw values: 569 rows, 212 malignant and 357 benign. Each field's description gives its documented range, from the dataset documentation and not from the rows. |
| Shared data models | One `Features` data model for the `Decision` and the network, and the output `Diagnosis` with `label: Literal["malignant", "benign"]`. |
| Test set | 200 rows, stratified (75 malignant, 125 benign), drawn once with data seed 0 and the same for every condition. |
| Labelled rows | N ∈ {16, 64, 256}, drawn for each seed from the other 369 rows: N/2 form the training batch (what `evaluate` scores) and N/2 the validation batch (which decides what survives). |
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
5. **Backprop on all 369 rows.** The ceiling.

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
"Max" of the summary table of scikit-learn's `DESCR`, which rounds them to three
decimals: they are not computed from the rows.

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

Backprop has run, on commit `fba70de1`; the `Decision` and the `WeightSpaceProgrammer`
have not yet. The files are in [`results/`](results/): one JSON per run, and
[`results/summary.md`](results/summary.md), which `report.py` writes.

| Condition | Seeds | Accuracy | Balanced accuracy | Per seed | Learning rate per seed |
| --- | --- | --- | --- | --- | --- |
| Backprop, N = 16 | 3 | 0.722 ± 0.138 | 0.648 ± 0.216 | s0 0.625, s1 0.880, s2 0.660 | 1e-3, 3e-3, 1e-3 |
| Backprop, N = 64 | 3 | 0.887 ± 0.029 | 0.858 ± 0.040 | s0 0.875, s1 0.920, s2 0.865 | 1e-3, 1e-2, 3e-3 |
| Backprop, N = 256 | 3 | 0.913 ± 0.028 | 0.891 ± 0.036 | s0 0.900, s1 0.945, s2 0.895 | 1e-2, 1e-2, 1e-2 |
| Backprop, N = 369 | 3 | 0.915 ± 0.015 | 0.889 ± 0.021 | s0 0.915, s1 0.930, s2 0.900 | 1e-2, 1e-2, 1e-2 |

The standard deviation is the sample one (ddof = 1). Answering "benign" every time scores
0.625 on the test set. At N = 16 backprop is at that level on two seeds out of three, so
the first part of the criterion asks budget 25 to reach 0.722 there, and 0.887 at N = 64.

![Test accuracy against the number of labelled rows](results/crossover.png)

## Limits

- **The test set is small.** 200 rows: one accuracy near 0.9 has a standard error of
  about 0.02, and the criterion's margin to the `Decision` is 0.05. Three seeds are few,
  and backprop at N = 16 spans 0.625 to 0.880.
- **Backprop gets raw features and the rings' learning rates.** It trains on the raw
  values, as the agent's network receives them, at the learning rates 1e-3, 3e-3 and 1e-2
  of the rings experiment. From N = 256 the best rate is 1e-2, the top of that grid. Standardized
  inputs or a wider grid would probably help it, and were not tried.
- **The labelled rows are a plain random draw.** Not stratified: at N = 16 each half holds
  8 rows, and a class can be nearly absent from one.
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
- **One dataset.** These results say nothing about other fields, other sizes or networks
  with more than a few hundred parameters.

## Rerun

From the repository root, with the optional `neural` extra (Keras, JAX and SciPy):

```bash
uv sync --extra neural
cd examples/supplanting_decision
```

Backprop needs no key:

```bash
for n in 16 64 256 369; do for s in 0 1 2; do uv run python run_backprop.py --n $n --seed $s; done; done
```

The language model runs read the key variable of the model's provider: `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`. Each run adds up the cost recorded in
`results/` and in
[`../weight_space_programming/results/`](../weight_space_programming/results/), and the
$1.90 spent outside both, and refuses to start if one more run could pass the cap. It
never overwrites a result file, so move `results/` aside first. The cap of the whole
hackathon is 30 euros, which is $32.40.

```bash
uv run python run_decision.py --model <provider>/<id> --projected-cost 2.00 --cap-usd 32.40
for s in 0 1 2; do uv run python run_rlm.py --budget 0 --n 64 --seed $s --model <provider>/<id> --projected-cost 1.00 --cap-usd 32.40; done
for n in 16 64 256; do for s in 0 1 2; do uv run python run_rlm.py --budget 25 --n $n --seed $s --model <provider>/<id> --projected-cost 1.00 --cap-usd 32.40; done; done
uv run python report.py
```

`report.py` writes `results/summary.md` and `results/crossover.png`. The backprop runs
repeat their numbers exactly. The language model runs do not, because the model samples at
its default temperature.

The tests run with `uv run pytest` from this folder. Where `uv sync` does not work, for
example on an Intel Mac, the same commands run in a Linux container:

```bash
docker run --rm -it --privileged --env OPENAI_API_KEY -v "$PWD":/work -w /work python:3.13 bash -c "apt-get update && apt-get install -y fuse3 && pip install uv && uv sync --extra neural && cd examples/supplanting_decision && bash"
```
