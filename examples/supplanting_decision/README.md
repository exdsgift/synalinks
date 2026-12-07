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

The criterion is fixed in the commit that adds this section, before any language model run.
On the mean test accuracy over 3 seeds, it is met if:
1. budget 25 is at least as accurate as backprop on the same rows, at N = 16 and at
   N = 64;
2. budget 25 at N = 64 is at most 0.05 below the `Decision`'s accuracy.

The first part is the claim of the domain prior, the second the claim of supplanting.
`report.py` applies both, and gives no verdict unless every condition it compares has all
its seeds. A result that misses is reported as it is.
