# Supplanting a Decision results

## Test accuracy

| Condition | Seeds | Accuracy | Balanced accuracy | Per seed |
| --- | --- | --- | --- | --- |
| Backprop, N = 16 | 3 | 0.722 ± 0.138 | 0.648 ± 0.216 | s0 0.625, s1 0.880, s2 0.660 |
| Backprop, N = 64 | 3 | 0.887 ± 0.029 | 0.858 ± 0.040 | s0 0.875, s1 0.920, s2 0.865 |
| Backprop, N = 256 | 3 | 0.913 ± 0.028 | 0.891 ± 0.036 | s0 0.900, s1 0.945, s2 0.895 |
| Backprop, N = 369 | 3 | 0.915 ± 0.015 | 0.889 ± 0.021 | s0 0.915, s1 0.930, s2 0.900 |

The standard deviation is the sample one (ddof = 1). The `Decision` ran once.

![Test accuracy against the number of labelled rows](crossover.png)

## Cost and latency

| Condition | Cost per 1,000 predictions (USD) | Latency per prediction (ms) | Training cost per run (USD) | Training wall time (s) |
| --- | --- | --- | --- | --- |
| Backprop, N = 16 | 0.00 | n/a | 0.0000 | 6 |
| Backprop, N = 64 | 0.00 | n/a | 0.0000 | 5 |
| Backprop, N = 256 | 0.00 | n/a | 0.0000 | 7 |
| Backprop, N = 369 | 0.00 | n/a | 0.0000 | 9 |

## Verdict

Criterion: mean test accuracy of budget 25 ≥ backprop at N = 16 and at N = 64, and at N = 64 ≥ the `Decision` − 0.05, 3 seeds each.

**Not decidable**: every condition needs 3 seeds, and the `Decision` one pass, but WSP, budget 25, N = 16 has 0; WSP, budget 25, N = 64 has 0; Decision, zero-shot has 0.

## Snippets flagged for manual review

Snippets that contain `grad`, `lstsq`, `optimize`, `fit(`, `epoch`, in any case.

No trajectory.
