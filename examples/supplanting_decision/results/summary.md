# Supplanting a Decision results

## Test accuracy

| Condition | Seeds | Accuracy | Balanced accuracy | Per seed |
| --- | --- | --- | --- | --- |
| Decision, zero-shot | 1 | 0.945 ± n/a | 0.940 ± n/a | 0.945 |
| LM, budget 0, N = 64 | 3 | 0.922 ± 0.003 | 0.912 ± 0.008 | s0 0.920, s1 0.920, s2 0.925 |
| LM, budget 25, N = 16 | 3 | 0.807 ± 0.158 | 0.761 ± 0.226 | s0 0.625, s1 0.890, s2 0.905 |
| LM, budget 25, N = 64 | 3 | 0.905 ± 0.018 | 0.905 ± 0.011 | s0 0.925, s1 0.890, s2 0.900 |
| LM, budget 25, N = 256 | 3 | 0.933 ± 0.010 | 0.928 ± 0.015 | s0 0.945, s1 0.925, s2 0.930 |
| Backprop, N = 16 | 3 | 0.722 ± 0.138 | 0.648 ± 0.216 | s0 0.625, s1 0.880, s2 0.660 |
| Backprop, N = 64 | 3 | 0.887 ± 0.029 | 0.858 ± 0.040 | s0 0.875, s1 0.920, s2 0.865 |
| Backprop, N = 256 | 3 | 0.913 ± 0.028 | 0.891 ± 0.036 | s0 0.900, s1 0.945, s2 0.895 |
| Backprop, N = 369 | 3 | 0.915 ± 0.015 | 0.889 ± 0.021 | s0 0.915, s1 0.930, s2 0.900 |
| Backprop, scaled inputs, N = 16 | 3 | 0.730 ± 0.130 | 0.656 ± 0.200 | s0 0.625, s1 0.875, s2 0.690 |
| Backprop, scaled inputs, N = 64 | 3 | 0.915 ± 0.015 | 0.900 ± 0.017 | s0 0.930, s1 0.900, s2 0.915 |
| Backprop, scaled inputs, N = 256 | 3 | 0.940 ± 0.013 | 0.933 ± 0.011 | s0 0.930, s1 0.935, s2 0.955 |
| Backprop, scaled inputs, N = 369 | 3 | 0.938 ± 0.019 | 0.928 ± 0.020 | s0 0.925, s1 0.930, s2 0.960 |

The standard deviation is the sample one (ddof = 1). The `Decision` ran once.

![Test accuracy against the number of labelled rows](crossover.png)

## Cost and latency

| Condition | Cost per 1,000 predictions (USD) | Latency per prediction (ms) | Training cost per run (USD) | Training wall time (s) |
| --- | --- | --- | --- | --- |
| Decision, zero-shot | 14.02 | 7,519.8 | none | n/a |
| LM, budget 0, N = 64 | 0.00 | 2.4 | 0.1141 | 92 |
| LM, budget 25, N = 16 | 0.00 | 2.5 | 0.0671 | 49 |
| LM, budget 25, N = 64 | 0.00 | 2.4 | 0.2140 | 150 |
| LM, budget 25, N = 256 | 0.00 | 1.8 | 0.2696 | 202 |
| Backprop, N = 16 | 0.00 | n/a | 0.0000 | 6 |
| Backprop, N = 64 | 0.00 | n/a | 0.0000 | 5 |
| Backprop, N = 256 | 0.00 | n/a | 0.0000 | 5 |
| Backprop, N = 369 | 0.00 | n/a | 0.0000 | 6 |
| Backprop, scaled inputs, N = 16 | 0.00 | n/a | 0.0000 | 5 |
| Backprop, scaled inputs, N = 64 | 0.00 | n/a | 0.0000 | 3 |
| Backprop, scaled inputs, N = 256 | 0.00 | n/a | 0.0000 | 4 |
| Backprop, scaled inputs, N = 369 | 0.00 | n/a | 0.0000 | 3 |

## Backprop learning rates

The best validation accuracy chooses the rate, and a tie goes to the lowest rate.

| Condition | Seed | Chosen rate | Validation accuracy at 0.001 / 0.003 / 0.01 | Test accuracy at 0.001 / 0.003 / 0.01 | Tie on validation |
| --- | --- | --- | --- | --- | --- |
| Backprop, N = 16 | 0 | 0.001 | 0.625 / 0.625 / 0.625 | 0.625 / 0.625 / 0.625 | tie between 0.001, 0.003, 0.01 |
| Backprop, N = 16 | 1 | 0.003 | 0.625 / 0.750 / 0.750 | 0.855 / 0.880 / 0.890 | tie between 0.003, 0.01 |
| Backprop, N = 16 | 2 | 0.001 | 0.750 / 0.750 / 0.750 | 0.660 / 0.690 / 0.685 | tie between 0.001, 0.003, 0.01 |
| Backprop, N = 64 | 0 | 0.001 | 0.906 / 0.906 / 0.906 | 0.875 / 0.880 / 0.880 | tie between 0.001, 0.003, 0.01 |
| Backprop, N = 64 | 1 | 0.01 | 0.875 / 0.875 / 0.906 | 0.925 / 0.930 / 0.920 | no |
| Backprop, N = 64 | 2 | 0.003 | 0.750 / 0.781 / 0.781 | 0.840 / 0.865 / 0.890 | tie between 0.003, 0.01 |
| Backprop, N = 256 | 0 | 0.01 | 0.812 / 0.820 / 0.828 | 0.880 / 0.885 / 0.900 | no |
| Backprop, N = 256 | 1 | 0.01 | 0.906 / 0.906 / 0.938 | 0.910 / 0.920 / 0.945 | no |
| Backprop, N = 256 | 2 | 0.01 | 0.828 / 0.852 / 0.891 | 0.835 / 0.875 / 0.895 | no |
| Backprop, N = 369 | 0 | 0.01 | 0.908 / 0.908 / 0.946 | 0.875 / 0.875 / 0.915 | no |
| Backprop, N = 369 | 1 | 0.01 | 0.908 / 0.903 / 0.919 | 0.920 / 0.930 / 0.930 | no |
| Backprop, N = 369 | 2 | 0.01 | 0.816 / 0.876 / 0.881 | 0.830 / 0.895 / 0.900 | no |
| Backprop, scaled inputs, N = 16 | 0 | 0.001 | 0.625 / 0.625 / 0.625 | 0.625 / 0.625 / 0.625 | tie between 0.001, 0.003, 0.01 |
| Backprop, scaled inputs, N = 16 | 1 | 0.001 | 0.875 / 0.875 / 0.875 | 0.875 / 0.890 / 0.900 | tie between 0.001, 0.003, 0.01 |
| Backprop, scaled inputs, N = 16 | 2 | 0.001 | 0.750 / 0.750 / 0.750 | 0.690 / 0.740 / 0.760 | tie between 0.001, 0.003, 0.01 |
| Backprop, scaled inputs, N = 64 | 0 | 0.01 | 0.812 / 0.938 / 0.969 | 0.900 / 0.915 / 0.930 | no |
| Backprop, scaled inputs, N = 64 | 1 | 0.001 | 0.875 / 0.844 / 0.812 | 0.900 / 0.895 / 0.870 | no |
| Backprop, scaled inputs, N = 64 | 2 | 0.001 | 0.812 / 0.812 / 0.812 | 0.915 / 0.935 / 0.920 | tie between 0.001, 0.003, 0.01 |
| Backprop, scaled inputs, N = 256 | 0 | 0.003 | 0.898 / 0.930 / 0.922 | 0.920 / 0.930 / 0.915 | no |
| Backprop, scaled inputs, N = 256 | 1 | 0.003 | 0.930 / 0.945 / 0.938 | 0.920 / 0.935 / 0.920 | no |
| Backprop, scaled inputs, N = 256 | 2 | 0.003 | 0.938 / 0.953 / 0.953 | 0.915 / 0.955 / 0.925 | tie between 0.003, 0.01 |
| Backprop, scaled inputs, N = 369 | 0 | 0.001 | 0.930 / 0.924 / 0.930 | 0.925 / 0.925 / 0.910 | tie between 0.001, 0.01 |
| Backprop, scaled inputs, N = 369 | 1 | 0.001 | 0.946 / 0.946 / 0.935 | 0.930 / 0.960 / 0.945 | tie between 0.001, 0.003 |
| Backprop, scaled inputs, N = 369 | 2 | 0.003 | 0.914 / 0.935 / 0.914 | 0.920 / 0.960 / 0.930 | no |

## Verdict

Criterion: mean test accuracy of budget 25 ≥ backprop at N = 16 and at N = 64, and at N = 64 ≥ the `Decision` − 0.05, 3 seeds each.

**Met.**

- Budget 25 minus backprop at N = 16: +0.085 (needs ≥ +0)
- Budget 25 minus backprop at N = 64: +0.018 (needs ≥ +0)
- Budget 25 at N = 64 minus the `Decision`: -0.040 (needs ≥ -0.05)
- Budget 25 minus backprop on scaled inputs at N = 16: +0.077 (not in the criterion)
- Budget 25 minus backprop on scaled inputs at N = 64: -0.010 (not in the criterion)

## Against hundreds of draws

Test accuracy of the methods without a language model, each trained on the N / 2 training
rows. A declared extra, added after every language model run. The LM ran on 3 draws of the
labelled rows: compare it with the column of the same 3 draws, not with the mean of 300.

| N | LM, budget 25 | Method | Same 3 draws | 300 draws, mean ± std |
| --- | --- | --- | --- | --- |
| 16 | 0.807 | Backprop | 0.722 | 0.801 ± 0.092 |
| 16 | 0.807 | Backprop, scaled inputs | 0.730 | 0.839 ± 0.093 |
| 16 | 0.807 | Logistic regression | 0.778 | 0.858 ± 0.081 |
| 64 | 0.905 | Backprop | 0.888 | 0.876 ± 0.050 |
| 64 | 0.905 | Backprop, scaled inputs | 0.915 | 0.917 ± 0.029 |
| 64 | 0.905 | Logistic regression | 0.920 | 0.920 ± 0.022 |
| 256 | 0.933 | Backprop | 0.912 | 0.900 ± 0.041 |
| 256 | 0.933 | Backprop, scaled inputs | 0.940 | 0.941 ± 0.014 |
| 256 | 0.933 | Logistic regression | 0.935 | 0.938 ± 0.011 |

## Networks written without any row

The networks of budget 0 on the 200 test rows and on all 569, none of which their agent
saw, beside a rule without language model: the mean of the ten fields, each mapped to 0..1
by its documented range, is malignant above a cut.

| Network or rule | 200 test rows | All 569 rows |
| --- | --- | --- |
| Written by the LM, s0 | 0.920 | 0.912 |
| Written by the LM, s1 | 0.920 | 0.917 |
| Written by the LM, s2 | 0.925 | 0.930 |
| Equal weights, cut at the middle of the ranges | n/a | 0.684 |
| Equal weights, cut at the median of the rows | n/a | 0.842 |

## Snippets flagged for manual review

Snippets that contain `grad`, `lstsq`, `optimize`, `fit(`, `epoch`, `sklearn`, `datasets`, `csv`, in any case.

### rlm_b0_n64_s0

Snippets run: 2. Flagged: 0.

### rlm_b0_n64_s1

Snippets run: 2. Flagged: 0.

### rlm_b0_n64_s2

Snippets run: 2. Flagged: 0.

### rlm_b25_n16_s0

Snippets run: 5. Flagged: 0.

### rlm_b25_n16_s1

Snippets run: 3. Flagged: 0.

### rlm_b25_n16_s2

Snippets run: 4. Flagged: 0.

### rlm_b25_n256_s0

Snippets run: 5. Flagged: 0.

### rlm_b25_n256_s1

Snippets run: 7. Flagged: 0.

### rlm_b25_n256_s2

Snippets run: 9. Flagged: 0.

### rlm_b25_n64_s0

Snippets run: 7. Flagged: 0.

### rlm_b25_n64_s1

Snippets run: 6. Flagged: 0.

### rlm_b25_n64_s2

Snippets run: 7. Flagged: 0.
