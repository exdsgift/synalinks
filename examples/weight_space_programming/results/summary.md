# Weight space programming results

## Test accuracy

| Condition | Seeds | Mean ± std | Per seed |
| --- | --- | --- | --- |
| LM, budget 0 | 3 | 0.504 ± 0.006 | s0 0.511, s1 0.500, s2 0.500 |
| LM, budget 10 | 3 | 0.523 ± 0.000 | s0 0.523, s1 0.523, s2 0.523 |
| LM, budget 25 | 3 | 0.717 ± 0.043 | s0 0.743, s1 0.667, s2 0.740 |
| LM, budget 50 | 3 | 0.805 ± 0.130 | s0 0.955, s1 0.743, s2 0.718 |
| Random search, budget 10 | 3 | 0.530 ± 0.042 | s0 0.513, s1 0.578, s2 0.500 |
| Random search, budget 25 | 3 | 0.537 ± 0.039 | s0 0.533, s1 0.578, s2 0.500 |
| Random search, budget 50 | 3 | 0.532 ± 0.046 | s0 0.533, s1 0.578, s2 0.486 |
| Backprop | 3 | 0.970 ± 0.002 | s0 0.972, s1 0.970, s2 0.969 |
| LM, 1 hidden unit, budget 25 | 3 | 0.656 ± 0.054 | s0 0.718, s1 0.626, s2 0.624 |
| Random search, 1 hidden unit, budget 25 | 3 | 0.583 ± 0.053 | s0 0.522, s1 0.610, s2 0.616 |
| Backprop, 1 hidden unit | 3 | 0.617 ± 0.002 | s0 0.618, s1 0.617, s2 0.615 |
| LM, budget 25, 6 proposals | 3 | 0.894 ± 0.148 | s0 0.983, s1 0.976, s2 0.724 |
| Random search, budget 25, 6 proposals | 3 | 0.737 ± 0.049 | s0 0.712, s1 0.793, s2 0.705 |
| LM, 1 hidden unit, budget 25, 6 proposals | 3 | 0.897 ± 0.137 | s0 0.976, s1 0.739, s2 0.976 |
| Random search, 1 hidden unit, budget 25, 6 proposals | 3 | 0.583 ± 0.053 | s0 0.522, s1 0.610, s2 0.616 |
| Backprop, 2 hidden units | 3 | 0.757 ± 0.005 | s0 0.756, s1 0.752, s2 0.762 |
| Backprop, 3 hidden units | 3 | 0.935 ± 0.018 | s0 0.938, s1 0.952, s2 0.916 |
| Backprop, 4 hidden units | 3 | 0.958 ± 0.001 | s0 0.959, s1 0.957, s2 0.959 |
| (1+1)-ES, budget 10 | 3 | 0.632 ± 0.106 | s0 0.631, s1 0.738, s2 0.526 |
| (1+1)-ES, budget 25 | 3 | 0.687 ± 0.056 | s0 0.680, s1 0.747, s2 0.635 |
| (1+1)-ES, budget 50 | 3 | 0.745 ± 0.106 | s0 0.825, s1 0.784, s2 0.625 |
| (1+1)-ES, 1 hidden unit, budget 25 | 3 | 0.575 ± 0.054 | s0 0.516, s1 0.589, s2 0.621 |
| (1+1)-ES, budget 25, 6 proposals | 3 | 0.833 ± 0.163 | s0 0.884, s1 0.964, s2 0.651 |
| (1+1)-ES, 1 hidden unit, budget 25, 6 proposals | 3 | 0.591 ± 0.063 | s0 0.519, s1 0.634, s2 0.621 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | 5 | 0.972 ± 0.006 | s3 0.970, s4 0.979, s5 0.966, s6 0.977, s7 0.967 |

The standard deviation is the sample one (ddof = 1).

![Test accuracy by condition](accuracy.png)

## Cost per LM run

| Condition | Seed | Cost (USD) | Total tokens | Wall (s) |
| --- | --- | --- | --- | --- |
| LM, budget 0 | s0 | 0.1260 | 18,830 | 95 |
| LM, budget 0 | s1 | 0.1404 | 14,778 | 112 |
| LM, budget 0 | s2 | 0.0779 | 8,574 | 69 |
| LM, budget 10 | s0 | 0.1395 | 19,918 | 91 |
| LM, budget 10 | s1 | 0.2100 | 40,353 | 149 |
| LM, budget 10 | s2 | 0.1235 | 24,581 | 88 |
| LM, budget 25 | s0 | 0.2010 | 24,538 | 153 |
| LM, budget 25 | s1 | 0.2629 | 37,926 | 203 |
| LM, budget 25 | s2 | 0.1916 | 28,708 | 147 |
| LM, budget 50 | s0 | 0.2043 | 43,488 | 234 |
| LM, budget 50 | s1 | 0.2555 | 37,109 | 258 |
| LM, budget 50 | s2 | 0.2807 | 46,952 | 243 |
| LM, 1 hidden unit, budget 25 | s0 | 0.2171 | 31,408 | 171 |
| LM, 1 hidden unit, budget 25 | s1 | 0.2234 | 40,476 | 209 |
| LM, 1 hidden unit, budget 25 | s2 | 0.2012 | 48,708 | 141 |
| LM, budget 25, 6 proposals | s0 | 1.4311 | 231,258 | 726 |
| LM, budget 25, 6 proposals | s1 | 1.3990 | 239,930 | 663 |
| LM, budget 25, 6 proposals | s2 | 1.6544 | 280,366 | 752 |
| LM, 1 hidden unit, budget 25, 6 proposals | s0 | 1.1740 | 237,915 | 583 |
| LM, 1 hidden unit, budget 25, 6 proposals | s1 | 1.3637 | 251,498 | 655 |
| LM, 1 hidden unit, budget 25, 6 proposals | s2 | 1.4477 | 304,828 | 4994 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s3 | 1.0974 | 216,377 | 454 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s4 | 1.2679 | 244,021 | 493 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s5 | 1.6736 | 263,576 | 731 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s6 | 1.4217 | 249,191 | 589 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s7 | 1.7581 | 281,280 | 732 |

![Cost per LM run](cost.png)

## Verdict

Criterion: mean test accuracy of budget 25 ≥ budget 0 + 0.10 and > random search 25, 3 seeds each.

**Met.**

- Budget 25 minus budget 0: +0.213 (needs ≥ +0.10)
- Budget 25 minus random search 25: +0.180 (needs > 0)

## Network size

| Condition | Seed | Layer widths | Parameters (start → kept) |
| --- | --- | --- | --- |
| Random search, budget 10 | s0 | 8, 2 | 42 → 42 |
| Random search, budget 10 | s1 | 8, 2 | 42 → 42 |
| Random search, budget 10 | s2 | 8, 2 | 42 → 42 |
| Random search, budget 25 | s0 | 8, 2 | 42 → 42 |
| Random search, budget 25 | s1 | 8, 2 | 42 → 42 |
| Random search, budget 25 | s2 | 8, 2 | 42 → 42 |
| Random search, budget 50 | s0 | 8, 2 | 42 → 42 |
| Random search, budget 50 | s1 | 8, 2 | 42 → 42 |
| Random search, budget 50 | s2 | 8, 2 | 42 → 42 |
| LM, 1 hidden unit, budget 25 | s0 | 3, 2 | 7 → 17 |
| LM, 1 hidden unit, budget 25 | s1 | 2, 2 | 7 → 12 |
| LM, 1 hidden unit, budget 25 | s2 | 2 | 7 → 6 |
| Random search, 1 hidden unit, budget 25 | s0 | 1, 2 | 7 → 7 |
| Random search, 1 hidden unit, budget 25 | s1 | 1, 2 | 7 → 7 |
| Random search, 1 hidden unit, budget 25 | s2 | 1, 2 | 7 → 7 |
| LM, budget 25, 6 proposals | s0 | 64, 2 | 42 → 322 |
| LM, budget 25, 6 proposals | s1 | 8, 2 | 42 → 42 |
| LM, budget 25, 6 proposals | s2 | 8, 2 | 42 → 42 |
| Random search, budget 25, 6 proposals | s0 | 8, 2 | 42 → 42 |
| Random search, budget 25, 6 proposals | s1 | 8, 2 | 42 → 42 |
| Random search, budget 25, 6 proposals | s2 | 8, 2 | 42 → 42 |
| LM, 1 hidden unit, budget 25, 6 proposals | s0 | 32, 2 | 7 → 162 |
| LM, 1 hidden unit, budget 25, 6 proposals | s1 | 2, 2 | 7 → 12 |
| LM, 1 hidden unit, budget 25, 6 proposals | s2 | 16, 2 | 7 → 82 |
| Random search, 1 hidden unit, budget 25, 6 proposals | s0 | 1, 2 | 7 → 7 |
| Random search, 1 hidden unit, budget 25, 6 proposals | s1 | 1, 2 | 7 → 7 |
| Random search, 1 hidden unit, budget 25, 6 proposals | s2 | 1, 2 | 7 → 7 |
| (1+1)-ES, budget 10 | s0 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 10 | s1 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 10 | s2 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 25 | s0 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 25 | s1 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 25 | s2 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 50 | s0 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 50 | s1 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 50 | s2 | 8, 2 | 42 → 42 |
| (1+1)-ES, 1 hidden unit, budget 25 | s0 | 1, 2 | 7 → 7 |
| (1+1)-ES, 1 hidden unit, budget 25 | s1 | 1, 2 | 7 → 7 |
| (1+1)-ES, 1 hidden unit, budget 25 | s2 | 1, 2 | 7 → 7 |
| (1+1)-ES, budget 25, 6 proposals | s0 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 25, 6 proposals | s1 | 8, 2 | 42 → 42 |
| (1+1)-ES, budget 25, 6 proposals | s2 | 8, 2 | 42 → 42 |
| (1+1)-ES, 1 hidden unit, budget 25, 6 proposals | s0 | 1, 2 | 7 → 7 |
| (1+1)-ES, 1 hidden unit, budget 25, 6 proposals | s1 | 1, 2 | 7 → 7 |
| (1+1)-ES, 1 hidden unit, budget 25, 6 proposals | s2 | 1, 2 | 7 → 7 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s3 | 8, 2 | 7 → 42 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s4 | 64, 2 | 7 → 322 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s5 | 8, 2 | 7 → 42 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s6 | 64, 2 | 7 → 322 |
| LM, 1 hidden unit, budget 25, 6 proposals, new data | s7 | 4, 2 | 7 → 22 |

## Growth verdict

Criterion: on the 1-hidden-unit start, the kept network of budget 25 has more parameters than the start in at least 2 of 3 seeds, and its mean test accuracy is ≥ the mean of backprop + 0.10 and > random search 25, 3 seeds each.

**Not met**: negative or inconclusive, read the per-seed results.

- Grew in 2 of 3 seeds (needs ≥ 2)
- Budget 25 minus backprop: +0.039 (needs ≥ +0.10)
- Budget 25 minus random search 25: +0.073 (needs > 0)

## Proposals

Mean test accuracy after each proposal, over the seeds of the condition.

| Condition | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| LM, budget 25, 6 proposals | 0.725 | 0.749 | 0.855 | 0.864 | 0.865 | 0.894 |
| Random search, budget 25, 6 proposals | 0.537 | 0.606 | 0.646 | 0.676 | 0.720 | 0.737 |
| (1+1)-ES, budget 25, 6 proposals | 0.687 | 0.748 | 0.828 | 0.839 | 0.833 | 0.833 |
| LM, 1 hidden unit, budget 25, 6 proposals | 0.758 | 0.780 | 0.886 | 0.897 | 0.897 | 0.897 |
| Random search, 1 hidden unit, budget 25, 6 proposals | 0.583 | 0.583 | 0.583 | 0.583 | 0.583 | 0.583 |
| (1+1)-ES, 1 hidden unit, budget 25, 6 proposals | 0.575 | 0.591 | 0.591 | 0.591 | 0.591 | 0.591 |

![Test accuracy by number of proposals](proposals.png)

### Criterion A: iterating, from the default start

Criterion: on the default start, the mean test accuracy after proposal 6 is ≥ the mean after proposal 1 of the same runs + 0.10 and ≥ random search (6 proposals of 25) + 0.10, 3 seeds each.

**Met.**

- Proposal 6 minus proposal 1: +0.170 (needs ≥ +0.10)
- Proposal 6 minus random search: +0.158 (needs ≥ +0.10)
- Backprop minus proposal 6: +0.076 (reported, no threshold)

### Criterion B: growing, from the 1-hidden-unit start

Criterion: on the 1-hidden-unit start, the kept network after proposal 6 has more parameters than the start in at least 2 of 3 seeds, and its mean test accuracy is ≥ the mean of backprop + 0.10 and > random search (6 proposals of 25), 3 seeds each.

**Met.**

- Grew in 3 of 3 seeds (needs ≥ 2)
- Proposal 6 minus backprop: +0.280 (needs ≥ +0.10)
- Proposal 6 minus random search: +0.314 (needs > 0)

Reported apart, with no verdict: the mean is 0.897, below 0.90.

## Against the (1+1)-ES

A declared extra, added after every criterion was fixed, with no threshold: the mean test
accuracy of each LM condition next to the (1+1)-ES with the same evaluations and start.

| Condition | LM | (1+1)-ES | LM minus ES |
| --- | --- | --- | --- |
| budget 10 | 0.523 | 0.632 | -0.109 |
| budget 25 | 0.717 | 0.687 | +0.029 |
| budget 50 | 0.805 | 0.745 | +0.061 |
| 1 hidden unit, budget 25 | 0.656 | 0.575 | +0.081 |
| budget 25, 6 proposals | 0.894 | 0.833 | +0.061 |
| 1 hidden unit, budget 25, 6 proposals | 0.897 | 0.591 | +0.306 |

## Against hundreds of seeds

`many_seeds.py` runs the baselines again on 300 seeds each, on the same data, and adds
some stronger ones. A declared extra, added after every LM run above: the verdicts still
compare with the 3 committed seeds. The last column is how often as many seeds of the
baseline as there are LM runs, drawn at random, average at least as much as the LM.

| Condition | LM | Baseline | Mean ± std | 10% to 90% of the seeds | Reach 0.95 | As good as the LM by luck |
| --- | --- | --- | --- | --- | --- | --- |
| budget 10 | 0.523 | Random search | 0.556 ± 0.050 | 0.500 to 0.624 | 0% | 89% |
| budget 10 | 0.523 | Random search, N(0, 1) weights | 0.607 ± 0.066 | 0.528 to 0.692 | 0% | 99% |
| budget 10 | 0.523 | (1+1)-ES | 0.596 ± 0.068 | 0.514 to 0.690 | 0% | 98% |
| budget 10 | 0.523 | (1+1)-ES, first step 0.3 | 0.614 ± 0.072 | 0.522 to 0.717 | 0% | 99% |
| budget 25 | 0.717 | Random search | 0.576 ± 0.052 | 0.512 to 0.642 | 0% | < 1% |
| budget 25 | 0.717 | Random search, N(0, 1) weights | 0.646 ± 0.060 | 0.582 to 0.730 | 0% | 3% |
| budget 25 | 0.717 | (1+1)-ES | 0.659 ± 0.078 | 0.560 to 0.766 | 0% | 11% |
| budget 25 | 0.717 | (1+1)-ES, first step 0.3 | 0.675 ± 0.075 | 0.580 to 0.777 | 0% | 17% |
| budget 50 | 0.805 | Random search | 0.586 ± 0.055 | 0.520 to 0.659 | 0% | < 1% |
| budget 50 | 0.805 | Random search, N(0, 1) weights | 0.668 ± 0.059 | 0.595 to 0.750 | 0% | < 1% |
| budget 50 | 0.805 | (1+1)-ES | 0.710 ± 0.088 | 0.608 to 0.826 | 0% | 4% |
| budget 50 | 0.805 | (1+1)-ES, first step 0.3 | 0.733 ± 0.081 | 0.626 to 0.843 | 0% | 6% |
| 1 hidden unit, budget 25 | 0.656 | Random search | 0.535 ± 0.045 | 0.499 to 0.617 | 0% | < 1% |
| 1 hidden unit, budget 25 | 0.656 | (1+1)-ES | 0.593 ± 0.049 | 0.509 to 0.633 | 0% | < 1% |
| 1 hidden unit, budget 25 | 0.656 | (1+1)-ES that adds units | 0.655 ± 0.072 | 0.570 to 0.744 | 0% | 49% |
| 1 hidden unit, budget 25 | 0.656 | Adding random units | 0.646 ± 0.081 | 0.548 to 0.749 | 0% | 40% |
| budget 25, 6 proposals | 0.894 | Random search | 0.724 ± 0.094 | 0.610 to 0.856 | 0% | < 1% |
| budget 25, 6 proposals | 0.894 | (1+1)-ES | 0.790 ± 0.107 | 0.646 to 0.943 | 6% | 4% |
| budget 25, 6 proposals | 0.894 | (1+1)-ES, first step 0.3 | 0.826 ± 0.091 | 0.705 to 0.944 | 7% | 10% |
| budget 25, 6 proposals | 0.894 | (1+1)-ES that adds units | 0.844 ± 0.091 | 0.716 to 0.946 | 8% | 18% |
| budget 25, 6 proposals | 0.894 | Adding random units | 0.854 ± 0.083 | 0.724 to 0.936 | 3% | 22% |
| 1 hidden unit, budget 25, 6 proposals | 0.897 | Random search | 0.574 ± 0.059 | 0.500 to 0.634 | 0% | < 1% |
| 1 hidden unit, budget 25, 6 proposals | 0.897 | (1+1)-ES | 0.624 ± 0.025 | 0.615 to 0.638 | 0% | < 1% |
| 1 hidden unit, budget 25, 6 proposals | 0.897 | (1+1)-ES that adds units | 0.830 ± 0.085 | 0.717 to 0.935 | 3% | 9% |
| 1 hidden unit, budget 25, 6 proposals | 0.897 | Adding random units | 0.852 ± 0.085 | 0.732 to 0.936 | 5% | 19% |

## Replication of the growth, on new data

Criterion: in 5 new LM runs from the 1-hidden-unit start, with 6 proposals of 25 and each on its own draw of the rings, at least 2 end at a test accuracy ≥ 0.95.

**Met.**

- Solved: 5 of 5 (needs ≥ 2)
- (1+1)-ES that adds units, the search without LM that does it most often, solves 5.6% of 1000 seeds. At that rate it would solve 5 runs at least as often in less than 0.1% of the cases.

## Snippets flagged for manual review

Snippets that contain `grad`, `lstsq`, `optimize`, `fit(`, `epoch`, in any case.

### rlm_b0_s0

Snippets run: 4. Flagged: 0.

### rlm_b0_s1

Snippets run: 3. Flagged: 0.

### rlm_b0_s2

Snippets run: 2. Flagged: 0.

### rlm_b10_s0

Snippets run: 4. Flagged: 0.

### rlm_b10_s1

Snippets run: 7. Flagged: 0.

### rlm_b10_s2

Snippets run: 5. Flagged: 0.

### rlm_b25_s0

Snippets run: 4. Flagged: 0.

### rlm_b25_s1

Snippets run: 6. Flagged: 0.

### rlm_b25_s2

Snippets run: 5. Flagged: 0.

### rlm_b50_s0

Snippets run: 7. Flagged: 0.

### rlm_b50_s1

Snippets run: 6. Flagged: 1.

Snippet 6 contains `grad`:

```text
# Propose a plausible rectangular central-class classifier as backup, but submit best evaluated c45.
# Actually we'll just submit c45 (score 0.755) to avoid risking unevaluated degradation.
submit(result={'candidate_id':'c45'})
```

### rlm_b50_s2

Snippets run: 6. Flagged: 0.

### rlm_h1_b25_s0

Snippets run: 5. Flagged: 0.

### rlm_h1_b25_s1

Snippets run: 7. Flagged: 0.

### rlm_h1_b25_s2

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_b25_s0, proposal 1

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_b25_s0, proposal 2

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_b25_s0, proposal 3

Snippets run: 5. Flagged: 0.

### rlm_h1_k6_b25_s0, proposal 4

Snippets run: 5. Flagged: 0.

### rlm_h1_k6_b25_s0, proposal 5

Snippets run: 9. Flagged: 0.

### rlm_h1_k6_b25_s0, proposal 6

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_b25_s1, proposal 1

Snippets run: 5. Flagged: 0.

### rlm_h1_k6_b25_s1, proposal 2

Snippets run: 10. Flagged: 0.

### rlm_h1_k6_b25_s1, proposal 3

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_b25_s1, proposal 4

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_b25_s1, proposal 5

Snippets run: 9. Flagged: 0.

### rlm_h1_k6_b25_s1, proposal 6

Snippets run: 4. Flagged: 0.

### rlm_h1_k6_b25_s2, proposal 1

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_b25_s2, proposal 2

Snippets run: 14. Flagged: 0.

### rlm_h1_k6_b25_s2, proposal 3

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_b25_s2, proposal 4

Snippets run: 5. Flagged: 0.

### rlm_h1_k6_b25_s2, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_b25_s2, proposal 6

Snippets run: 12. Flagged: 0.

### rlm_h1_k6_new_b25_s3, proposal 1

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s3, proposal 2

Snippets run: 4. Flagged: 0.

### rlm_h1_k6_new_b25_s3, proposal 3

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s3, proposal 4

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_new_b25_s3, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s3, proposal 6

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_new_b25_s4, proposal 1

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s4, proposal 2

Snippets run: 10. Flagged: 0.

### rlm_h1_k6_new_b25_s4, proposal 3

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s4, proposal 4

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s4, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s4, proposal 6

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s5, proposal 1

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s5, proposal 2

Snippets run: 10. Flagged: 0.

### rlm_h1_k6_new_b25_s5, proposal 3

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s5, proposal 4

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s5, proposal 5

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_new_b25_s5, proposal 6

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s6, proposal 1

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s6, proposal 2

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_new_b25_s6, proposal 3

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s6, proposal 4

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_new_b25_s6, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s6, proposal 6

Snippets run: 6. Flagged: 0.

### rlm_h1_k6_new_b25_s7, proposal 1

Snippets run: 10. Flagged: 0.

### rlm_h1_k6_new_b25_s7, proposal 2

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s7, proposal 3

Snippets run: 8. Flagged: 0.

### rlm_h1_k6_new_b25_s7, proposal 4

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s7, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_h1_k6_new_b25_s7, proposal 6

Snippets run: 6. Flagged: 0.

### rlm_k6_b25_s0, proposal 1

Snippets run: 7. Flagged: 0.

### rlm_k6_b25_s0, proposal 2

Snippets run: 6. Flagged: 0.

### rlm_k6_b25_s0, proposal 3

Snippets run: 7. Flagged: 0.

### rlm_k6_b25_s0, proposal 4

Snippets run: 5. Flagged: 0.

### rlm_k6_b25_s0, proposal 5

Snippets run: 10. Flagged: 0.

### rlm_k6_b25_s0, proposal 6

Snippets run: 5. Flagged: 0.

### rlm_k6_b25_s1, proposal 1

Snippets run: 6. Flagged: 0.

### rlm_k6_b25_s1, proposal 2

Snippets run: 10. Flagged: 0.

### rlm_k6_b25_s1, proposal 3

Snippets run: 7. Flagged: 0.

### rlm_k6_b25_s1, proposal 4

Snippets run: 5. Flagged: 0.

### rlm_k6_b25_s1, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_k6_b25_s1, proposal 6

Snippets run: 5. Flagged: 0.

### rlm_k6_b25_s2, proposal 1

Snippets run: 4. Flagged: 0.

### rlm_k6_b25_s2, proposal 2

Snippets run: 8. Flagged: 0.

### rlm_k6_b25_s2, proposal 3

Snippets run: 7. Flagged: 0.

### rlm_k6_b25_s2, proposal 4

Snippets run: 8. Flagged: 0.

### rlm_k6_b25_s2, proposal 5

Snippets run: 7. Flagged: 0.

### rlm_k6_b25_s2, proposal 6

Snippets run: 11. Flagged: 0.
