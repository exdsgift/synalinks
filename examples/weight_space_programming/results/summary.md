# Weight space programming results

## Test accuracy

| Condition | Seeds | Mean ± std | Per seed |
| --- | --- | --- | --- |
| LM, budget 0 | 3 | 0.504 ± 0.006 | s0 0.511, s1 0.500, s2 0.500 |
| LM, budget 10 | 3 | 0.523 ± 0.000 | s0 0.523, s1 0.523, s2 0.523 |
| LM, budget 25 | 3 | 0.717 ± 0.043 | s0 0.743, s1 0.667, s2 0.740 |
| Random search, budget 10 | 3 | 0.530 ± 0.042 | s0 0.513, s1 0.578, s2 0.500 |
| Random search, budget 25 | 3 | 0.537 ± 0.039 | s0 0.533, s1 0.578, s2 0.500 |
| Backprop | 3 | 0.970 ± 0.002 | s0 0.972, s1 0.970, s2 0.969 |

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

![Cost per LM run](cost.png)

## Verdict

Criterion: mean test accuracy of budget 25 ≥ budget 0 + 0.10 and > random search 25, 3 seeds each.

**Met.**

- Budget 25 minus budget 0: +0.213 (needs ≥ +0.10)
- Budget 25 minus random search 25: +0.180 (needs > 0)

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
