# Weight space programming results

## Test accuracy

| Condition | Seeds | Mean ± std | Per seed |
| --- | --- | --- | --- |
| LM, budget 0 | 3 | 0.513 ± 0.015 | s0 0.511, s1 0.529, s2 0.500 |
| LM, budget 10 | 3 | 0.534 ± 0.073 | s0 0.492, s1 0.619, s2 0.492 |
| LM, budget 25 | 3 | 0.661 ± 0.100 | s0 0.775, s1 0.589, s2 0.620 |
| Random search, budget 10 | 3 | 0.530 ± 0.042 | s0 0.513, s1 0.578, s2 0.500 |
| Random search, budget 25 | 3 | 0.537 ± 0.039 | s0 0.533, s1 0.578, s2 0.500 |
| Backprop | 3 | 0.970 ± 0.002 | s0 0.972, s1 0.970, s2 0.969 |

The standard deviation is the sample one (ddof = 1).

![Test accuracy by condition](accuracy.png)

## Cost per LM run

| Condition | Seed | Cost (USD) | Total tokens | Wall (s) |
| --- | --- | --- | --- | --- |
| LM, budget 0 | s0 | 0.0564 | 7,098 | 36 |
| LM, budget 0 | s1 | 0.0710 | 7,578 | 47 |
| LM, budget 0 | s2 | 0.0918 | 8,393 | 60 |
| LM, budget 10 | s0 | 0.3445 | 32,255 | 223 |
| LM, budget 10 | s1 | 0.1636 | 30,290 | 117 |
| LM, budget 10 | s2 | 0.0966 | 17,603 | 53 |
| LM, budget 25 | s0 | 0.1398 | 23,921 | 85 |
| LM, budget 25 | s1 | 0.1664 | 32,356 | 91 |
| LM, budget 25 | s2 | 0.1851 | 29,265 | 101 |

![Cost per LM run](cost.png)

## Verdict

Criterion: mean test accuracy of budget 25 ≥ budget 0 + 0.10 and > random search 25, 3 seeds each.

**Met.**

- Budget 25 minus budget 0: +0.148 (needs ≥ +0.10)
- Budget 25 minus random search 25: +0.124 (needs > 0)

## Snippets flagged for manual review

Snippets that contain `grad`, `lstsq`, `optimize`, `fit(`, `epoch`, in any case.

### rlm_b0_s0

Snippets run: 2. Flagged: 0.

### rlm_b0_s1

Snippets run: 2. Flagged: 0.

### rlm_b0_s2

Snippets run: 2. Flagged: 0.

### rlm_b10_s0

Snippets run: 5. Flagged: 1.

Snippet 4 contains `lstsq`:

```python
import numpy as np
A=np.array([[-1,0],[0,-1],[-1,-1],[1,-1]],float)
y=np.array([.06,.09,.13,.09])
print(np.linalg.lstsq(A,y,rcond=None)[0])
# v for b if v.x>0

```

### rlm_b10_s1

Snippets run: 6. Flagged: 0.

### rlm_b10_s2

Snippets run: 4. Flagged: 0.

### rlm_b25_s0

Snippets run: 5. Flagged: 0.

### rlm_b25_s1

Snippets run: 6. Flagged: 0.

### rlm_b25_s2

Snippets run: 5. Flagged: 0.
