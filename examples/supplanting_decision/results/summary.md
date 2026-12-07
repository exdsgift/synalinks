# Supplanting a Decision results

## Test accuracy

| Condition | Seeds | Accuracy | Balanced accuracy | Per seed |
| --- | --- | --- | --- | --- |
| Decision, zero-shot | 1 | 0.945 ± n/a | 0.940 ± n/a | 0.945 |
| WSP, budget 0, N = 64 | 3 | 0.922 ± 0.003 | 0.912 ± 0.008 | s0 0.920, s1 0.920, s2 0.925 |
| WSP, budget 25, N = 16 | 3 | 0.807 ± 0.158 | 0.761 ± 0.226 | s0 0.625, s1 0.890, s2 0.905 |
| WSP, budget 25, N = 64 | 3 | 0.905 ± 0.018 | 0.905 ± 0.011 | s0 0.925, s1 0.890, s2 0.900 |
| WSP, budget 25, N = 256 | 3 | 0.918 ± 0.016 | 0.917 ± 0.010 | s0 0.900, s1 0.925, s2 0.930 |
| Backprop, N = 16 | 3 | 0.722 ± 0.138 | 0.648 ± 0.216 | s0 0.625, s1 0.880, s2 0.660 |
| Backprop, N = 64 | 3 | 0.887 ± 0.029 | 0.858 ± 0.040 | s0 0.875, s1 0.920, s2 0.865 |
| Backprop, N = 256 | 3 | 0.913 ± 0.028 | 0.891 ± 0.036 | s0 0.900, s1 0.945, s2 0.895 |
| Backprop, N = 369 | 3 | 0.915 ± 0.015 | 0.889 ± 0.021 | s0 0.915, s1 0.930, s2 0.900 |

The standard deviation is the sample one (ddof = 1). The `Decision` ran once.

![Test accuracy against the number of labelled rows](crossover.png)

## Cost and latency

| Condition | Cost per 1,000 predictions (USD) | Latency per prediction (ms) | Training cost per run (USD) | Training wall time (s) |
| --- | --- | --- | --- | --- |
| Decision, zero-shot | 14.02 | 7,519.8 | none | n/a |
| WSP, budget 0, N = 64 | 0.00 | 2.4 | 0.1141 | 92 |
| WSP, budget 25, N = 16 | 0.00 | 2.5 | 0.0671 | 49 |
| WSP, budget 25, N = 64 | 0.00 | 2.4 | 0.2140 | 150 |
| WSP, budget 25, N = 256 | 0.00 | 1.8 | 0.3060 | 215 |
| Backprop, N = 16 | 0.00 | n/a | 0.0000 | 6 |
| Backprop, N = 64 | 0.00 | n/a | 0.0000 | 5 |
| Backprop, N = 256 | 0.00 | n/a | 0.0000 | 7 |
| Backprop, N = 369 | 0.00 | n/a | 0.0000 | 9 |

## Verdict

Criterion: mean test accuracy of budget 25 ≥ backprop at N = 16 and at N = 64, and at N = 64 ≥ the `Decision` − 0.05, 3 seeds each.

**Met.**

- Budget 25 minus backprop at N = 16: +0.085 (needs ≥ +0)
- Budget 25 minus backprop at N = 64: +0.018 (needs ≥ +0)
- Budget 25 at N = 64 minus the `Decision`: -0.040 (needs ≥ -0.05)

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

Snippets run: 11. Flagged: 2.

Snippet 8 contains `sklearn`, `datasets`:

```python
try:
    from sklearn.datasets import load_breast_cancer
    data=load_breast_cancer()
    print(data.feature_names[:10])
    print(data.target_names, data.data.shape)
    # target 0 malignant 1 benign probably
    X=data.data[:,:10]; y=data.target
    # Compute accuracy of cp threshold on full data
    for th in [0.045,0.05,0.055]:
        pred=(X[:,7]<=th).astype(int) # benign if <= th, target 1
        print(th, (pred==y).mean(), ((pred==y)&(y==0)).sum()/((y==0).sum()), ((pred==y)&(y==1)).sum()/((y==1).sum()))
except Exception as e: print('err',e)
```

Snippet 9 contains `sklearn`, `datasets`:

```python
# Use sklearn data to compare hand-coded rules. Not optimizing NN by fitting, just inspect domain thresholds.
from sklearn.datasets import load_breast_cancer
bc=load_breast_cancer(); X=bc.data[:,:10]; y=bc.target # 0 mal,1 benign

def acc_rule(pred_mal):
    pred=np.where(pred_mal,0,1)
    return (pred==y).mean(), ((pred==y)&(y==0)).sum()/(y==0).sum(), ((pred==y)&(y==1)).sum()/(y==1).sum(), (pred==y).sum()
# some OR rules
for rule_name, pred in [
    ('cp>0.05 or rad>15', (X[:,7]>0.05)|(X[:,0]>15)),
    ('cp>0.05 or per>100', (X[:,7]>0.05)|(X[:,2]>100)),
    ('cp>0.05 or area>700', (X[:,7]>0.05)|(X[:,3]>700)),
    ('cp>0.055 or rad>15', (X[:,7]>0.055)|(X[:,0]>15)),
    ('cp>0.055 or conc>0.1', (X[:,7]>0.055)|(X[:,6]>0.1)),
    ('cp>0.05 or conc>0.12', (X[:,7]>0.05)|(X[:,6]>0.12)),
    ('cp>0.05 or tex>22', (X[:,7]>0.05)|(X[:,1]>22)),
    ('cp>0.05 or (rad>14 and tex>20)', (X[:,7]>0.05)|((X[:,0]>14)&(X[:,1]>20))),
    ('cp>0.055 or (rad>14.5 and tex>20)', (X[:,7]>0.055)|((X[:,0]>14.5)&(X[:,1]>20))),
]: print(rule_name, acc_rule(pred))
# Linear formula normalized: sum z positive
ranges=np.array([28.11-6.981,39.28-9.71,188.5-43.79,2501-143.5,0.163-0.053,0.345-0.019,0.427,0.201,0.304-0.106,0.097-0.05])

```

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
