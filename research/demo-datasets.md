# Candidate datasets for the WSP demo (LLM hand-writes tiny-NN weights from feature names)

Checked on 2026-12-07 against each dataset's own page. "Not stated" means the primary page does not say; nothing below is from memory unless marked UNVERIFIED.

## Comparison table

| # | Dataset | Rows | Features | Classes (balance) | Missing | Licence | Load | Domain prior | Source-stated baseline |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Breast Cancer Wisconsin (Diagnostic), UCI 17 | 569 | 30 (10 measures x mean/SE/worst); use the 10 means | 2: 212 M / 357 B (sklearn page) | none | CC BY 4.0 (UCI page) | `sklearn.datasets.load_breast_cancer` | strong (radius, concavity, texture up = malignant) | none on UCI page |
| 2 | ILPD Indian Liver Patient, UCI 225 | 583 (page also says 584) | 10: Age, Gender, TB, DB, Alkphos, Sgpt, Sgot, TP, ALB, A/G Ratio | 2: 416 disease / 167 none (71% majority) | none stated (A/G ratio has 4 NaN in the real file, UNVERIFIED) | CC BY 4.0 (UCI page) | `ucimlrepo` id 225 | strong (bilirubin, enzymes up; albumin down) | none |
| 3 | Pima Indians Diabetes (OpenML 37 / Kaggle mirror) | 768 | 8: pregnancies, plasma glucose, diastolic BP, triceps skinfold, 2-h insulin, BMI, pedigree function, age | 2: 500 / 268 | "None" per donor doc, but zeros stand for missing (R mlbench) | UNCLEAR: OpenML "Public", UCI page gone, Kaggle licence not found | OpenML id 37 | very strong | ADAP: 76% sens/spec on 192 held-out rows (original doc) |
| 4 | Wine Quality, UCI 186 | page says 4,898 (see doubt) | 11: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free SO2, total SO2, density, pH, sulphates, alcohol | quality 0-10, ordinal, unbalanced; binarize (e.g. >=6) | none | CC BY 4.0 (UCI page) | `ucimlrepo` id 186 / CSVs | moderate (alcohol up, volatile acidity down) | none |
| 5 | Heart Disease (Cleveland), UCI 45 | 303 | 13: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal | num 0-4; binary: 164 absent / 139 present | yes, 6 rows have `?` | CC BY 4.0 (UCI page) | `ucimlrepo` id 45; direct CSV (processed.cleveland.data) | strong | ~77% logistic-regression-derived discriminant; 74.8-78.9% others (heart-disease.names) |
| 6 | Heart Failure Clinical Records, UCI 519 | 299 | 12: age, anaemia, creatinine_phosphokinase, diabetes, ejection_fraction, high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex, smoking, time | death event, counts not stated | none | CC BY 4.0 (UCI page) | `ucimlrepo` id 519 | strong | none |
| 7 | Rice (Cammeo/Osmancik), UCI 545 | 3,810 | 7: Area, Perimeter, Major/Minor axis length, Eccentricity, Convex area, Extent | 2, counts not stated | none | CC BY 4.0 (UCI page) | `ucimlrepo` id 545 | weak | none |
| 8 | Raisin, UCI 850 | 900 | same 7 as rice | 2: 450 / 450 | none | CC BY 4.0 (UCI page) | `ucimlrepo` id 850 | weak | none |
| 9 | Banknote Authentication, UCI 267 | 1,372 | 4: variance, skewness, curtosis, entropy (wavelet-image stats) | 2; 762 / 610 from secondary sources only | none | CC BY 4.0 (UCI page) | `ucimlrepo` id 267 | very weak | none |

Sample-size warning: with a 256-row training arm, datasets under ~500 rows leave a tiny test set (Cleveland: 47 rows; Heart Failure: 43). Only rows 1, 2, 3, 4, 7, 9 leave a few hundred.

## Per-candidate notes

### 1. Breast Cancer Wisconsin (Diagnostic)
- UCI: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic ; DOI 10.24432/C5DW2B ; creators Wolberg, Mangasarian, Street, Street.
- Licence quote: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license." https://creativecommons.org/licenses/by/4.0/legalcode
- Class counts "212(M),357(B)", shape (569, 30): https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html . sklearn's page states no licence for the data, only its source (the UCI URL above) and BSD for the docs; the CC BY 4.0 comes from UCI.
- Features per UCI: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension, each as mean / standard error / worst (the "1" variables are the means). No missing values.
- Prior: an LLM knows bigger, more irregular nuclei = malignant. Use the 10 mean features to meet the <=15 limit. Radius, perimeter and area are collinear, which helps hand-writing weights.
- Baseline: UCI "Baseline Model Performance" section is empty. No source-stated number.

### 2. ILPD (Indian Liver Patient Dataset)
- https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset ; DOI 10.24432/C5D02C ; creators Ramana, Venkateswarlu.
- Licence quote: same CC BY 4.0 sentence; https://creativecommons.org/licenses/by/4.0/legalcode
- Page inconsistency: "# Instances" 583, description text 584. Target "Selector": 416 liver disease, 167 not. Gender is the only non-numeric column (0/1 encodable).
- Prior: strong for TB/DB (bilirubin up), Alkphos/Sgpt/Sgot (enzymes up), ALB and A/G ratio (down). Majority-class floor is 71%, so report accuracy vs that.
- Abbreviated names (TB, DB, Sgpt) are known to an LLM but should be spelled out in the prompt.

### 3. Pima Indians Diabetes (licence doubt)
- Original doc (owner NIDDK, donor Vincent Sigillito, JHU APL): https://www2.stat.duke.edu/courses/Fall00/sta290/datasets/pima.info . 768 rows, 8 attributes, class 0: 500, class 1: 268, "Missing attribute values: None", ADAP 76% on 192 held-out rows.
- UCI no longer serves it: https://archive.ics.uci.edu/ml/datasets/Pima+Indians+Diabetes returned HTTP 404; the R mlbench docs also say it is gone from UCI (https://search.r-project.org/CRAN/refmans/mlbench/html/PimaIndiansDiabetes.html), which also warns of impossible zeros (BP, BMI = 0) that encode missing values.
- OpenML id 37 (https://www.openml.org/api/v1/json/data/37) labels it licence "Public", source = the UCI page above, 768 instances. "Public" is an OpenML label, not a named licence, and rests on the UCI provenance.
- Kaggle page (kaggle.com/uciml/pima-indians-diabetes-database) returned 404 to me; I found no licence statement for it. A TU Berlin mirror lists the licence as "unknown".
- Verdict: does not meet the CC BY 4.0 / CC0 / public-domain requirement on evidence. Best prior and size of the lot, but treat as a licence risk.

### 4. Wine Quality
- https://archive.ics.uci.edu/dataset/186/wine+quality ; DOI 10.24432/C56S3T ; creators Cortez, Cerdeira, Almeida, Matos, Reis.
- Licence quote: same CC BY 4.0 sentence.
- Page says "4,898" instances but lists both red (82.2 KB) and white (258.2 KB) files; 4,898 is the white count, so the page is inconsistent. Count rows yourself (I did not).
- Target is a 0-10 sensory score: needs binarizing, which is an arbitrary design choice, and labels are noisy. Prior: alcohol and volatile acidity are known drivers; the rest are weak.

### 5. Heart Disease (Cleveland)
- https://archive.ics.uci.edu/dataset/45/heart+disease ; DOI 10.24432/C52P4X ; creators Janosi, Steinbrunn, Pfisterer, Detrano.
- Licence quote: same CC BY 4.0 sentence. UCI page says it has missing values ("Yes"); the raw file marks `?` in 6 rows.
- Class counts from https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/heart-disease.names : "Cleveland: 164 55 36 35 13 303" (num 0..4). Binary presence = 139 by subtraction.
- Direct file (no login): https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data (comma-separated, no header, 14 columns, `?` = missing).
- Baselines in heart-disease.names: "Approximately a 77% correct classification accuracy with a logistic-regression-derived discriminant function"; Cleveland: 77.0% (NTgrowth), 74.8% (C4), 78.9% (CLASSIT).
- Problem: 303 rows leaves almost no test set for the 256-row arm. Several features are coded categoricals (cp, restecg, slope, thal).
- Statlog (Heart), a 270-row variant without missing values, is also CC BY 4.0: https://archive.ics.uci.edu/dataset/145/statlog+heart (DOI 10.24432/C57303). Smaller still.

### 6. Heart Failure Clinical Records
- https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records ; DOI 10.24432/C5Z89R ; paper by Chicco and Jurman (BMC Med Inform Decis Mak 2020); no creators field on the page.
- Licence: same CC BY 4.0 sentence. 299 rows, 12 features, no missing values, no class counts on the page. `time` (follow-up period) is a leaky, odd feature for a prior-knowledge demo. Too few rows.

### 7. Rice (Cammeo and Osmancik)
- https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik ; DOI 10.24432/C5MW4Z ; Cinar and Koklu 2019, doi 10.18201/ijisae.2019355381.
- Licence: same CC BY 4.0 sentence. 3,810 rows, 7 morphological features, no missing values. Class counts are not on the UCI page or the author's page; I could not verify the Cammeo/Osmancik split (UNVERIFIED).
- Prior: an LLM knows what area or eccentricity mean but not which variety is bigger, so it cannot sign the weights. Weak.

### 8. Raisin
- https://archive.ics.uci.edu/dataset/850/raisin ; DOI 10.24432/C5660T ; Cinar, Koklu, Tasdemir 2020 (doi 10.30855/gmbd.2020.03.03). 900 rows, 450 Kecimen / 450 Besni, no missing values.
- Licence: same CC BY 4.0 sentence. UCI warns that some variable descriptions do not match their names (e.g. Perimeter). Weak prior, same reason as rice.

### 9. Banknote Authentication
- https://archive.ics.uci.edu/dataset/267/banknote+authentication ; DOI 10.24432/C55P57 ; creator Volker Lohweg. 1,372 rows, 4 features, no missing values.
- Licence: same CC BY 4.0 sentence. The 762 / 610 split is from secondary sources only (OpenML mirror, a Python wrapper), not the UCI page; label coding differs between sources.
- Prior: variance, skewness, curtosis, entropy of a wavelet-transformed image; an LLM cannot say which direction means forged. Very weak. Included as a negative control.

## Repo check: scikit-learn

Repo: the `feat/neural-network` checkout
- `pyproject.toml`: no mention of scikit-learn or sklearn.
- `uv.lock`: locked at `scikit-learn` 1.9.1 (line 4926), only as a transitive dependency of two packages:
  - `mlflow` (its dependency list, line 3155). `mlflow>=3.16.1` is a direct dependency in `pyproject.toml` (line 46).
  - `skops` 0.16.0 (line 5086), which mlflow itself depends on (line 3157).
- So it is installed in the env via mlflow, and `sklearn.datasets` is importable without a new dependency. It is not a declared direct dependency, so a new `import sklearn` in shipped code would rely on a transitive pin. Nothing was installed.

## Ranking

1. **Breast Cancer Wisconsin (Diagnostic)**: cleanly CC BY 4.0, bundled in sklearn (no network), 569 rows leaves 313 test rows after 256 train, strong "bigger and more irregular = malignant" prior; use the 10 mean features.
2. **ILPD (liver)**: CC BY 4.0, 583 rows, 10 clinical features with well-known directions (bilirubin, enzymes, albumin); 71% majority class makes the baseline honest but unforgiving.
3. **Pima Indians Diabetes**: best prior and size (768), but the licence is unestablished and UCI dropped it; use only if the organisers accept the OpenML "Public" label, or as an extra.
4. **Wine Quality (binarized)**: CC BY 4.0 and plenty of rows, but a noisy ordinal target and a weaker prior (mostly alcohol and volatile acidity).
5. **Heart Disease (Cleveland)**: strongest published baselines (~77%) and a strong prior, but 303 rows leaves a 47-row test set at 256 train, and it has missing values.

Not recommended: Rice, Raisin (weak prior), Banknote (no prior), Heart Failure (299 rows, `time` leakage).
