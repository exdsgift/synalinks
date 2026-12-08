"""Write `breast_cancer.csv`: the 10 "mean" features and the label of every row.

    python make_dataset.py

Run once, and the CSV is committed: the experiment then needs no scikit-learn.
scikit-learn bundles the data (569 rows: 212 malignant, 357 benign), which comes
from the UCI repository. The `label` column holds the target name, so the file
reads without the codes of scikit-learn.

Breast Cancer Wisconsin (Diagnostic), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/legalcode).
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer
Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5DW2B
"""

import csv
from pathlib import Path

from sklearn.datasets import load_breast_cancer

FEATURES = 10  # the first ten columns of scikit-learn are the means


def main(path=Path(__file__).parent / "breast_cancer.csv"):
    data = load_breast_cancer()
    # "mean radius" -> "radius_mean", the names of `task.Features`
    names = [
        n.removeprefix("mean ").replace(" ", "_") + "_mean" for n in data.feature_names
    ]
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([*names[:FEATURES], "label"])
        for row, target in zip(data.data, data.target):
            writer.writerow([*row[:FEATURES].tolist(), data.target_names[target]])
    print(f"-> {path}")


if __name__ == "__main__":
    main()
