"""Run the optional credit-card LOF neighborhood-size experiment.

From the repository root: python -m scripts.lof_tuning
"""

import numpy as np
import pandas as pd
from pyod.models.lof import LOF
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common import ROOT, SEED, evaluate, load_creditcard, time_fit_score


CANDIDATES = (20, 50, 75, 100, 150, 200, 300, 500)
TRAIN_N = 50_000


def prepare_features(train, evaluation):
    """Fit the Amount scaler and draw the same training budget for every k."""
    train = train.copy()
    evaluation = evaluation.copy()
    scaler = StandardScaler().fit(train[["Amount"]])
    train["Amount"] = scaler.transform(train[["Amount"]]).ravel()
    evaluation["Amount"] = scaler.transform(evaluation[["Amount"]]).ravel()
    rows = np.random.RandomState(SEED).choice(len(train), TRAIN_N, replace=False)
    return train.iloc[rows].to_numpy(), evaluation.to_numpy()


def measure(split, k, train, evaluation, labels):
    model = LOF(n_neighbors=k, novelty=True)
    scores, _ = time_fit_score(model, train, evaluation)
    return {"split": split, "k": k, **evaluate(labels, scores)}


def main():
    features, labels = load_creditcard()
    train, test, train_labels, test_labels = train_test_split(
        features, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    with threadpool_limits(limits=4):
        for fold, (train_rows, val_rows) in enumerate(folds.split(train, train_labels), 1):
            x_train, x_val = prepare_features(train.iloc[train_rows], train.iloc[val_rows])
            rows.extend(
                measure(f"validation_{fold}", k, x_train, x_val, train_labels[val_rows])
                for k in CANDIDATES
            )
            print(f"Finished validation fold {fold}/3.", flush=True)

        validation = pd.DataFrame(rows)
        mean_ap = validation.groupby("k", sort=True)["ap"].mean()
        best_k = int(mean_ap.idxmax())
        print(mean_ap.to_string(), flush=True)
        x_train, x_test = prepare_features(train, test)
        test_result = measure("test", best_k, x_train, x_test, test_labels)

    destination = ROOT / "figures" / "E_lof_tuning.csv"
    destination.parent.mkdir(exist_ok=True)
    pd.DataFrame([*rows, test_result]).to_csv(destination, index=False)
    print(test_result, flush=True)


if __name__ == "__main__":
    main()
