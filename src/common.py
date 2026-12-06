"""Shared PyOD models, scoring metrics and credit-card data loader."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.mcd import MCD
from pyod.models.ocsvm import OCSVM
from pyod.models.pca import PCA
from pyod.utils.utility import precision_n_scores
from sklearn.metrics import average_precision_score, roc_auc_score


SEED = 42
ROOT = Path(__file__).resolve().parents[1]


def get_methods():
    """Build fresh estimators with the shared demo settings."""
    return {
        "k-NN distance": KNN(n_neighbors=10, method="largest"),
        "LOF": LOF(n_neighbors=20, novelty=True),
        "Isolation Forest": IForest(n_estimators=100, max_samples=256, random_state=SEED),
        "Robust covariance": MCD(random_state=SEED),
        "One-Class SVM": OCSVM(kernel="rbf", gamma="scale"),
        "PCA": PCA(),
    }


def evaluate(y, scores):
    """Compute ranking metrics for binary labels (1 = fraud/anomaly)."""
    y = np.asarray(y).ravel()
    scores = np.asarray(scores).ravel()
    ranking = np.argsort(-scores, kind="stable")
    # Give PyOD a unique rank for each row so ties still fill exactly n slots.
    rank_scores = np.empty(scores.size, dtype=np.int64)
    rank_scores[ranking] = np.arange(scores.size, 0, -1)
    return {
        "roc_auc": roc_auc_score(y, scores),
        "ap": average_precision_score(y, scores),
        "precision_at_n": precision_n_scores(y, rank_scores),
        "precision_at_100": float(y[ranking[:100]].mean()),
    }


def load_creditcard(path=ROOT / "data" / "creditcard.csv"):
    """Read the Kaggle CSV and return unscaled features and binary labels."""
    data = pd.read_csv(path)
    return data.drop(columns=["Time", "Class"]), data["Class"].to_numpy()


def time_fit_score(model, x_train, x_test=None):
    """Return anomaly scores and elapsed fit + scoring time in seconds."""
    start = perf_counter()
    model.fit(x_train)
    if x_test is None:
        scores = model.decision_scores_
    else:
        scores = model.decision_function(x_test)
    return scores, perf_counter() - start
