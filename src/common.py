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


def make_scenario(i):
    """產生二維合成情境，回傳 X（shape (N, 2)）與 y（0 = 正常、1 = 異常）。

    每次呼叫都用 np.random.RandomState(42) 重新產生，同一個 i 的結果固定。

    - i=1 全域異常：正常 300 點來自中心 (0, 0)、標準差 1 的常態分布；
      15 個異常點在 [-6, 6]² 均勻抽樣，只留離原點超過 3.5 的點。
      異常點遠離所有正常資料，展示各方法都能抓到的基本情況。
    - i=2 局部異常：密群 200 點（中心 (0, 0)、標準差 0.3）加疏群 200 點
      （中心 (6, 6)、標準差 1.5）；10 個異常點放在密群周圍距中心 1.2–1.6 的環上。
      這些點的絕對距離不比疏群內部的點遠，只有相對於局部密度才異常，
      展示 LOF 的優勢，以及只看距離的 k-NN distance 為何失手。
    - i=3 成群異常：正常 300 點來自中心 (0, 0)、標準差 1 的常態分布；
      15 個異常點擠在 (4, 4) 附近、標準差 0.2。
      異常點彼此靠近，形成小群，展示 k-NN distance 等只看近鄰的方法
      會被同伴遮蔽（masking）。

    i 不是 1、2、3 時 raise ValueError。
    """
    if i not in (1, 2, 3):
        raise ValueError(f"i must be 1, 2 or 3, got {i!r}")

    rng = np.random.RandomState(SEED)
    if i == 1:
        normal = rng.normal(0.0, 1.0, size=(300, 2))
        kept = []
        while len(kept) < 15:
            candidates = rng.uniform(-6.0, 6.0, size=(15, 2))
            kept.extend(candidates[np.linalg.norm(candidates, axis=1) > 3.5])
        anomalies = np.array(kept[:15])
    elif i == 2:
        dense = rng.normal(0.0, 0.3, size=(200, 2))
        sparse = rng.normal(6.0, 1.5, size=(200, 2))
        normal = np.vstack([dense, sparse])
        angle = rng.uniform(0.0, 2 * np.pi, size=10)
        radius = rng.uniform(1.2, 1.6, size=10)
        anomalies = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    else:
        normal = rng.normal(0.0, 1.0, size=(300, 2))
        anomalies = rng.normal(4.0, 0.2, size=(15, 2))

    X = np.vstack([normal, anomalies])
    y = np.concatenate([np.zeros(len(normal), dtype=int), np.ones(len(anomalies), dtype=int)])
    return X, y
