from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression

from shm.models.multi_sensor import MultiSensorPCA


def feature_error_table(model: MultiSensorPCA, X: np.ndarray, names: List[str]) -> Dict[str, float]:
    err = model.per_feature_error(X)
    means = err.mean(axis=0)
    return {names[i]: float(means[i]) for i in range(min(len(names), len(means)))}


def fault_vs_structural(
    error_features: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """labels: 0 structural (construction), 1 sensor/fault (synthetic local)."""
    if len(np.unique(labels)) < 2 or len(labels) < 8:
        return {"accuracy": float("nan"), "n": float(len(labels))}
    clf = LogisticRegression(max_iter=200)
    clf.fit(error_features, labels)
    acc = float(clf.score(error_features, labels))
    return {"accuracy": acc, "n": float(len(labels)), "coef": clf.coef_.ravel().tolist()}
