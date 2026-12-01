"""XGBoost risk level for a strain channel.

The label is a rubric on anomaly_rate and unexplained_rate. Neither column, nor
anomaly_count (count / scored_windows is anomaly_rate), is a feature: the model
predicts the rubric level from the other detector columns in
results/model_comparison_by_variant.csv, so it cannot just copy the rule.
Scoring a sensor fits on every other sensor (leave-one-sensor-out) so the
channel being scored is not in the training rows.

Levels: low / medium / high. This is a structural-concern score from detector
stats, not a remaining-useful-life estimate.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPARISON_CSV = REPO_ROOT / "results" / "model_comparison_by_variant.csv"
MODEL_PATH = Path(__file__).resolve().parent / "storage" / "risk_xgb.json"

LEVELS = ("low", "medium", "high")
PREFERRED_VARIANT = "lstm_new_threshold"

_VARIANT_ID = {
    "feedforward": 0,
    "lstm_old_threshold": 1,
    "lstm_new_threshold": 2,
    "isolation_forest": 3,
    "xgboost_forecast": 4,
}


def _f(row: Dict[str, str], key: str) -> float:
    try:
        value = float(row.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return value


def rubric_level(row: Dict[str, str]) -> str:
    unexplained = _f(row, "unexplained_rate")
    anomaly_rate = _f(row, "anomaly_rate")
    if unexplained >= 0.45 and anomaly_rate >= 0.03:
        return "high"
    if unexplained >= 0.25 or anomaly_rate >= 0.04:
        return "medium"
    return "low"


# Columns the rubric label is computed from. Keep them out of features().
LABEL_COLUMNS = ("anomaly_rate", "unexplained_rate", "anomaly_count")


def features(row: Dict[str, str]) -> List[float]:
    during = _f(row, "mse_during_construction")
    outside = _f(row, "mse_outside_construction")
    return [
        _f(row, "recall"),
        during,
        outside,
        during / (outside + 1e-9),
        math.log1p(_f(row, "scored_windows")),
        float(_VARIANT_ID.get(row.get("variant") or "", -1)),
    ]


def load_rows(path: Path = COMPARISON_CSV) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _classifier():
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.12,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        verbosity=0,
        random_state=0,
    )


def _fit(rows: List[Dict[str, str]]):
    x = [features(row) for row in rows]
    y = [LEVELS.index(rubric_level(row)) for row in rows]
    if len(set(y)) < 2:
        return None, y
    clf = _classifier()
    clf.fit(x, y)
    return clf, y


def save_full_model(path: Path = MODEL_PATH) -> Dict[str, Any]:
    """Fit on every row and write the booster. Scoring still uses leave-one-sensor-out."""
    rows = load_rows()
    clf, y = _fit(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if clf is None:
        return {"saved": False, "reason": "need at least two risk classes", "n": len(rows)}
    clf.save_model(str(path))
    pred = clf.predict(features_matrix(rows))
    acc = sum(int(a) == int(b) for a, b in zip(pred, y)) / max(1, len(y))
    return {"saved": True, "path": str(path), "n": len(rows), "train_accuracy": acc}


def features_matrix(rows: List[Dict[str, str]]) -> List[List[float]]:
    return [features(row) for row in rows]


def _proba(clf, row: Dict[str, str]) -> Dict[str, float]:
    probs = {name: 0.0 for name in LEVELS}
    if clf is None:
        probs[rubric_level(row)] = 1.0
        return probs
    raw = clf.predict_proba([features(row)])[0]
    classes = list(getattr(clf, "classes_", range(len(raw))))
    for cls, p in zip(classes, raw):
        idx = int(cls)
        if 0 <= idx < len(LEVELS):
            probs[LEVELS[idx]] = float(p)
    return probs


def score_sensor(
    sensor: str,
    variant: str = PREFERRED_VARIANT,
    rows: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Leave-one-sensor-out risk for one channel and one detector variant."""
    table = rows if rows is not None else load_rows()
    sensor_rows = [row for row in table if row.get("sensor") == sensor]
    if not sensor_rows:
        known = sorted({row.get("sensor") or "" for row in table})
        return {
            "sensor": sensor,
            "error": f"No detector row for {sensor}.",
            "known_sensors": known,
            "model": "xgboost",
        }
    chosen = next((row for row in sensor_rows if row.get("variant") == variant), sensor_rows[0])
    train = [row for row in table if row.get("sensor") != sensor]
    clf, _y = _fit(train)
    probs = _proba(clf, chosen)
    level = max(LEVELS, key=lambda name: probs[name])
    return {
        "sensor": sensor,
        "variant": chosen.get("variant"),
        "risk_level": level,
        "probabilities": {k: round(v, 4) for k, v in probs.items()},
        "rubric_level": rubric_level(chosen),
        "anomaly_rate": _f(chosen, "anomaly_rate"),
        "unexplained_rate": _f(chosen, "unexplained_rate"),
        "scoring": "leave_one_sensor_out",
        "model": "xgboost" if clf is not None else "rubric_fallback",
        "n_train_rows": len(train),
    }


def score_all(variant: str = PREFERRED_VARIANT) -> List[Dict[str, Any]]:
    table = load_rows()
    sensors = sorted({row.get("sensor") or "" for row in table if row.get("sensor")})
    scored = [score_sensor(sensor, variant=variant, rows=table) for sensor in sensors]
    order = {"high": 2, "medium": 1, "low": 0}
    scored.sort(key=lambda row: order.get(row.get("risk_level") or "", -1), reverse=True)
    return scored


def loso_accuracy(variant: Optional[str] = None) -> Dict[str, Any]:
    """Accuracy of leave-one-sensor-out predictions against the rubric label."""
    table = load_rows()
    if variant:
        table = [row for row in table if row.get("variant") == variant]
    sensors = sorted({row.get("sensor") or "" for row in table if row.get("sensor")})
    correct = 0
    n = 0
    for sensor in sensors:
        # Score every variant row for this sensor against a model fit without it.
        train = [row for row in load_rows() if row.get("sensor") != sensor]
        clf, _y = _fit(train)
        for row in table:
            if row.get("sensor") != sensor:
                continue
            probs = _proba(clf, row)
            pred = max(LEVELS, key=lambda name: probs[name])
            correct += int(pred == rubric_level(row))
            n += 1
    return {
        "n": n,
        "accuracy": (correct / n) if n else 0.0,
        "variant": variant or "all",
    }
