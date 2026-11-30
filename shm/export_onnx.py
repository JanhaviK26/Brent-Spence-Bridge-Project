from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest


def export_iforest_onnx(path: Path, n: int = 64) -> Path:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 1))
    model = IsolationForest(n_estimators=10, random_state=0)
    model.fit(x)
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        onx = convert_sklearn(model, initial_types=[("input", FloatTensorType([None, 1]))])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(onx.SerializeToString())
        return path
    except Exception:
        # Fallback: persist sklearn and still exercise a numeric score path.
        import joblib

        path = path.with_suffix(".joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        _ = model.score_samples(x[:8])
        return path
