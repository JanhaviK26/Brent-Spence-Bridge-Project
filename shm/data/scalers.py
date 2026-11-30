from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def train_mask(n: int, fraction: float = 0.7) -> np.ndarray:
    cut = max(1, int(n * fraction))
    mask = np.zeros(n, dtype=bool)
    mask[:cut] = True
    return mask


def fit_scalers(df: pd.DataFrame, train_mask_s: pd.Series, column: str = "strain") -> Dict[str, StandardScaler]:
    scalers: Dict[str, StandardScaler] = {}
    for sensor, part in df.groupby("sensor"):
        y = part.loc[train_mask_s.reindex(part.index).fillna(False), column].dropna()
        sc = StandardScaler()
        if len(y) == 0:
            sc.mean_ = np.array([0.0])
            sc.scale_ = np.array([1.0])
        else:
            sc.fit(y.to_numpy().reshape(-1, 1))
        scalers[str(sensor)] = sc
    return scalers


def transform_strain(
    df: pd.DataFrame,
    scalers: Dict[str, StandardScaler],
    column: str = "strain",
    out_col: str = "strain_scaled",
) -> pd.DataFrame:
    out = df.copy()
    out[out_col] = np.nan
    for sensor, part in out.groupby("sensor"):
        sc = scalers.get(str(sensor))
        if sc is None:
            continue
        vals = part[column].to_numpy(dtype=float).reshape(-1, 1)
        out.loc[part.index, out_col] = sc.transform(vals).ravel()
    return out
