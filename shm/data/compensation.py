from __future__ import annotations

import numpy as np
import pandas as pd


def temperature_compensate(
    df: pd.DataFrame,
    train_mask: pd.Series,
) -> pd.DataFrame:
    """OLS residual strain ~ a + b * temperature, coefficients from training rows only."""
    out = df.copy()
    out["strain_raw"] = out["strain"]
    out["strain_compensated"] = out["strain"]
    if "temperature" not in out.columns:
        return out
    train = out.loc[train_mask, ["strain", "temperature"]].dropna()
    if len(train) < 8:
        return out
    x = train["temperature"].to_numpy(dtype=float)
    y = train["strain"].to_numpy(dtype=float)
    A = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    temp = pd.to_numeric(out["temperature"], errors="coerce")
    pred = coef[0] + coef[1] * temp
    out["strain_compensated"] = out["strain"] - pred
    out.loc[temp.isna(), "strain_compensated"] = out.loc[temp.isna(), "strain"]
    return out
