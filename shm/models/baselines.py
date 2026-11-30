from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


def _cal_slice(scores: np.ndarray, train_n: int, cal_n: int = 0) -> np.ndarray:
    if cal_n and train_n + cal_n <= len(scores):
        return scores[train_n : train_n + cal_n]
    return scores[:train_n]


def _threshold_flags(scores: np.ndarray, train_n: int, k: float = 8.0, cal_n: int = 0) -> np.ndarray:
    cal = _cal_slice(scores, train_n, cal_n)
    mu, sd = float(np.nanmean(cal)), float(np.nanstd(cal) or 1.0)
    return scores > (mu + k * sd)


def zscore(y: np.ndarray, train_n: int, k: float = 8.0) -> np.ndarray:
    mu, sd = float(np.nanmean(y[:train_n])), float(np.nanstd(y[:train_n]) or 1.0)
    return np.abs((y - mu) / sd) > k


def ewma(y: np.ndarray, train_n: int, k: float = 8.0, alpha: float = 0.2, cal_n: int = 0) -> np.ndarray:
    s = np.zeros_like(y, dtype=float)
    s[0] = y[0]
    for i in range(1, len(y)):
        s[i] = alpha * y[i] + (1 - alpha) * s[i - 1]
    resid = np.abs(y - s)
    return _threshold_flags(resid, train_n, k, cal_n)


def cusum(y: np.ndarray, train_n: int, k: float = 8.0, cal_n: int = 0) -> np.ndarray:
    mu, sd = float(np.nanmean(y[:train_n])), float(np.nanstd(y[:train_n]) or 1.0)
    drift = 0.5 * sd
    g_pos = np.zeros_like(y, dtype=float)
    g_neg = np.zeros_like(y, dtype=float)
    for i in range(1, len(y)):
        g_pos[i] = max(0.0, g_pos[i - 1] + (y[i] - mu) - drift)
        g_neg[i] = max(0.0, g_neg[i - 1] - (y[i] - mu) - drift)
    score = np.maximum(g_pos, g_neg)
    return _threshold_flags(score, train_n, k, cal_n)


def stl_residual(y: np.ndarray, train_n: int, k: float = 8.0, period: int = 48, cal_n: int = 0) -> np.ndarray:
    """Daily seasonal residual if possible; else moving-mean residual."""
    try:
        from statsmodels.tsa.seasonal import STL

        res = STL(y, period=max(period, 7), robust=True).fit().resid
        scores = np.abs(np.asarray(res, dtype=float))
    except Exception:
        kernel = np.ones(period) / period
        trend = np.convolve(y, kernel, mode="same")
        scores = np.abs(y - trend)
    return _threshold_flags(scores, train_n, k, cal_n)


def isolation_forest(y: np.ndarray, train_n: int, k: float = 8.0, seed: int = 0, cal_n: int = 0) -> np.ndarray:
    x = y.reshape(-1, 1)
    model = IsolationForest(n_estimators=100, contamination="auto", random_state=seed)
    model.fit(x[:train_n])
    scores = -model.score_samples(x)
    return _threshold_flags(scores, train_n, min(float(k), 3.0), cal_n)


def pca_recon(y: np.ndarray, train_n: int, k: float = 8.0, win: int = 12, cal_n: int = 0) -> np.ndarray:
    if len(y) < win + 2:
        return np.zeros(len(y), dtype=bool)
    rows = np.stack([y[i : i + win] for i in range(len(y) - win + 1)])
    pca = PCA(n_components=min(3, win))
    pca.fit(rows[: max(1, train_n - win + 1)])
    recon = pca.inverse_transform(pca.transform(rows))
    mse = np.mean((rows - recon) ** 2, axis=1)
    scores = np.zeros(len(y))
    scores[win - 1 :] = mse
    scores[: win - 1] = mse[0]
    return _threshold_flags(scores, train_n, k, cal_n)


BASELINES: Dict[str, Callable] = {
    "zscore": zscore,
    "ewma": ewma,
    "cusum": cusum,
    "stl": stl_residual,
    "isolation_forest": isolation_forest,
    "pca": pca_recon,
}


def score_series(name: str, y: np.ndarray, train_n: int, k: float = 8.0, seed: int = 0, cal_n: int = 0) -> np.ndarray:
    fn = BASELINES[name]
    if name == "isolation_forest":
        return fn(y, train_n, k, seed, cal_n)
    if name == "ewma":
        return fn(y, train_n, k, 0.2, cal_n)
    if name == "stl":
        return fn(y, train_n, k, 48, cal_n)
    if name == "pca":
        return fn(y, train_n, k, 12, cal_n)
    if name == "zscore":
        return fn(y, train_n, k)
    return fn(y, train_n, k, cal_n)
