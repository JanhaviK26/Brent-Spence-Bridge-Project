from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


Event = Tuple[pd.Timestamp, pd.Timestamp, float]


def inject_events(
    series: pd.Series,
    timestamps: pd.Series,
    train_end: int,
    amplitudes_sigma: List[float],
    duration_points: int = 48,
    n_events: int = 4,
    seed: int = 0,
) -> Tuple[np.ndarray, List[Event]]:
    """Add boxcar bumps on the test region only. Amplitude is in train σ."""
    rng = np.random.default_rng(seed)
    y = series.to_numpy(dtype=float).copy()
    train = y[:train_end]
    sigma = float(np.nanstd(train)) or 1.0
    n = len(y)
    start_lo = min(n - duration_points - 1, train_end + 8)
    start_hi = max(start_lo + 1, n - duration_points - 1)
    events: List[Event] = []
    used = []
    for i in range(n_events):
        amp = amplitudes_sigma[i % len(amplitudes_sigma)]
        if start_hi <= start_lo:
            break
        s = int(rng.integers(start_lo, start_hi))
        if any(abs(s - u) < duration_points for u in used):
            continue
        used.append(s)
        e = min(n, s + duration_points)
        y[s:e] += amp * sigma
        events.append((timestamps.iloc[s], timestamps.iloc[e - 1], float(amp)))
    return y, events
