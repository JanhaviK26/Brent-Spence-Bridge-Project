from __future__ import annotations

import pandas as pd


def split_windows(df: pd.DataFrame, gap_hours: float = 2.0) -> pd.DataFrame:
    """Assign window_id; a new window starts after a gap longer than gap_hours."""
    if df.empty:
        out = df.copy()
        out["window_id"] = []
        return out
    out = df.sort_values("timestamp").copy()
    delta = out["timestamp"].diff()
    new_win = delta > pd.Timedelta(hours=gap_hours)
    out["window_id"] = new_win.fillna(False).astype(int).cumsum()
    return out
