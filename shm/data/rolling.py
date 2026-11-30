"""Walk-forward windows: 49 data-days train, 11 hold-out, 15 test, slide 15."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd


def active_days(timestamps: pd.Series) -> List[pd.Timestamp]:
    days = pd.to_datetime(timestamps).dt.normalize().drop_duplicates()
    return list(days.sort_values())


def rolling_windows(
    df: pd.DataFrame,
    train_days: int = 49,
    hold_days: int = 11,
    test_days: int = 15,
    slide_days: int = 15,
) -> List[Dict]:
    """Row slices for each walk-forward block (data-present days, not calendar span)."""
    ts = pd.to_datetime(df["timestamp"])
    day = ts.dt.normalize()
    days = active_days(ts)
    block = int(train_days) + int(hold_days) + int(test_days)
    step = int(slide_days) if slide_days else int(test_days)
    out: List[Dict] = []
    start = 0
    idx = 0
    while start + block <= len(days):
        train_set = set(days[start : start + train_days])
        hold_set = set(days[start + train_days : start + train_days + hold_days])
        test_set = set(
            days[start + train_days + hold_days : start + train_days + hold_days + test_days]
        )
        train_i = [i for i, d in enumerate(day) if d in train_set]
        hold_i = [i for i, d in enumerate(day) if d in hold_set]
        test_i = [i for i, d in enumerate(day) if d in test_set]
        if train_i and hold_i and test_i:
            out.append({
                "index": idx,
                "train_i": train_i,
                "hold_i": hold_i,
                "test_i": test_i,
                "train_label": f"{days[start].date()} → {days[start + train_days - 1].date()}",
                "hold_label": (
                    f"{days[start + train_days].date()} → "
                    f"{days[start + train_days + hold_days - 1].date()}"
                ),
                "test_label": (
                    f"{days[start + train_days + hold_days].date()} → "
                    f"{days[start + train_days + hold_days + test_days - 1].date()}"
                ),
            })
            idx += 1
        start += step
    return out
