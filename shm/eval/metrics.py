from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

Event = Tuple[pd.Timestamp, pd.Timestamp, float]


def _merge_flags(timestamps: Sequence, flags: np.ndarray) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    out = []
    start = None
    prev = None
    for ts, f in zip(timestamps, flags):
        ts = pd.Timestamp(ts)
        if f:
            if start is None:
                start = ts
            prev = ts
        elif start is not None:
            out.append((start, prev))
            start = None
            prev = None
    if start is not None:
        out.append((start, prev))
    return out


def _overlap(a0, a1, b0, b1) -> bool:
    return a0 <= b1 and b0 <= a1


def score_detections(
    timestamps,
    flags: np.ndarray,
    events: List[Event],
    by_amplitude: bool = True,
) -> Dict[str, float]:
    flags = np.asarray(flags, dtype=bool)
    pred = _merge_flags(timestamps, flags)
    tp = 0
    delays = []
    matched_pred = set()
    for e0, e1, _amp in events:
        hit = False
        for i, (p0, p1) in enumerate(pred):
            if _overlap(e0, e1, p0, p1):
                hit = True
                matched_pred.add(i)
                delay_h = max(0.0, (p0 - e0).total_seconds() / 3600.0)
                delays.append(delay_h)
                break
        tp += int(hit)
    fp = len(pred) - len(matched_pred)
    fn = len(events) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    ts = pd.to_datetime(pd.Series(list(timestamps)))
    span_days = max((ts.max() - ts.min()).total_seconds() / 86400.0, 1.0)
    months = span_days / 30.437
    fa_month = fp / months if months else float(fp)
    result = {
        "event_f1": f1,
        "precision": prec,
        "recall": rec,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "mean_detection_delay_h": float(np.mean(delays)) if delays else float("nan"),
        "false_alarms_per_month": fa_month,
        "n_pred_events": float(len(pred)),
    }
    if by_amplitude:
        by_amp = {}
        for amp in sorted({e[2] for e in events}):
            sub = [e for e in events if e[2] == amp]
            s = score_detections(timestamps, flags, sub, by_amplitude=False)
            by_amp[str(amp)] = s["event_f1"]
        result["f1_by_amplitude"] = by_amp
    return result
