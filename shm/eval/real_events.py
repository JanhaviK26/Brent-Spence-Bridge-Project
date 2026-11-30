from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from shm.config import load_config, resolve_path


def construction_intervals(cfg=None) -> List[Tuple[pd.Timestamp, pd.Timestamp, str]]:
    cfg = cfg or load_config()
    path = resolve_path(cfg, cfg["construction_log"])
    if not path.exists():
        return []
    log = pd.read_csv(path)
    out = []
    for _, row in log.iterrows():
        a = pd.Timestamp(row["date_start"])
        b = pd.Timestamp(row["date_end"])
        out.append((a, b, str(row.get("event", ""))))
    return out


def flags_vs_log(timestamps, flags, intervals) -> dict:
    flags = list(flags)
    ts = list(pd.to_datetime(pd.Series(list(timestamps))))
    hits = 0
    for a, b, _name in intervals:
        covered = False
        for t, f in zip(ts, flags):
            if f and a <= t <= b:
                covered = True
                break
        hits += int(covered)
    return {
        "construction_events": len(intervals),
        "construction_events_detected": hits,
        "construction_recall": hits / len(intervals) if intervals else 0.0,
    }


def grant_strain5_note(cfg=None) -> str:
    cfg = cfg or load_config()
    return (
        f"Grant real-event channel is {cfg.get('grant_real_event_sensor', 'Strain(5)')}. "
        "Score the same metrics on that series without synthetic injection."
    )
