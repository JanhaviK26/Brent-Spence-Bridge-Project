"""Load Grant (2007 dataaaa1) and Ironton (B27 MUX) into a long table."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from shm import REPO_ROOT
from shm.config import load_config, resolve_path

sys.path.insert(0, str(REPO_ROOT / "backend"))
from etl.column_mapping import normalize_logger_dataframe  # noqa: E402

SENTINELS = (-9999, -99999, 7999, -96.2)


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return normalize_logger_dataframe(df)


def _timestamp_col(df: pd.DataFrame) -> str:
    for name in ("TIMESTAMP", "Timestamp", "timestamp"):
        if name in df.columns:
            return name
    raise ValueError("No TIMESTAMP column")


def load_site(site: str, cfg: Optional[dict] = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    spec = cfg["datasets"][site]
    path = resolve_path(cfg, spec["path"])
    if not path.exists():
        raise FileNotFoundError(path)
    df = _read_csv(path)
    ts = _timestamp_col(df)
    df[ts] = pd.to_datetime(df[ts], errors="coerce", format="mixed")
    df = df.dropna(subset=[ts]).sort_values(ts)
    df["site"] = site
    return df


def melt_to_long(wide: pd.DataFrame) -> pd.DataFrame:
    ts = _timestamp_col(wide)
    strain_cols = [c for c in wide.columns if str(c).startswith("Strain(")]
    rows = []
    for col in strain_cols:
        n = str(col).split("(")[1].rstrip(")")
        temp_col = f"TT({n})"
        part = pd.DataFrame({
            "timestamp": wide[ts],
            "site": wide["site"],
            "sensor": col,
            "strain": pd.to_numeric(wide[col], errors="coerce"),
            "temperature": (
                pd.to_numeric(wide[temp_col], errors="coerce")
                if temp_col in wide.columns
                else float("nan")
            ),
        })
        rows.append(part)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "site", "sensor", "strain", "temperature"])
    long = pd.concat(rows, ignore_index=True)
    for bad in SENTINELS:
        long.loc[long["strain"] == bad, "strain"] = pd.NA
        long.loc[long["temperature"] == bad, "temperature"] = pd.NA
    return long.dropna(subset=["strain"])


def load_standard(site: Optional[str] = None, cfg: Optional[dict] = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    sites = [site] if site else list(cfg["datasets"])
    frames = [melt_to_long(load_site(s, cfg)) for s in sites]
    return pd.concat(frames, ignore_index=True) if frames else melt_to_long(pd.DataFrame())


def load_sensor_series(
    site: str,
    sensor: str,
    cfg: Optional[dict] = None,
) -> pd.DataFrame:
    long = load_standard(site, cfg)
    out = long[long["sensor"] == sensor].sort_values("timestamp").reset_index(drop=True)
    return out
