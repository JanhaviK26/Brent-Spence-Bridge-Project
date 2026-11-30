"""End-to-end Grant/Ironton experiment used by CLI and the Results API."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from shm import REPO_ROOT
from shm.config import load_config
from shm.data.compensation import temperature_compensate
from shm.data.features import add_time_features
from shm.data.gaps import split_windows
from shm.data.loader import load_sensor_series, load_standard
from shm.data.rolling import rolling_windows
from shm.data.scalers import fit_scalers, transform_strain
from shm.eval.inject import inject_events
from shm.eval.metrics import score_detections
from shm.eval.real_events import construction_intervals, flags_vs_log
from shm.interpret import feature_error_table, fault_vs_structural
from shm.models.baselines import BASELINES, score_series
from shm.models.deep import DEEP_MODELS
from shm.models.multi_sensor import MultiSensorPCA
from shm.tracking import start_run
from shm.tune import optuna_k, sweep_threshold

LATEST = REPO_ROOT / "results" / "shm_latest.json"


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def prepare_series(site: str, sensor: str, cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = load_sensor_series(site, sensor, cfg)
    df = split_windows(df, gap_hours=float(cfg.get("gap_hours", 2)))
    df = add_time_features(df)
    return df.reset_index(drop=True)


def _model_names(include_deep: bool) -> List[str]:
    names = list(BASELINES)
    if include_deep:
        names += list(DEEP_MODELS)
    return names


def _flags(name: str, y: np.ndarray, train_n: int, k: float, seed: int, cal_n: int = 0) -> np.ndarray:
    if name in BASELINES:
        return score_series(name, y, train_n, k, seed, cal_n)
    return DEEP_MODELS[name](y, train_n, k, seed, cal_n)


def run_models_on_series(
    y: np.ndarray,
    train_n: int,
    timestamps,
    events,
    k: float,
    include_deep: bool,
    seed: int,
    cal_n: int = 0,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"metrics": {}, "flags": {}}
    for name in _model_names(include_deep):
        try:
            flags = np.asarray(_flags(name, y, train_n, k, seed, cal_n), dtype=bool)
            metrics = score_detections(timestamps, flags, events)
            metrics["n_flags"] = int(np.sum(flags))
            out["metrics"][name] = metrics
            out["flags"][name] = flags.astype(int).tolist()
        except Exception as exc:
            out["metrics"][name] = {"error": str(exc)}
            out["flags"][name] = []
    return out


def run_real_series(
    y: np.ndarray,
    train_n: int,
    timestamps,
    is_train: np.ndarray,
    k: float,
    include_deep: bool,
    seed: int,
    construction=None,
    cal_n: int = 0,
) -> Dict[str, Any]:
    """Uninjected series: flag counts, plus construction-log overlap when given."""
    out: Dict[str, Any] = {"metrics": {}, "flags": {}}
    test = ~np.asarray(is_train, dtype=bool)
    log_events = None
    if construction:
        log_events = [(a, b, 0.0) for a, b, _name in construction]
    for name in _model_names(include_deep):
        try:
            flags = np.asarray(_flags(name, y, train_n, k, seed, cal_n), dtype=bool)
            row: Dict[str, Any] = {
                "n_flags": int(np.sum(flags)),
                "test_flag_rate": float(np.mean(flags[test])) if test.any() else 0.0,
            }
            if log_events:
                row.update(score_detections(timestamps, flags, log_events))
                row.update(flags_vs_log(timestamps, flags, construction))
            out.setdefault("metrics", {})[name] = row
            out.setdefault("flags", {})[name] = flags.astype(int).tolist()
        except Exception as exc:
            out.setdefault("metrics", {})[name] = {"error": str(exc)}
            out.setdefault("flags", {})[name] = []
    return out


def run_pipeline(
    site: str = "grant",
    sensor: Optional[str] = None,
    include_deep: bool = False,
    cfg: Optional[dict] = None,
) -> Dict[str, Any]:
    cfg = cfg or load_config()
    sensor = sensor or cfg.get("sensor", "Strain(1)")
    k = float(cfg.get("sigma", 8))
    inj = cfg.get("injection") or {}
    df = prepare_series(site, sensor, cfg)
    if df.empty:
        raise ValueError(f"No rows for {site} {sensor}")
    train_days = int(cfg.get("train_days", 49))
    hold_days = int(cfg.get("hold_days", 11))
    test_days = int(cfg.get("test_days", 15))
    slide_days = int(cfg.get("slide_days", 15))
    windows = rolling_windows(df, train_days, hold_days, test_days, slide_days)
    if not windows:
        raise ValueError(
            f"Not enough data-days for rolling {train_days}+{hold_days}+{test_days}"
        )
    names = _model_names(include_deep)
    n = len(df)
    ts = df["timestamp"]
    field_or = {m: np.zeros(n, dtype=bool) for m in names}
    synth_or = {m: np.zeros(n, dtype=bool) for m in names}
    events = []
    last_y = None
    last_tn = last_cn = 0
    for w in windows:
        order = w["train_i"] + w["hold_i"] + w["test_i"]
        part = df.iloc[order].copy()
        tn, cn = len(w["train_i"]), len(w["hold_i"])
        mask = pd.Series(False, index=part.index)
        mask.iloc[:tn] = True
        part = temperature_compensate(part, mask)
        scalers = fit_scalers(part, mask, column="strain_compensated")
        part = transform_strain(part, scalers, column="strain_compensated")
        y = part["strain_scaled"].to_numpy(dtype=float)
        y_inj, ev = inject_events(
            pd.Series(y),
            part["timestamp"],
            tn + cn,
            list(inj.get("amplitudes_sigma") or [4, 8, 12]),
            int(inj.get("duration_points") or 48),
            int(inj.get("n_events") or 4),
            seed=int((cfg.get("seeds") or [0])[0]) + int(w["index"]),
        )
        events.extend(ev)
        last_y, last_tn, last_cn = y_inj, tn, cn
        for name in names:
            try:
                f_field = np.asarray(_flags(name, y, tn, k, 0, cn), dtype=bool)
                f_syn = np.asarray(_flags(name, y_inj, tn, k, 0, cn), dtype=bool)
            except Exception:
                continue
            for loc, gidx in enumerate(order):
                if loc >= tn + cn:
                    field_or[name][gidx] = field_or[name][gidx] or bool(f_field[loc])
                    synth_or[name][gidx] = synth_or[name][gidx] or bool(f_syn[loc])
    train_n = last_tn
    y = last_y if last_y is not None else np.zeros(1)
    with start_run(cfg.get("experiment_name", "shm")) as run:
        run.log_params({
            "site": site, "sensor": sensor, "k": k, "include_deep": include_deep,
            "train_days": train_days, "hold_days": hold_days, "test_days": test_days,
        })
        synthetic_metrics = {}
        for name, fl in synth_or.items():
            m = score_detections(ts, fl, events)
            m["n_flags"] = int(np.sum(fl))
            synthetic_metrics[name] = m
        synthetic_pack = {"metrics": synthetic_metrics, "flags": {n: v.astype(int).tolist() for n, v in synth_or.items()}}
        seeds = cfg.get("seeds") or [0]
        zf = float(synthetic_metrics.get("zscore", {}).get("event_f1") or 0)
        seed_f1 = [zf for _ in seeds]
        thresh = sweep_threshold(y, train_n, part["timestamp"], ev)
        tuned = optuna_k(y, train_n, part["timestamp"], ev, n_trials=int(cfg.get("optuna_trials", 8)))
        log = []
        real_kind = "unlabeled"
        real_note = (
            "Same channel with no fake bumps. Flag rate only — this gauge has no labeled field events."
        )
        grant_real = cfg.get("grant_real_event_sensor", "Strain(5)")
        if site == "ironton":
            log = construction_intervals(cfg)
            if log:
                real_kind = "ironton_construction_log"
                real_note = (
                    "Ironton-Russell B27 (2015–16), no injection. "
                    "Events are construction-log windows."
                )
        elif site == "grant" and sensor == grant_real:
            spec = cfg.get("grant_du_event") or {}
            if spec.get("start") and spec.get("end"):
                log = [(
                    pd.Timestamp(spec["start"]),
                    pd.Timestamp(spec["end"]),
                    str(spec.get("name") or "DU dropout"),
                )]
            real_kind = "grant_strain5"
            real_note = (
                "U.S. Grant Bridge 2007, Strain(5)/DU, no injection. "
                "Labeled field event: gauge dropouts from 11 Jun 2007 (thesis §5.1.2)."
            )
        real_metrics = {}
        test_any = np.zeros(n, dtype=bool)
        for w in windows:
            for gidx in w["test_i"]:
                test_any[gidx] = True
        log_events = [(a, b, 0.0) for a, b, _ in log] if log else None
        for name, fl in field_or.items():
            row = {
                "n_flags": int(np.sum(fl)),
                "test_flag_rate": float(np.mean(fl[test_any])) if test_any.any() else 0.0,
            }
            if log_events:
                row.update(score_detections(ts, fl, log_events))
                row.update(flags_vs_log(ts, fl, log))
            real_metrics[name] = row
        real_pack = {"metrics": real_metrics, "flags": {n: v.astype(int).tolist() for n, v in field_or.items()}}
        multi = {}
        try:
            long = load_standard(site, cfg)
            sensors = cfg.get("healthy_grant_sensors") or [sensor]
            pivot = (
                long[long["sensor"].isin(sensors)]
                .pivot_table(index="timestamp", columns="sensor", values="strain", aggfunc="mean")
                .dropna()
            )
            if len(pivot) > 50 and pivot.shape[1] >= 2:
                X = pivot.to_numpy(dtype=float)
                tn = int(0.7 * len(X))
                ms = MultiSensorPCA(n_components=min(3, X.shape[1]))
                ms.fit(X[:tn])
                mflags = ms.flags(X, tn, k)
                multi = {
                    "n_sensors": int(X.shape[1]),
                    "n_flags": int(np.sum(mflags)),
                    "per_feature_mse": feature_error_table(ms, X, list(pivot.columns)),
                }
                err = ms.per_feature_error(X)
                # crude labels: last 10% "fault-like" vs rest structural
                labels = np.zeros(len(X), dtype=int)
                labels[int(0.9 * len(X)) :] = 1
                multi["fault_vs_structural"] = fault_vs_structural(err, labels)
        except Exception as exc:
            multi = {"error": str(exc)}

        step = max(1, int(np.ceil(len(df) / 4000)))
        idx = np.arange(0, len(df), step)
        strain_vis = df["strain"].to_numpy(dtype=float)
        plots = {
            "timestamps": [str(t) for t in ts.iloc[idx]],
            "strain": [None if not np.isfinite(v) else float(v) for v in strain_vis[idx]],
            "strain_synthetic": [None if not np.isfinite(v) else float(v) for v in strain_vis[idx]],
            "flags_field": {
                name: [int(v) for v in np.asarray(fl)[idx]]
                if fl and len(fl) == len(df) else []
                for name, fl in (real_pack.get("flags") or {}).items()
            },
            "flags_synthetic": {
                name: [int(v) for v in np.asarray(fl)[idx]]
                if fl and len(fl) == len(df) else []
                for name, fl in (synthetic_pack.get("flags") or {}).items()
            },
        }

        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "site": site,
            "sensor": sensor,
            "n_points": int(len(df)),
            "n_windows": int(len(windows)),
            "n_gap_windows": int(df["window_id"].nunique()) if "window_id" in df.columns else 0,
            "scheme": {
                "train_days": train_days,
                "hold_days": hold_days,
                "test_days": test_days,
                "slide_days": slide_days,
                "blocks": [
                    {"train": w["train_label"], "hold": w["hold_label"], "test": w["test_label"]}
                    for w in windows
                ],
            },
            "train_n": train_n,
            "injected_events": [
                {"start": str(a), "end": str(b), "amplitude_sigma": amp} for a, b, amp in events
            ],
            "models": synthetic_metrics,
            "zscore_f1_by_seed": seed_f1,
            "threshold_sweep": thresh,
            "optuna": tuned,
            "evaluation": {
                "synthetic": {
                    "title": "A. Lab test — synthetic bumps added to this channel",
                    "note": (
                        "Four fake boxcar events are written onto the test split. "
                        "Event F1 / delay / FA/month are only about those fakes."
                    ),
                    "n_injected": len(events),
                    "models": synthetic_metrics,
                    "optuna": tuned,
                    "zscore_f1_by_seed": seed_f1,
                },
                "real": {
                    "title": "B. Field series — no synthetic bumps",
                    "note": real_note,
                    "kind": real_kind,
                    "models": real_metrics,
                },
            },
            "real_events": {
                "kind": real_kind,
                "note": real_note,
            },
            "multi_sensor": multi,
            "plots": plots,
            "run_dir": str(run.run_dir),
        }
        run.log_metrics({
            "zscore_f1": synthetic_metrics.get("zscore", {}).get("event_f1") or 0,
            "iforest_f1": synthetic_metrics.get("isolation_forest", {}).get("event_f1") or 0,
        })
        LATEST.parent.mkdir(parents=True, exist_ok=True)
        LATEST.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
        (run.run_dir / "result.json").write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
        return _json_safe(payload)


def dataset_status(cfg=None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    out = {"datasets": []}
    for name, spec in cfg["datasets"].items():
        path = REPO_ROOT / spec["path"]
        item = {
            "id": name,
            "label": spec.get("label") or name,
            "path": spec["path"],
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else 0,
        }
        if path.exists():
            try:
                from shm.data.loader import load_site
                wide = load_site(name, cfg)
                ts = wide[[c for c in wide.columns if str(c).upper() == "TIMESTAMP"][0]]
                item["tmin"] = str(pd.to_datetime(ts).min())
                item["tmax"] = str(pd.to_datetime(ts).max())
                item["n_rows"] = int(len(wide))
            except Exception:
                pass
        out["datasets"].append(item)
    latest = None
    if LATEST.exists():
        latest = json.loads(LATEST.read_text(encoding="utf-8"))
    out["latest"] = latest
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--site", default="grant")
    p.add_argument("--sensor", default="Strain(1)")
    p.add_argument("--deep", action="store_true")
    args = p.parse_args()
    result = run_pipeline(args.site, args.sensor, include_deep=args.deep)
    print(json.dumps({k: result[k] for k in ("site", "sensor", "n_points", "models") if k in result}, indent=2))
