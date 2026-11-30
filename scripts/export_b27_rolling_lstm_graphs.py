#!/usr/bin/env python3
"""Save B27 rolling LSTM graphs for Strain(1)–Strain(16), 2mo+15d.

Matches the LSTM plots on the B27 Rolling page: original strain, reconstruction
per sequence length (6/12/25/35/48), and test-window anomalies (red ×).

Reuses the newest complete job JSON under results/b27_jobs/ when it has LSTM
reconstruction; otherwise runs walk-forward for that sensor (no zeroed train).

Output:
  results/<out-name>/2mo_15d/StrainN/
    lstm_seq{6,12,25,35,48}_strain_recon.png
    lstm_all_seq_overlay.png
    lstm_mse_concat_seq{N}.png
  results/<out-name>/2mo_15d/manifest.json

Use --retrain --out-name b27_lstm_graphs_48 to regenerate after changing LSTM hidden_dim.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_BACKEND = os.path.join(_REPO, "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from analysis.b27_regime_rolling_service import (  # noqa: E402
    ANOMALY_EVENT_MERGE_DAYS,
    LSTM_COMPARE_SEQUENCE_LENGTHS,
    run_b27_regime_rolling,
)
from model.lstm_autoencoder import StrainLSTMAutoencoder  # noqa: E402

SCHEME = "2mo_15d"
SOURCE = "b27"
SENSOR_COUNT = 16
SEQS = list(LSTM_COMPARE_SEQUENCE_LENGTHS)
LSTM_SEQ_COLORS = {
    6: "#ff7f0e",
    12: "#9467bd",
    25: "#17becf",
    35: "#8c564b",
    48: "#d62728",
}
ORIGINAL_COLOR = "#2ca02c"
ANOMALY_COLOR = "#d62728"


def _jobs_dir() -> str:
    return os.path.join(_REPO, "results", "b27_jobs")


def _out_root(folder_name: str) -> str:
    path = os.path.join(_REPO, "results", folder_name, SCHEME)
    os.makedirs(path, exist_ok=True)
    return path


def _plotly_layout(title: str, yaxis_title: str, height: int = 400) -> dict:
    """Match B27RegimeRolling.js Plot layout."""
    return dict(
        title=dict(text=title, font=dict(size=13)),
        xaxis=dict(title="Timestamp"),
        yaxis=dict(title=yaxis_title),
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.14),
        margin=dict(l=60, r=24, t=90, b=50),
        template="plotly",
        paper_bgcolor="white",
        plot_bgcolor="white",
    )


def _save_plotly(fig: go.Figure, png_path: str) -> None:
    html_path = os.path.splitext(png_path)[0] + ".html"
    fig.write_html(html_path, include_plotlyjs="cdn", full_html=True)
    fig.write_image(png_path, width=1200, height=440, scale=2)
    if not os.path.isfile(png_path) or os.path.getsize(png_path) < 100:
        raise RuntimeError(f"PNG was not written: {png_path}")


def _plot_seq(
    sensor_name: str,
    label: str,
    timestamps: List[Any],
    strain: List[Any],
    recon_ts: List[Any],
    recon: List[Any],
    anomaly_ts: List[Any],
    anomaly_y: List[Any],
    seq: int,
    n_anom: int,
    out_path: str,
) -> None:
    traces = [
        go.Scatter(
            x=timestamps,
            y=strain,
            mode="lines",
            name=f"{sensor_name} — original strain",
            line=dict(color=ORIGINAL_COLOR, width=1.5),
        )
    ]
    if recon:
        traces.append(
            go.Scatter(
                x=recon_ts or timestamps,
                y=recon,
                mode="lines",
                name=f"LSTM recon seq={seq}",
                line=dict(color=LSTM_SEQ_COLORS.get(seq, "#9467bd"), width=1.5, dash="dot"),
            )
        )
    if anomaly_ts:
        traces.append(
            go.Scatter(
                x=anomaly_ts,
                y=anomaly_y,
                mode="markers",
                name=f"LSTM seq={seq} anomaly",
                marker=dict(color=ANOMALY_COLOR, size=9, symbol="x"),
            )
        )
    fig = go.Figure(data=traces)
    fig.update_layout(
        **_plotly_layout(
            f"{sensor_name} — LSTM seq={seq} ({label})",
            "Strain",
            height=400,
        )
    )
    _save_plotly(fig, out_path)


def _plot_overlay(
    sensor_name: str,
    label: str,
    timestamps: List[Any],
    strain: List[Any],
    by_seq: Dict[str, Dict[str, Any]],
    out_path: str,
) -> None:
    traces = [
        go.Scatter(
            x=timestamps,
            y=strain,
            mode="lines",
            name=f"{sensor_name} — original strain",
            line=dict(color=ORIGINAL_COLOR, width=1.5),
        )
    ]
    for seq in SEQS:
        block = by_seq.get(str(seq)) or {}
        recon = block.get("reconstructed_strain") or []
        if not recon:
            continue
        traces.append(
            go.Scatter(
                x=block.get("timestamps") or timestamps,
                y=recon,
                mode="lines",
                name=f"LSTM recon seq={seq}",
                line=dict(color=LSTM_SEQ_COLORS.get(seq, "#9467bd"), width=1.5, dash="dot"),
            )
        )
    fig = go.Figure(data=traces)
    fig.update_layout(
        **_plotly_layout(
            f"{sensor_name} — {label}",
            "Strain",
            height=440,
        )
    )
    _save_plotly(fig, out_path)


def _plot_mse_concat(
    sensor_name: str,
    seq: int,
    windows: List[Dict[str, Any]],
    out_path: str,
) -> None:
    xs: List[Any] = []
    ys: List[Any] = []
    thr_y: List[Any] = []
    for window in windows or []:
        key = str(seq)
        block = (window.get("models") or {}).get("lstm_by_seq", {}).get(key)
        if seq == 12 and not block:
            block = (window.get("models") or {}).get("lstm")
        if not block:
            continue
        scores = block.get("mse_scores") or []
        stamps = block.get("timestamps") or []
        thr = block.get("threshold")
        if thr is None:
            thr = block.get("initial_threshold")
        if not scores or not stamps:
            continue
        xs.extend(stamps[: len(scores)])
        ys.extend(scores[: len(stamps)])
        thr_y.extend([thr] * min(len(scores), len(stamps)))
    if not xs:
        return
    color = LSTM_SEQ_COLORS.get(seq, "#9467bd")
    traces = [
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name=f"LSTM seq={seq} MSE",
            line=dict(color=color, width=1.5),
        )
    ]
    if any(v is not None for v in thr_y):
        traces.append(
            go.Scatter(
                x=xs,
                y=thr_y,
                mode="lines",
                name=f"LSTM seq={seq} threshold",
                line=dict(color=color, width=2, dash="dash"),
            )
        )
    fig = go.Figure(data=traces)
    fig.update_layout(
        **_plotly_layout(
            f"{sensor_name} — LSTM seq={seq} test MSE",
            "MSE",
            height=400,
        )
    )
    _save_plotly(fig, out_path)


def _scheme_label(sensor_data: Dict[str, Any]) -> str:
    months = sensor_data.get("train_months") or 2
    initial_days = sensor_data.get("initial_train_data_days") or (months * 30)
    test_days = sensor_data.get("test_days") or 15
    return f"{months}-month train scheme ({initial_days} data-days train + {test_days} test)"


def _latest_complete_job(sensor: str) -> Optional[Dict[str, Any]]:
    newest: Optional[Tuple[str, Dict[str, Any]]] = None
    for path in glob.glob(os.path.join(_jobs_dir(), "*.json")):
        try:
            with open(path, encoding="utf-8") as handle:
                job = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("status") != "complete":
            continue
        if job.get("sensor") != sensor:
            continue
        if job.get("window_scheme") != SCHEME:
            continue
        if job.get("source") not in (None, SOURCE):
            continue
        if job.get("include_zeroed"):
            continue
        result = job.get("result") or {}
        sensors = result.get("sensors") or []
        if not sensors:
            continue
        timeline = sensors[0].get("full_timeline") or {}
        by_seq = timeline.get("reconstructed_strain_lstm_by_seq") or {}
        if not by_seq.get("12", {}).get("reconstructed_strain") and not timeline.get(
            "reconstructed_strain_lstm"
        ):
            continue
        finished = str(job.get("finished") or job.get("created") or "")
        if newest is None or finished > newest[0]:
            newest = (finished, job)
    return None if newest is None else newest[1]


def _sensor_payload(job_or_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "result" in job_or_result and isinstance(job_or_result.get("result"), dict):
        sensors = (job_or_result["result"].get("sensors") or [])
    else:
        sensors = job_or_result.get("sensors") or []
    if not sensors:
        return None
    sensor_data = sensors[0]
    if sensor_data.get("status") not in (None, "ok"):
        return None
    from analysis.b27_regime_rolling_service import annotate_rolling_event_counts
    annotate_rolling_event_counts(sensor_data)
    return sensor_data


def _anomaly_xy(
    timestamps: List[Any],
    strain: List[Any],
    points: List[Dict[str, Any]],
) -> Tuple[List[Any], List[Any]]:
    """One red × per 5-day event, at the peak-MSE detection in that cluster."""
    flagged = [p for p in (points or []) if p.get("flag") and p.get("timestamp")]
    if not flagged:
        return [], []
    parsed: List[Tuple[Any, Any, float]] = []
    for point in flagged:
        ts = pd.to_datetime(point.get("timestamp"), errors="coerce")
        if pd.isna(ts):
            continue
        mse = point.get("mse")
        parsed.append((ts, point.get("timestamp"), float(mse) if mse is not None else 0.0))
    parsed.sort(key=lambda row: row[0])
    if not parsed:
        return [], []
    gap = pd.Timedelta(days=float(ANOMALY_EVENT_MERGE_DAYS))
    clusters: List[List[Tuple[Any, Any, float]]] = []
    current = [parsed[0]]
    for row in parsed[1:]:
        if row[0] - current[-1][0] <= gap:
            current.append(row)
        else:
            clusters.append(current)
            current = [row]
    clusters.append(current)
    index = {str(t): i for i, t in enumerate(timestamps or [])}
    xs: List[Any] = []
    ys: List[Any] = []
    for cluster in clusters:
        peak = max(cluster, key=lambda row: row[2])
        ts_key = str(peak[1])
        i = index.get(ts_key)
        if i is None or i >= len(strain):
            continue
        y = strain[i]
        if y is None:
            continue
        xs.append(peak[1])
        ys.append(y)
    return xs, ys


def _export_sensor(sensor_data: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    name = sensor_data.get("sensor") or "Strain"
    label = _scheme_label(sensor_data)
    timeline = sensor_data.get("full_timeline") or {}
    timestamps = timeline.get("timestamps") or []
    strain = timeline.get("strain_raw") or []
    by_seq = timeline.get("reconstructed_strain_lstm_by_seq") or {}
    counts = sensor_data.get("lstm_anomaly_count_by_seq") or {}
    files: List[str] = []

    if timestamps and strain:
        _plot_overlay(
            name,
            label,
            timestamps,
            strain,
            by_seq,
            os.path.join(out_dir, "lstm_all_seq_overlay.png"),
        )
        files.append("lstm_all_seq_overlay.png")
        if os.path.isfile(os.path.join(out_dir, "lstm_all_seq_overlay.html")):
            files.append("lstm_all_seq_overlay.html")

    for seq in SEQS:
        key = str(seq)
        block = by_seq.get(key) or {}
        recon = block.get("reconstructed_strain")
        recon_ts = block.get("timestamps")
        if not recon and seq == 12:
            recon = timeline.get("reconstructed_strain_lstm")
            recon_ts = timeline.get("reconstructed_strain_lstm_timestamps") or timestamps
        points = []
        for window in sensor_data.get("windows") or []:
            models = window.get("models") or {}
            seq_block = (models.get("lstm_by_seq") or {}).get(key)
            if seq == 12 and not seq_block:
                seq_block = models.get("lstm")
            if seq_block:
                points.extend(seq_block.get("points") or [])
        anom_x, anom_y = _anomaly_xy(timestamps, strain, points)
        n_anom = counts.get(key)
        if n_anom is None:
            n_anom = len(anom_x)
        fname = f"lstm_seq{seq}_strain_recon.png"
        _plot_seq(
            name,
            label,
            timestamps,
            strain,
            recon_ts or timestamps,
            recon or [],
            anom_x,
            anom_y,
            seq,
            int(n_anom),
            os.path.join(out_dir, fname),
        )
        files.append(fname)
        html_name = os.path.splitext(fname)[0] + ".html"
        if os.path.isfile(os.path.join(out_dir, html_name)):
            files.append(html_name)
        mse_name = f"lstm_mse_concat_seq{seq}.png"
        _plot_mse_concat(name, seq, sensor_data.get("windows") or [], os.path.join(out_dir, mse_name))
        if os.path.isfile(os.path.join(out_dir, mse_name)):
            files.append(mse_name)
            mse_html = os.path.splitext(mse_name)[0] + ".html"
            if os.path.isfile(os.path.join(out_dir, mse_html)):
                files.append(mse_html)

    return {
        "sensor": name,
        "windows": len(sensor_data.get("windows") or []),
        "anomaly_count_by_seq": counts,
        "flagged_window_count_by_seq": sensor_data.get("lstm_flagged_window_count_by_seq"),
        "anomaly_event_merge_days": sensor_data.get("anomaly_event_merge_days"),
        "files": files,
    }


def _run_sensor(sensor: str, hidden_dim: int) -> Dict[str, Any]:
    result = run_b27_regime_rolling(
        _BACKEND,
        sensor=sensor,
        sequence_length=5,
        source_id=SOURCE,
        window_scheme=SCHEME,
        include_zeroed=False,
        lstm_hidden_dim=int(hidden_dim),
    )
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Export B27 rolling LSTM graphs.")
    parser.add_argument(
        "--out-name",
        default="b27_lstm_graphs",
        help="Folder under results/ (default: b27_lstm_graphs)",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Ignore saved jobs and run walk-forward for every sensor.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="LSTM hidden_dim (default: model class default).",
    )
    args = parser.parse_args()
    hidden_dim = int(args.hidden_dim) if args.hidden_dim else int(StrainLSTMAutoencoder().hidden_dim)
    out_root = _out_root(args.out_name)
    manifest: Dict[str, Any] = {
        "created": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": SOURCE,
        "window_scheme": SCHEME,
        "lstm_hidden_dim": hidden_dim,
        "lstm_threshold_sigma": 15.0,
        "anomaly_event_merge_days": float(ANOMALY_EVENT_MERGE_DAYS),
        "sensors": [],
    }
    print(f"Saving LSTM graphs under {out_root} (hidden_dim={hidden_dim})")
    for i in range(1, SENSOR_COUNT + 1):
        sensor = f"Strain({i})"
        folder = os.path.join(out_root, f"Strain{i}")
        job = None if args.retrain else _latest_complete_job(sensor)
        source = "job"
        try:
            if job:
                payload = _sensor_payload(job)
                print(f"  {sensor}: using complete job {job.get('job_id')}")
            else:
                print(f"  {sensor}: running 2mo+15d LSTM walk-forward (hidden_dim={hidden_dim})")
                result = _run_sensor(sensor, hidden_dim)
                payload = _sensor_payload(result)
                source = "trained"
            if not payload:
                raise RuntimeError("no usable sensor payload")
            info = _export_sensor(payload, folder)
            info["source"] = source
            info["lstm_hidden_dim"] = hidden_dim
            if job:
                info["job_id"] = job.get("job_id")
            manifest["sensors"].append(info)
            print(f"    wrote {len(info['files'])} files → {folder}")
        except Exception as exc:
            print(f"    FAILED {sensor}: {exc}")
            manifest["sensors"].append({"sensor": sensor, "error": str(exc), "source": source})

    manifest_path = os.path.join(out_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    readme_path = os.path.join(out_root, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as handle:
        handle.write(
            f"B27 Rolling LSTM graphs — first 16 sensors, 2 months train + 15 days test.\n"
            f"LSTM hidden_dim={hidden_dim}, threshold mean+15σ.\n"
            "Red × are 5-day merged events (peak MSE); legend label is LSTM seq=N anomaly.\n"
            "Each StrainN folder has original vs LSTM reconstruction (seq 6/12/25/35/48),\n"
            "an overlay of all sequence lengths, and concatenated test-window MSE plots.\n"
            "These match the LSTM graphs on the B27 Rolling (walk-forward) page.\n"
        )
    print(f"Manifest: {manifest_path}")
    return 0 if all("error" not in row for row in manifest["sensors"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
