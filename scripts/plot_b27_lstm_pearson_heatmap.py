#!/usr/bin/env python3
"""Pearson r (true vs reconstructed strain) for B27 rolling LSTM windows.

For every detect_anomalies sliding window, every seq_len, every sensor:
    r = corrcoef(true_window.flatten(), recon_window.flatten())[0, 1]
on the strain channel. Heatmap cells are the mean r across those test windows.
Boxplot is the 16-sensor distribution at each seq_len (same layout as anomaly counts).

Writes:
  results/b27_lstm_graphs/2mo_15d/pearson_r_heatmap_boxplot.png
  results/b27_lstm_graphs/2mo_15d/pearson_r_manifest.json
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_BACKEND = os.path.join(_REPO, "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from analysis.b27_regime_rolling_service import (  # noqa: E402
    LSTM_COMPARE_SEQUENCE_LENGTHS,
    run_b27_regime_rolling,
)
from model.lstm_autoencoder import StrainLSTMAutoencoder  # noqa: E402

SCHEME = "2mo_15d"
SOURCE = "b27"
SEQS = list(LSTM_COMPARE_SEQUENCE_LENGTHS)
SENSORS = [f"Strain({i})" for i in range(1, 17)]


def _collect_sensor(sensor: str) -> Dict[str, Any]:
    result = run_b27_regime_rolling(
        _BACKEND,
        sensor=sensor,
        sequence_length=5,
        source_id=SOURCE,
        window_scheme=SCHEME,
        include_zeroed=False,
    )
    if result.get("error"):
        raise RuntimeError(result["error"])
    payload = (result.get("sensors") or [None])[0] or {}
    means = payload.get("lstm_mean_pearson_r_by_seq") or {}
    n_windows = int(payload.get("windows_completed") or 0)
    per_seq: Dict[str, Dict[str, Any]] = {}
    for seq in SEQS:
        key = str(seq)
        vals: List[float] = []
        for window in payload.get("windows") or []:
            block = ((window.get("models") or {}).get("lstm_by_seq") or {}).get(key) or {}
            for val in block.get("pearson_r") or []:
                if val is not None:
                    vals.append(float(val))
        per_seq[key] = {
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals)) if vals else None,
            "n_sliding_windows": len(vals),
            "min": float(np.min(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
        }
        if means.get(key) is not None:
            per_seq[key]["mean"] = float(means[key])
    return {
        "sensor": sensor,
        "windows_completed": n_windows,
        "by_seq": per_seq,
    }


def _plot(matrix: np.ndarray, hidden_dim: int, out_path: str) -> None:
    fig, (ax_hm, ax_box) = plt.subplots(
        1,
        2,
        figsize=(15.2, 7.4),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28},
    )
    finite = matrix[np.isfinite(matrix)]
    vmin = float(np.min(finite)) if len(finite) else 0.0
    vmax = float(np.max(finite)) if len(finite) else 1.0
    if vmax - vmin < 0.05:
        vmin = max(-1.0, vmin - 0.05)
        vmax = min(1.0, vmax + 0.05)
    im = ax_hm.imshow(
        matrix,
        cmap="RdYlBu_r",
        aspect="auto",
        interpolation="nearest",
        norm=Normalize(vmin=vmin, vmax=vmax),
    )
    ax_hm.set_xticks(np.arange(len(SEQS)))
    ax_hm.set_xticklabels([str(s) for s in SEQS])
    ax_hm.set_yticks(np.arange(len(SENSORS)))
    ax_hm.set_yticklabels(SENSORS)
    ax_hm.set_xlabel("Sequence length (timesteps)")
    ax_hm.set_title(
        "Pearson r: true vs reconstructed strain\n"
        f"(mean over test sliding windows, hidden_dim={hidden_dim})",
        fontsize=12,
        pad=10,
    )
    mid = 0.5 * (vmin + vmax)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if not np.isfinite(value):
                label = "—"
                text_color = "#333333"
            else:
                label = f"{value:.3f}"
                text_color = "white" if abs(value - vmax) < abs(value - vmin) and value > mid else "#1a1a1a"
            ax_hm.text(j, i, label, ha="center", va="center", fontsize=8, color=text_color)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson r (strain)", rotation=270, labelpad=14)

    data = [matrix[:, j][np.isfinite(matrix[:, j])] for j in range(len(SEQS))]
    ax_box.boxplot(
        data,
        tick_labels=[str(s) for s in SEQS],
        patch_artist=True,
        medianprops={"color": "#c0392b", "linewidth": 1.6},
        flierprops={
            "marker": "o",
            "markerfacecolor": "white",
            "markeredgecolor": "#333333",
            "markersize": 5,
        },
        whiskerprops={"color": "#444444"},
        capprops={"color": "#444444"},
        boxprops={"facecolor": "#9ecae1", "edgecolor": "#2c3e50", "linewidth": 1.1},
    )
    ax_box.set_title("Distribution Across\nAll 16 Sensors", fontsize=12, pad=10)
    ax_box.set_xlabel("Sequence length (timesteps)")
    ax_box.set_ylabel("Mean Pearson r")
    ax_box.grid(True, axis="y", alpha=0.3)
    ax_box.set_ylim(min(vmin - 0.02, 0.0), min(1.0, vmax + 0.02))

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> int:
    hidden_dim = int(StrainLSTMAutoencoder().hidden_dim)
    out_dir = os.path.join(_REPO, "results", "b27_lstm_graphs", SCHEME)
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    matrix = np.full((len(SENSORS), len(SEQS)), np.nan)
    print(f"Pearson r over 16 sensors × {SEQS} (hidden_dim={hidden_dim})")
    for i, sensor in enumerate(SENSORS):
        try:
            info = _collect_sensor(sensor)
            rows.append(info)
            for j, seq in enumerate(SEQS):
                mean = (info.get("by_seq") or {}).get(str(seq), {}).get("mean")
                if mean is not None:
                    matrix[i, j] = float(mean)
            print(f"  {sensor}: " + ", ".join(
                f"seq{s}={matrix[i, j]:.3f}" if np.isfinite(matrix[i, j]) else f"seq{s}=nan"
                for j, s in enumerate(SEQS)
            ))
        except Exception as exc:
            print(f"  FAILED {sensor}: {exc}")
            rows.append({"sensor": sensor, "error": str(exc)})

    png_path = os.path.join(out_dir, "pearson_r_heatmap_boxplot.png")
    json_path = os.path.join(out_dir, "pearson_r_manifest.json")
    _plot(matrix, hidden_dim, png_path)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "created": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
                "source": SOURCE,
                "window_scheme": SCHEME,
                "lstm_hidden_dim": hidden_dim,
                "metric": "pearson_r_true_vs_reconstructed_strain",
                "aggregation": "mean over detect_anomalies sliding windows in every 15-day test block",
                "sensors": rows,
            },
            handle,
            indent=2,
        )
    print(f"Manifest: {json_path}")
    return 0 if all("error" not in row for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
