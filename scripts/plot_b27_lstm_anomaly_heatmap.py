#!/usr/bin/env python3
"""Heatmap + boxplot of B27 LSTM anomaly counts (sensor × sequence length).

Reads results/b27_lstm_graphs*/2mo_15d/manifest.json and writes
anomaly_heatmap_boxplot.png beside each manifest.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEQS = (6, 12, 25, 35, 48)
SENSORS = [f"Strain({i})" for i in range(1, 17)]


def _load_counts(manifest_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    by_name = {row["sensor"]: row for row in manifest.get("sensors") or []}
    counts = np.zeros((len(SENSORS), len(SEQS)), dtype=float)
    for i, name in enumerate(SENSORS):
        block = (by_name.get(name) or {}).get("anomaly_count_by_seq") or {}
        for j, seq in enumerate(SEQS):
            counts[i, j] = float(block.get(str(seq), 0))
    return counts, manifest


def _plot(
    counts: np.ndarray,
    hidden_dim: int,
    out_path: str,
    title: str,
    colorbar_label: str,
    box_ylabel: str,
) -> None:
    log_counts = np.log1p(counts)
    fig, (ax_hm, ax_box) = plt.subplots(
        1,
        2,
        figsize=(15.2, 7.4),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28},
    )

    im = ax_hm.imshow(
        log_counts,
        cmap="YlOrRd",
        aspect="auto",
        interpolation="nearest",
        norm=Normalize(vmin=log_counts.min(), vmax=max(log_counts.max(), 1e-6)),
    )
    ax_hm.set_xticks(np.arange(len(SEQS)))
    ax_hm.set_xticklabels([str(s) for s in SEQS])
    ax_hm.set_yticks(np.arange(len(SENSORS)))
    ax_hm.set_yticklabels(SENSORS)
    ax_hm.set_xlabel("Sequence length (timesteps)")
    ax_hm.set_title(
        title,
        fontsize=12,
        pad=10,
    )
    vmax = counts.max()
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            value = int(counts[i, j])
            # Dark text on light cells, light text on dark cells.
            text_color = "white" if log_counts[i, j] > 0.62 * log_counts.max() else "#3d1f00"
            ax_hm.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=8.5,
                color=text_color,
                fontweight="medium",
            )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label, rotation=270, labelpad=14)

    data = [counts[:, j] for j in range(len(SEQS))]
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
    ax_box.set_ylabel(box_ylabel)
    ax_box.grid(True, axis="y", alpha=0.3)
    ax_box.set_ylim(bottom=0)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path} (max count={int(vmax)})")


def main() -> int:
    jobs = [
        (
            os.path.join(_REPO, "results", "b27_lstm_graphs", "2mo_15d", "manifest.json"),
            24,
            os.path.join(_REPO, "results", "b27_lstm_graphs", "2mo_15d", "anomaly_heatmap_boxplot.png"),
            "Anomaly Count by Sensor and Sequence Length\n(log scale, hidden_dim=24)",
            "log(1 + anomaly count)",
            "Flagged anomaly count",
        ),
        (
            os.path.join(_REPO, "results", "b27_lstm_graphs_48", "2mo_15d", "manifest.json"),
            48,
            os.path.join(
                _REPO, "results", "b27_lstm_graphs_48", "2mo_15d", "anomaly_heatmap_boxplot.png"
            ),
            "Anomaly Count by Sensor and Sequence Length\n(log scale, hidden_dim=48)",
            "log(1 + anomaly count)",
            "Flagged anomaly count",
        ),
        (
            os.path.join(_REPO, "results", "b27_lstm_graphs_events", "2mo_15d", "manifest.json"),
            24,
            os.path.join(
                _REPO,
                "results",
                "b27_lstm_graphs_events",
                "2mo_15d",
                "anomaly_heatmap_boxplot.png",
            ),
            "Event Count by Sensor and Sequence Length\n(5-day merge, log scale, hidden_dim=24, 15σ)",
            "log(1 + event count)",
            "Event count (5-day merge)",
        ),
    ]
    for manifest_path, hidden_dim, out_path, title, colorbar_label, box_ylabel in jobs:
        if not os.path.isfile(manifest_path):
            print(f"skip missing {manifest_path}")
            continue
        counts, _ = _load_counts(manifest_path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        _plot(counts, hidden_dim, out_path, title, colorbar_label, box_ylabel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
