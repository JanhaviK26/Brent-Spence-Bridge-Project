#!/usr/bin/env python3
"""
Compare anomaly detectors / threshold policies on B27 rolling 60d/15d windows.

Artifact-first (no retrain when possible):
  results/b27_artifacts/{source}/{scheme}/{sensor}/window_{N}.json
    - ff_train_mse, ff_test_mse, ff_test_timestamps
    - lstm_train_mse, lstm_val_mse, lstm_test_mse, lstm_test_timestamps
    - lstm_threshold_source, lstm_val_points (from original fit)
    - if_train_scores, if_test_scores, if_test_timestamps  (negated decision_function)
    - xgb_train_residuals, xgb_val_residuals, xgb_test_residuals, xgb_test_timestamps
  Model weights (joblib) beside artifacts:
    isolation_forest_w{NNNN}.joblib, xgboost_w{NNNN}.joblib

Variants from saved score arrays:
  1) feedforward         — compute_feedforward_training_threshold(ff_train_mse)
  2) lstm_old_threshold  — compute_lstm_training_threshold(lstm_train_mse)
  3) lstm_new_threshold  — compute_lstm_training_threshold(lstm_val_mse)
  4) isolation_forest    — native decision_function (negated; thr=0)
  5) xgboost_forecast    — residual thr via compute_lstm_training_threshold(val)

Only trains a window when its artifact file is missing (or --force-retrain).
Sklearn detectors train when their score fields are missing even if AE artifacts exist.
Optional: --import-rolling path.json to seed artifacts from a saved B27 rolling
job payload (test MSE + thresholds); windows missing train/val MSE still retrain.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_BACKEND = os.path.join(_REPO, 'backend')
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from analysis.b27_regime_rolling_service import (  # noqa: E402
    DAYS_PER_MONTH,
    DEFAULT_ROLLING_SCHEME,
    LSTM_SEQUENCE_LENGTH,
    ROLLING_FINETUNE_EPOCHS,
    ROLLING_INITIAL_FF_EPOCHS,
    ROLLING_INITIAL_LSTM_EPOCHS,
    ROLLING_WINDOW_SCHEMES,
    _active_data_days,
    _filter_valid_pairs,
    _normalize_rolling_scheme,
    _rows_for_active_days,
    _valid_sensor_frame,
)
from analysis.b27_regime_service import (  # noqa: E402
    DEFAULT_SOURCE_ID,
    RANDOM_SEED,
    _prepare_dataframe,
    _score_full_timeline,
    _score_full_timeline_lstm,
    _sensor_idx,
)
from etl.data_paths import resolve_record_column  # noqa: E402
from model.autoencoder import (  # noqa: E402
    StrainAutoencoder,
    compute_feedforward_training_threshold,
    ff_align_to_block_ends,
    set_seed,
)
from model.lstm_autoencoder import (  # noqa: E402
    LSTM_SEQUENCE_OVERLAP,
    StrainLSTMAutoencoder,
    compute_lstm_training_threshold,
    lstm_pick_window_end_values,
)
from model.isolation_forest import StrainIsolationForest  # noqa: E402
from model.xgboost_forecast import StrainXGBoostForecast  # noqa: E402

DEFAULT_SENSORS = ('Strain(1)', 'Strain(3)', 'Strain(8)')
VARIANT_FF = 'feedforward'
VARIANT_LSTM_OLD = 'lstm_old_threshold'
VARIANT_LSTM_NEW = 'lstm_new_threshold'
VARIANT_IF = 'isolation_forest'
VARIANT_XGB = 'xgboost_forecast'
VARIANT_ORDER = (
    VARIANT_FF, VARIANT_LSTM_OLD, VARIANT_LSTM_NEW, VARIANT_IF, VARIANT_XGB,
)
VARIANT_LABELS = {
    VARIANT_FF: 'Feedforward',
    VARIANT_LSTM_OLD: 'LSTM old thr',
    VARIANT_LSTM_NEW: 'LSTM new thr',
    VARIANT_IF: 'Isolation Forest',
    VARIANT_XGB: 'XGBoost forecast',
}
VARIANT_COLORS = {
    VARIANT_FF: '#4e79a7',
    VARIANT_LSTM_OLD: '#f28e2b',
    VARIANT_LSTM_NEW: '#59a14f',
    VARIANT_IF: '#e15759',
    VARIANT_XGB: '#b07aa1',
}
DEFAULT_ARTIFACT_ROOT = os.path.join(_REPO, 'results', 'b27_artifacts')


def _list_all_strain_sensors(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if str(c).startswith('Strain(')]
    out = []
    for c in sorted(cols, key=_sensor_idx):
        idx = _sensor_idx(c)
        if f'TT({idx})' in df.columns:
            out.append(c)
    return out


def write_comparison_graphs(
    summary_df: pd.DataFrame,
    windows_df: Optional[pd.DataFrame],
    out_dir: str,
) -> List[str]:
    """Write PNG comparison charts; return list of paths."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    written: List[str] = []
    if summary_df is None or summary_df.empty:
        return written

    df = summary_df.copy()
    sensors = sorted(df['sensor'].unique(), key=_sensor_idx)
    variants = [v for v in VARIANT_ORDER if v in set(df['variant'])]

    def _pivot(metric: str) -> pd.DataFrame:
        p = df.pivot_table(index='sensor', columns='variant', values=metric, aggfunc='first')
        p = p.reindex(sensors)
        return p.reindex(columns=variants)

    # --- 1) anomaly rate by sensor ---
    rate = _pivot('anomaly_rate')
    fig, ax = plt.subplots(figsize=(max(10, 0.45 * len(sensors) + 4), 5.5))
    x = np.arange(len(sensors))
    width = min(0.8 / max(len(variants), 1), 0.25)
    for i, variant in enumerate(variants):
        vals = rate[variant].fillna(0.0).to_numpy(dtype=float) if variant in rate.columns else np.zeros(len(sensors))
        ax.bar(
            x + (i - (len(variants) - 1) / 2) * width,
            vals * 100.0,
            width,
            label=VARIANT_LABELS.get(variant, variant),
            color=VARIANT_COLORS.get(variant),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(sensors, rotation=45, ha='right')
    ax.set_ylabel('Anomaly rate (%)')
    ax.set_title('B27 threshold comparison — anomaly rate by sensor')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, 'comparison_anomaly_rate_by_sensor.png')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    # --- 2) threshold by sensor (log scale) ---
    thr = _pivot('threshold')
    fig, ax = plt.subplots(figsize=(max(10, 0.45 * len(sensors) + 4), 5.5))
    for i, variant in enumerate(variants):
        vals = thr[variant].fillna(np.nan).to_numpy(dtype=float) if variant in thr.columns else np.full(len(sensors), np.nan)
        ax.bar(
            x + (i - (len(variants) - 1) / 2) * width,
            vals,
            width,
            label=VARIANT_LABELS.get(variant, variant),
            color=VARIANT_COLORS.get(variant),
        )
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(sensors, rotation=45, ha='right')
    ax.set_ylabel('Threshold (log scale)')
    ax.set_title('B27 threshold comparison — threshold by sensor')
    ax.legend()
    ax.grid(axis='y', alpha=0.3, which='both')
    fig.tight_layout()
    path = os.path.join(out_dir, 'comparison_threshold_by_sensor.png')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    # --- 3) mean anomaly rate across sensors (architecture vs threshold) ---
    means = df.groupby('variant')['anomaly_rate'].mean().reindex(variants)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        [VARIANT_LABELS.get(v, v) for v in variants],
        means.fillna(0.0).to_numpy(dtype=float) * 100.0,
        color=[VARIANT_COLORS.get(v) for v in variants],
    )
    ax.set_ylabel('Mean anomaly rate (%)')
    ax.set_title('Mean anomaly rate across sensors\n(a) FF→LSTM-old ≈ architecture  (b) LSTM-old→LSTM-new ≈ threshold')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, means.fillna(0.0).to_numpy(dtype=float) * 100.0):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{val:.2f}%',
                ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, 'comparison_mean_anomaly_rate.png')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    # --- 4) per-window anomaly rate (all sensors overlay, one panel per variant) ---
    if windows_df is not None and not windows_df.empty and 'window_index' in windows_df.columns:
        fig, axes = plt.subplots(len(variants), 1, figsize=(11, 3.2 * len(variants)), sharex=True)
        if len(variants) == 1:
            axes = [axes]
        for ax, variant in zip(axes, variants):
            sub = windows_df[windows_df['variant'] == variant]
            for sensor in sensors:
                s = sub[sub['sensor'] == sensor].sort_values('window_index')
                if s.empty:
                    continue
                ax.plot(
                    s['window_index'],
                    s['anomaly_rate'] * 100.0,
                    marker='o',
                    markersize=2.5,
                    linewidth=1.0,
                    alpha=0.75,
                    label=sensor,
                )
            ax.set_ylabel('Anomaly rate (%)')
            ax.set_title(VARIANT_LABELS.get(variant, variant))
            ax.grid(alpha=0.3)
            if len(sensors) <= 12:
                ax.legend(ncol=4, fontsize=7, loc='upper right')
        axes[-1].set_xlabel('Rolling window index')
        fig.suptitle('Per-window anomaly rate by sensor', y=1.01)
        fig.tight_layout()
        path = os.path.join(out_dir, 'comparison_anomaly_rate_by_window.png')
        fig.savefig(path, dpi=140, bbox_inches='tight')
        plt.close(fig)
        written.append(path)

    return written


def _artifacts_dir(root: str, source: str, scheme: str, sensor: str) -> str:
    safe = sensor.replace('(', '').replace(')', '')
    return os.path.join(root, source, scheme, safe)


def _artifact_path(root: str, source: str, scheme: str, sensor: str, window_index: int) -> str:
    return os.path.join(
        _artifacts_dir(root, source, scheme, sensor),
        f'window_{int(window_index):04d}.json',
    )


def _ae_artifact_complete(art: Dict[str, Any]) -> bool:
    """True if FF/LSTM MSE arrays exist (val mse optional)."""
    need = ('ff_train_mse', 'ff_test_mse', 'lstm_train_mse', 'lstm_test_mse')
    for key in need:
        vals = art.get(key)
        if not isinstance(vals, list) or len(vals) == 0:
            return False
    return True


def _sklearn_artifact_complete(art: Dict[str, Any]) -> bool:
    """True if IsolationForest + XGBoost score arrays exist."""
    need = (
        'if_train_scores', 'if_test_scores',
        'xgb_train_residuals', 'xgb_val_residuals', 'xgb_test_residuals',
    )
    for key in need:
        vals = art.get(key)
        if not isinstance(vals, list) or len(vals) == 0:
            return False
    return True


def _artifact_complete(art: Dict[str, Any]) -> bool:
    """True if all variants can be scored without any retrain."""
    return _ae_artifact_complete(art) and _sklearn_artifact_complete(art)


def _weight_path(
    root: str, source: str, scheme: str, sensor: str, window_index: int, kind: str,
) -> str:
    """joblib weight path beside window JSON artifacts."""
    return os.path.join(
        _artifacts_dir(root, source, scheme, sensor),
        f'{kind}_w{int(window_index):04d}.joblib',
    )


def _load_artifact(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as fh:
        art = json.load(fh)
    return art if isinstance(art, dict) else None


def _save_artifact(path: str, art: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(art, fh)


def _find_construction_log(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.isfile(explicit):
        return explicit
    env = os.environ.get('CONSTRUCTION_LOG')
    if env and os.path.isfile(env):
        return env
    for path in (
        os.path.join(_REPO, 'results', 'construction_log.csv'),
        os.path.join(_REPO, 'data', 'construction_log.csv'),
        os.path.join(_REPO, 'data', 'construction_activity.csv'),
        os.path.join(_REPO, 'data', 'activity_log.csv'),
        os.path.join(_REPO, 'docs', 'construction_log.csv'),
    ):
        if os.path.isfile(path):
            return path
    return None


def _load_construction_ranges(path: str) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Load inclusive [start, end] construction date ranges from CSV."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    ranges: List[Tuple[pd.Timestamp, pd.Timestamp]] = []

    if 'date' in cols or 'day' in cols:
        key = cols.get('date') or cols.get('day')
        for v in df[key]:
            ts = pd.to_datetime(v, errors='coerce')
            if pd.isna(ts):
                continue
            day = ts.normalize()
            ranges.append((day, day))
        return ranges

    start_key = (
        cols.get('date_start')
        or cols.get('start')
        or cols.get('start_date')
        or cols.get('begin')
    )
    end_key = (
        cols.get('date_end')
        or cols.get('end')
        or cols.get('end_date')
        or cols.get('finish')
    )
    if start_key and end_key:
        for _, row in df.iterrows():
            s = pd.to_datetime(row[start_key], errors='coerce')
            e = pd.to_datetime(row[end_key], errors='coerce')
            if pd.isna(s) or pd.isna(e):
                continue
            s, e = s.normalize(), e.normalize()
            if e < s:
                s, e = e, s
            ranges.append((s, e))
        return ranges
    raise ValueError(
        f'Construction log needs date or date_start/date_end (start/end) columns; '
        f'got {list(df.columns)}'
    )


def _ranges_to_day_set(ranges: List[Tuple[pd.Timestamp, pd.Timestamp]]) -> Set[str]:
    days: Set[str] = set()
    for start, end in ranges:
        cursor = start
        while cursor <= end:
            days.add(cursor.strftime('%Y-%m-%d'))
            cursor += pd.Timedelta(days=1)
    return days


def _load_construction_day_set(path: str) -> Set[str]:
    return _ranges_to_day_set(_load_construction_ranges(path))


def _parse_label_range(label: Optional[str]) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Parse 'YYYY-MM-DD→YYYY-MM-DD' (or '...' / ' to ') into inclusive dates."""
    if not label or not isinstance(label, str):
        return None
    text = label.strip()
    for sep in ('→', '->', ' to ', '—', '–'):
        if sep in text:
            left, right = text.split(sep, 1)
            s = pd.to_datetime(left.strip(), errors='coerce')
            e = pd.to_datetime(right.strip(), errors='coerce')
            if pd.isna(s) or pd.isna(e):
                return None
            s, e = s.normalize(), e.normalize()
            if e < s:
                s, e = e, s
            return (s, e)
    return None


def _ranges_overlap(
    a: Tuple[pd.Timestamp, pd.Timestamp],
    b: Tuple[pd.Timestamp, pd.Timestamp],
) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _window_overlaps_construction(
    train_label: Optional[str],
    construction_ranges: Optional[List[Tuple[pd.Timestamp, pd.Timestamp]]],
) -> bool:
    if not construction_ranges:
        return False
    win = _parse_label_range(train_label)
    if win is None:
        return False
    return any(_ranges_overlap(win, r) for r in construction_ranges)


def _find_train_mse_csv(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.isfile(explicit):
        return explicit
    env = os.environ.get('TRAIN_MSE_CSV')
    if env and os.path.isfile(env):
        return env
    for path in (
        os.path.join(_REPO, 'results', 'train_mse_by_window.csv'),
        os.path.join(_REPO, 'results', 'train_mse.csv'),
        os.path.join(_REPO, 'data', 'train_mse_by_window.csv'),
        os.path.join(_REPO, 'data', 'train_mse.csv'),
    ):
        if os.path.isfile(path):
            return path
    return None


def _mean_mse(vals: Any) -> Optional[float]:
    if vals is None:
        return None
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return None
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.mean(arr))


def build_train_mse_csv_from_artifacts(
    artifact_root: str,
    source: str,
    scheme_id: str,
    sensors: List[str],
    out_path: str,
) -> pd.DataFrame:
    """Export per-sensor/window mean train MSE from saved artifacts."""
    rows: List[Dict[str, Any]] = []
    for sensor in sensors:
        safe_dir = _artifacts_dir(artifact_root, source, scheme_id, sensor)
        if not os.path.isdir(safe_dir):
            continue
        for name in sorted(os.listdir(safe_dir)):
            if not (name.startswith('window_') and name.endswith('.json')):
                continue
            try:
                widx = int(name[len('window_'):-len('.json')])
            except ValueError:
                continue
            art = _load_artifact(os.path.join(safe_dir, name))
            if art is None:
                continue
            rows.append({
                'sensor': sensor,
                'window_index': widx,
                'train_label': art.get('train_label') or '',
                'test_label': art.get('test_label') or '',
                'ff_train_mse': _mean_mse(art.get('ff_train_mse')),
                'lstm_train_mse': _mean_mse(art.get('lstm_train_mse')),
                # Primary merge key used for construction MSE splits (LSTM train error)
                'train_mse': _mean_mse(art.get('lstm_train_mse')),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(['sensor', 'window_index']).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def _load_train_mse_csv(path: str) -> pd.DataFrame:
    """Load per-sensor/window train MSE; normalize column names."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    rename: Dict[str, str] = {}
    if 'sensor' in cols:
        rename[cols['sensor']] = 'sensor'
    if 'window_index' in cols:
        rename[cols['window_index']] = 'window_index'
    elif 'window' in cols:
        rename[cols['window']] = 'window_index'
    if 'train_label' in cols:
        rename[cols['train_label']] = 'train_label'
    if 'train_mse' in cols:
        rename[cols['train_mse']] = 'train_mse'
    elif 'lstm_train_mse' in cols:
        rename[cols['lstm_train_mse']] = 'train_mse'
    elif 'mean_train_mse' in cols:
        rename[cols['mean_train_mse']] = 'train_mse'
    elif 'mse' in cols:
        rename[cols['mse']] = 'train_mse'
    df = df.rename(columns=rename)
    need = {'sensor', 'window_index', 'train_mse'}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(
            f'Train MSE CSV missing columns {sorted(missing)}; got {list(df.columns)}'
        )
    out = df[['sensor', 'window_index', 'train_mse']].copy()
    if 'train_label' in df.columns:
        out['train_label'] = df['train_label']
    out['window_index'] = out['window_index'].astype(int)
    out['train_mse'] = pd.to_numeric(out['train_mse'], errors='coerce')
    return out


def _sensor_mse_by_construction(
    train_mse_df: Optional[pd.DataFrame],
    sensor: str,
    construction_ranges: Optional[List[Tuple[pd.Timestamp, pd.Timestamp]]],
    train_labels_by_window: Optional[Dict[int, str]] = None,
) -> Dict[str, Optional[float]]:
    """Mean train_mse for windows overlapping construction vs not (sensor-level)."""
    empty = {'mse_during_construction': None, 'mse_outside_construction': None}
    if train_mse_df is None or train_mse_df.empty:
        return empty
    sub = train_mse_df[train_mse_df['sensor'] == sensor]
    if sub.empty:
        return empty

    during: List[float] = []
    outside: List[float] = []
    for _, row in sub.iterrows():
        mse = row['train_mse']
        if pd.isna(mse):
            continue
        label = None
        if 'train_label' in sub.columns and not pd.isna(row.get('train_label')):
            label = str(row['train_label'])
        elif train_labels_by_window is not None:
            label = train_labels_by_window.get(int(row['window_index']))
        overlaps = _window_overlaps_construction(label, construction_ranges)
        if overlaps:
            during.append(float(mse))
        else:
            outside.append(float(mse))
    return {
        'mse_during_construction': float(np.mean(during)) if during else None,
        'mse_outside_construction': float(np.mean(outside)) if outside else None,
    }

def _dates_from_scores(timestamps: List[str], scores: np.ndarray, thr: float) -> List[str]:
    out: Set[str] = set()
    for ts, score in zip(timestamps, scores):
        if float(score) > thr and ts:
            out.add(str(ts)[:10])
    return sorted(out)


def _construction_metrics(
    anomaly_dates: List[str],
    construction_days: Optional[Set[str]],
) -> Dict[str, Any]:
    if construction_days is None:
        return {
            'explained_rate': None,
            'unexplained_rate': None,
            'recall': None,
            'construction_log': False,
        }
    flagged = set(anomaly_dates)
    if not flagged:
        explained = unexplained = 0.0
    else:
        explained = sum(1 for d in flagged if d in construction_days) / len(flagged)
        unexplained = 1.0 - explained
    recall = (
        sum(1 for d in construction_days if d in flagged) / len(construction_days)
        if construction_days else None
    )
    return {
        'explained_rate': float(explained),
        'unexplained_rate': float(unexplained),
        'recall': float(recall) if recall is not None else None,
        'construction_log': True,
    }


def _score_with_threshold(
    test_mse: np.ndarray,
    timestamps: List[str],
    thr: float,
) -> Dict[str, Any]:
    n = int(len(test_mse))
    if n == 0:
        return {
            'anomaly_count': 0,
            'anomaly_rate': 0.0,
            'threshold': float(thr),
            'scored_windows': 0,
            'anomaly_dates': [],
        }
    flags = test_mse > thr
    count = int(np.sum(flags))
    ts = list(timestamps)[:n]
    return {
        'anomaly_count': count,
        'anomaly_rate': float(count) / n,
        'threshold': float(thr),
        'scored_windows': n,
        'anomaly_dates': _dates_from_scores(ts, test_mse, thr),
    }


def _variants_from_artifact(art: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Compute all variants from saved score arrays (no model / no train)."""
    ff_train = np.asarray(art['ff_train_mse'], dtype=float)
    ff_test = np.asarray(art['ff_test_mse'], dtype=float)
    ff_ts = list(art.get('ff_test_timestamps') or [])

    lstm_train = np.asarray(art['lstm_train_mse'], dtype=float)
    lstm_test = np.asarray(art['lstm_test_mse'], dtype=float)
    lstm_ts = list(art.get('lstm_test_timestamps') or [])

    val_raw = art.get('lstm_val_mse')
    if isinstance(val_raw, list) and len(val_raw) > 0:
        lstm_val = np.asarray(val_raw, dtype=float)
        thr_source = art.get('lstm_threshold_source') or 'validation'
        val_points = int(len(lstm_val))
    else:
        lstm_val = lstm_train
        thr_source = 'train_fallback'
        val_points = int(len(lstm_train))

    ff_thr = float(compute_feedforward_training_threshold(ff_train))
    old_thr = float(compute_lstm_training_threshold(lstm_train))
    new_thr = float(compute_lstm_training_threshold(lstm_val))

    out = {
        VARIANT_FF: {
            **_score_with_threshold(ff_test, ff_ts, ff_thr),
            'val_points': None,
            'threshold_source': None,
        },
        VARIANT_LSTM_OLD: {
            **_score_with_threshold(lstm_test, lstm_ts, old_thr),
            'val_points': int(len(lstm_train)),
            'threshold_source': 'train_in_sample',
        },
        VARIANT_LSTM_NEW: {
            **_score_with_threshold(lstm_test, lstm_ts, new_thr),
            'val_points': val_points,
            'threshold_source': thr_source,
        },
    }

    if_train = art.get('if_train_scores')
    if_test = art.get('if_test_scores')
    if isinstance(if_test, list) and len(if_test) > 0:
        if_ts = list(art.get('if_test_timestamps') or lstm_ts)
        # Negated decision_function stored so higher = more anomalous; thr = 0
        if_thr = float(art.get('if_threshold', 0.0))
        out[VARIANT_IF] = {
            **_score_with_threshold(np.asarray(if_test, dtype=float), if_ts, if_thr),
            'val_points': int(len(if_train)) if isinstance(if_train, list) else None,
            'threshold_source': 'isolation_forest_native',
        }

    xgb_test = art.get('xgb_test_residuals')
    if isinstance(xgb_test, list) and len(xgb_test) > 0:
        xgb_ts = list(art.get('xgb_test_timestamps') or lstm_ts)
        xgb_val_raw = art.get('xgb_val_residuals')
        if isinstance(xgb_val_raw, list) and len(xgb_val_raw) > 0:
            xgb_val = np.asarray(xgb_val_raw, dtype=float)
            xgb_source = art.get('xgb_threshold_source') or 'validation'
        else:
            xgb_val = np.asarray(art.get('xgb_train_residuals') or xgb_test, dtype=float)
            xgb_source = 'train_fallback'
        xgb_thr = float(
            art.get('xgb_fit_threshold')
            if art.get('xgb_fit_threshold') is not None
            else compute_lstm_training_threshold(xgb_val)
        )
        out[VARIANT_XGB] = {
            **_score_with_threshold(np.asarray(xgb_test, dtype=float), xgb_ts, xgb_thr),
            'val_points': int(len(xgb_val)),
            'threshold_source': xgb_source,
        }

    return out


def _train_sklearn_detectors(
    bundle: Dict[str, Any],
    *,
    lstm_seq: int,
    weight_dir: str,
    window_index: int,
) -> Dict[str, Any]:
    """
    Fit IsolationForest + XGBoost on this window's train block; return score fields
    and write joblib weights under weight_dir.
    """
    train_strain, train_temp = _filter_valid_pairs(
        bundle['train_strain'], bundle['train_temp'],
    )
    test_strain, test_temp = _filter_valid_pairs(
        bundle['test_strain'], bundle['test_temp'],
    )
    test_ts = bundle['test_timestamps']
    warm_start = bool(bundle.get('warm_start'))
    min_lstm = max(10, lstm_seq + 1)

    explicit_val = (
        warm_start
        and len(bundle.get('finetune_strain') or []) >= min_lstm
    )
    if explicit_val:
        finetune_strain, finetune_temp = _filter_valid_pairs(
            bundle['finetune_strain'], bundle['finetune_temp'],
        )
        val_fraction = float(
            np.clip(len(finetune_strain) / max(len(train_strain), 1), 0.15, 0.30)
        )
        xgb_val_kwargs = {
            'val_strain': finetune_strain,
            'val_temp': finetune_temp,
            'val_fraction': val_fraction,
        }
    else:
        finetune_strain, finetune_temp = [], []
        xgb_val_kwargs = {'val_fraction': 0.18}

    set_seed(RANDOM_SEED)
    if_model = StrainIsolationForest(seed=RANDOM_SEED)
    if_model.fit(train_strain, train_temp, sequence_length=lstm_seq)
    # Negate decision_function so higher score ⇒ more anomalous (thr=0)
    if_train = -if_model.decision_scores(train_strain, train_temp, lstm_seq)
    if_test = -if_model.decision_scores(test_strain, test_temp, lstm_seq)
    if_test_ts = list(
        lstm_pick_window_end_values(test_ts, lstm_seq, LSTM_SEQUENCE_OVERLAP)
    )[: len(if_test)]
    if_path = os.path.join(weight_dir, f'isolation_forest_w{int(window_index):04d}.joblib')
    if_model.save(if_path)

    set_seed(RANDOM_SEED)
    xgb_model = StrainXGBoostForecast(seed=RANDOM_SEED)
    xgb_info = xgb_model.fit(
        train_strain, train_temp,
        sequence_length=lstm_seq,
        **xgb_val_kwargs,
    )
    xgb_train = np.asarray(xgb_info.get('train_residuals'), dtype=float)
    xgb_val = np.asarray(xgb_info.get('val_residuals'), dtype=float)
    xgb_test = xgb_model.residual_scores(test_strain, test_temp, lstm_seq)
    xgb_test_ts = list(
        lstm_pick_window_end_values(test_ts, lstm_seq, LSTM_SEQUENCE_OVERLAP)
    )[: len(xgb_test)]
    # Prefer explicit finetune residuals when available (matches LSTM val storage)
    if explicit_val and len(finetune_strain) >= min_lstm:
        xgb_val = xgb_model.residual_scores(finetune_strain, finetune_temp, lstm_seq)
    xgb_path = os.path.join(weight_dir, f'xgboost_w{int(window_index):04d}.joblib')
    xgb_model.save(xgb_path)

    return {
        'if_train_scores': [float(v) for v in if_train],
        'if_test_scores': [float(v) for v in if_test],
        'if_test_timestamps': list(if_test_ts),
        'if_threshold': 0.0,
        'if_model_path': if_path,
        'xgb_train_residuals': [float(v) for v in xgb_train],
        'xgb_val_residuals': [float(v) for v in xgb_val],
        'xgb_test_residuals': [float(v) for v in xgb_test],
        'xgb_test_timestamps': list(xgb_test_ts),
        'xgb_threshold_source': xgb_info.get('threshold_source') or 'validation',
        'xgb_val_points': int(xgb_info.get('val_points') or len(xgb_val)),
        'xgb_fit_threshold': float(xgb_info.get('threshold', xgb_model.threshold or 0.0)),
        'xgb_model_path': xgb_path,
    }

def _iter_slide_windows(
    valid_df: pd.DataFrame,
    timestamp_col: str,
    strain_col: str,
    temp_col: str,
    record_col: str,
    scheme_id: str = DEFAULT_ROLLING_SCHEME,
    max_windows: Optional[int] = None,
):
    scheme = ROLLING_WINDOW_SCHEMES[_normalize_rolling_scheme(scheme_id)]
    train_months = int(scheme['train_months'])
    test_days = int(scheme['test_days'])
    step = int(scheme.get('step_days') or test_days)
    initial_train_active_days = train_months * DAYS_PER_MONTH
    active_days = _active_data_days(valid_df, timestamp_col)
    min_points = max(10, 5)
    window_index = 0
    last_test_day_set: Optional[Set[pd.Timestamp]] = None

    while True:
        if max_windows is not None and window_index >= max_windows:
            break
        train_start_idx = window_index * step
        train_end_idx = train_start_idx + initial_train_active_days
        test_start_idx = train_end_idx
        test_end_idx = test_start_idx + test_days
        if test_end_idx > len(active_days):
            break

        train_day_set = set(active_days[train_start_idx:train_end_idx])
        test_day_set = set(active_days[test_start_idx:test_end_idx])
        train_rows = _rows_for_active_days(valid_df, timestamp_col, train_day_set)
        test_rows = _rows_for_active_days(valid_df, timestamp_col, test_day_set)
        if len(train_rows) < min_points or len(test_rows) < min_points:
            window_index += 1
            last_test_day_set = test_day_set
            continue

        if window_index > 0 and last_test_day_set:
            finetune_rows = _rows_for_active_days(valid_df, timestamp_col, last_test_day_set)
            warm_start = True
        else:
            finetune_rows = train_rows
            warm_start = False

        yield {
            'window_index': window_index,
            'train_strain': train_rows[strain_col].astype(float).tolist(),
            'train_temp': train_rows[temp_col].astype(float).tolist(),
            'test_strain': test_rows[strain_col].astype(float).tolist(),
            'test_temp': test_rows[temp_col].astype(float).tolist(),
            'test_timestamps': test_rows[timestamp_col].dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            'finetune_strain': finetune_rows[strain_col].astype(float).tolist(),
            'finetune_temp': finetune_rows[temp_col].astype(float).tolist(),
            'warm_start': warm_start,
            'train_label': (
                f'{active_days[train_start_idx].strftime("%Y-%m-%d")}→'
                f'{active_days[train_end_idx - 1].strftime("%Y-%m-%d")}'
            ),
            'test_label': (
                f'{active_days[test_start_idx].strftime("%Y-%m-%d")}→'
                f'{active_days[test_end_idx - 1].strftime("%Y-%m-%d")}'
            ),
        }
        last_test_day_set = test_day_set
        window_index += 1


def _train_window_artifact(
    bundle: Dict[str, Any],
    *,
    ff_model: Optional[StrainAutoencoder],
    lstm_model: Optional[StrainLSTMAutoencoder],
    ff_seq: int,
    lstm_seq: int,
    weight_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], StrainAutoencoder, StrainLSTMAutoencoder]:
    """Train/finetune once; return MSE artifact + warm-start models."""
    train_strain, train_temp = _filter_valid_pairs(
        bundle['train_strain'], bundle['train_temp'],
    )
    test_strain, test_temp = _filter_valid_pairs(
        bundle['test_strain'], bundle['test_temp'],
    )
    fit_strain, fit_temp = _filter_valid_pairs(
        bundle['finetune_strain'], bundle['finetune_temp'],
    )
    test_ts = bundle['test_timestamps']
    warm_start = bool(bundle['warm_start']) and ff_model is not None and lstm_model is not None

    # If models were not kept in memory (prior windows loaded from disk), train on the
    # full train window as a fresh initial fit — do not fine-tune on previous test only.
    if not warm_start:
        fit_strain, fit_temp = train_strain, train_temp

    training_mode = 'finetune' if warm_start else 'initial'
    ff_epochs = ROLLING_FINETUNE_EPOCHS if training_mode == 'finetune' else ROLLING_INITIAL_FF_EPOCHS
    lstm_epochs = ROLLING_FINETUNE_EPOCHS if training_mode == 'finetune' else ROLLING_INITIAL_LSTM_EPOCHS

    if ff_model is None:
        set_seed(RANDOM_SEED)
        ff_model = StrainAutoencoder(input_dim=ff_seq)
        ff_model.fit(
            fit_strain, fit_temp,
            epochs=ff_epochs, batch_size=64, sequence_length=ff_seq,
        )
    else:
        ff_model.continue_fit(
            fit_strain, fit_temp,
            epochs=ff_epochs, batch_size=64, sequence_length=ff_seq,
        )

    ff_train_mse, _ = _score_full_timeline(ff_model, train_strain, train_temp, ff_seq)
    ff_test_mse, _ = _score_full_timeline(ff_model, test_strain, test_temp, ff_seq)
    ff_test_ts = ff_align_to_block_ends(test_ts, ff_seq, len(ff_test_mse))

    min_lstm = max(10, lstm_seq + 1)
    explicit_val = (
        warm_start
        and len(bundle['finetune_strain']) >= min_lstm
        and training_mode == 'finetune'
    )
    if explicit_val:
        finetune_strain, finetune_temp = _filter_valid_pairs(
            bundle['finetune_strain'], bundle['finetune_temp'],
        )
        val_fraction = float(
            np.clip(len(finetune_strain) / max(len(train_strain), 1), 0.15, 0.30)
        )
        val_kwargs = {
            'val_strain': finetune_strain,
            'val_temp': finetune_temp,
            'val_fraction': val_fraction,
        }
    else:
        finetune_strain, finetune_temp = [], []
        val_kwargs = {'val_fraction': 0.18}

    if lstm_model is None:
        set_seed(RANDOM_SEED)
        lstm_model = StrainLSTMAutoencoder(seed=RANDOM_SEED, hidden_dim=24)
        lstm_info = lstm_model.fit(
            train_strain, train_temp,
            epochs=lstm_epochs, batch_size=128, sequence_length=lstm_seq,
            **val_kwargs,
        )
    else:
        lstm_info = lstm_model.continue_fit(
            train_strain, train_temp,
            epochs=lstm_epochs, batch_size=128, sequence_length=lstm_seq,
            **val_kwargs,
        )

    lstm_train_mse = _score_full_timeline_lstm(
        lstm_model, train_strain, train_temp, lstm_seq,
    )
    lstm_test_mse = _score_full_timeline_lstm(
        lstm_model, test_strain, test_temp, lstm_seq,
    )
    lstm_test_ts = list(
        lstm_pick_window_end_values(test_ts, lstm_seq, LSTM_SEQUENCE_OVERLAP)
    )[: len(lstm_test_mse)]

    thr_source = lstm_info.get('threshold_source') or 'validation'
    val_points = lstm_info.get('val_points')
    lstm_val_mse: List[float] = []
    if explicit_val and len(finetune_strain) >= min_lstm:
        lstm_val_mse = [
            float(v) for v in _score_full_timeline_lstm(
                lstm_model, finetune_strain, finetune_temp, lstm_seq,
            )
        ]
    if not lstm_val_mse and thr_source == 'validation':
        n = len(train_strain)
        val_n = max(min_lstm, int(round(n * 0.18)))
        val_n = min(val_n, max(0, n - min_lstm))
        if val_n > 0:
            lstm_val_mse = [
                float(v) for v in _score_full_timeline_lstm(
                    lstm_model,
                    train_strain[-val_n:],
                    train_temp[-val_n:],
                    lstm_seq,
                )
            ]
    if not lstm_val_mse:
        lstm_val_mse = [float(v) for v in lstm_train_mse]
        thr_source = 'train_fallback'
        val_points = len(lstm_val_mse)

    art = {
        'window_index': int(bundle['window_index']),
        'train_label': bundle['train_label'],
        'test_label': bundle['test_label'],
        'ff_seq': int(ff_seq),
        'lstm_seq': int(lstm_seq),
        'ff_train_mse': [float(v) for v in ff_train_mse],
        'ff_test_mse': [float(v) for v in ff_test_mse],
        'ff_test_timestamps': list(ff_test_ts),
        'lstm_train_mse': [float(v) for v in lstm_train_mse],
        'lstm_val_mse': lstm_val_mse,
        'lstm_test_mse': [float(v) for v in lstm_test_mse],
        'lstm_test_timestamps': list(lstm_test_ts),
        'lstm_threshold_source': thr_source,
        'lstm_val_points': int(val_points) if val_points is not None else len(lstm_val_mse),
        'lstm_fit_threshold': float(lstm_info.get('threshold', lstm_model.threshold or 0.0)),
        'ff_fit_threshold': float(ff_model.threshold or 0.0),
    }
    if weight_dir:
        art.update(
            _train_sklearn_detectors(
                bundle,
                lstm_seq=lstm_seq,
                weight_dir=weight_dir,
                window_index=int(bundle['window_index']),
            )
        )
    return art, ff_model, lstm_model


def import_rolling_payload(
    path: str,
    artifact_root: str,
    source: str,
    scheme: str,
    sensor: Optional[str] = None,
) -> int:
    """
    Seed partial artifacts from a saved B27 rolling job JSON.
    Missing train/val MSE → artifact marked incomplete (script will retrain those).
    """
    with open(path, 'r', encoding='utf-8') as fh:
        payload = json.load(fh)
    # Accept raw result or {result: {...}} job wrapper
    if isinstance(payload.get('result'), dict):
        payload = payload['result']
    sens = sensor or payload.get('sensor')
    if not sens:
        raise ValueError('Rolling payload has no sensor; pass --sensor')
    scheme = payload.get('window_scheme') or scheme
    written = 0
    for w in payload.get('windows') or []:
        if w.get('status') != 'ok':
            continue
        widx = int(w['window_index'])
        models = w.get('models') or {}
        ff = models.get('feedforward') or {}
        lstm = models.get('lstm') or {}
        art = {
            'window_index': widx,
            'train_label': w.get('train_label'),
            'test_label': w.get('test_label'),
            'ff_train_mse': [],  # not in rolling payload
            'ff_test_mse': [float(v) for v in (ff.get('mse_scores') or [])],
            'ff_test_timestamps': list(ff.get('timestamps') or w.get('test_timestamps') or []),
            'lstm_train_mse': [],
            'lstm_val_mse': [],
            'lstm_test_mse': [float(v) for v in (lstm.get('mse_scores') or [])],
            'lstm_test_timestamps': list(lstm.get('timestamps') or []),
            'lstm_threshold_source': lstm.get('threshold_source'),
            'lstm_val_points': None,
            'imported_from_rolling': True,
            'imported_ff_threshold': ff.get('threshold'),
            'imported_lstm_threshold': lstm.get('threshold'),
        }
        path_out = _artifact_path(artifact_root, source, scheme, sens, widx)
        _save_artifact(path_out, art)
        written += 1
    print(f'Imported {written} window stubs from {path} → {_artifacts_dir(artifact_root, source, scheme, sens)}')
    print('Note: stubs lack train/val MSE; compare run will retrain those windows once.')
    return written


def run_sensor_comparison(
    sensor: str,
    df: pd.DataFrame,
    meta: Dict[str, Any],
    construction_days: Optional[Set[str]],
    *,
    artifact_root: str,
    source: str,
    scheme_id: str,
    ff_seq: int,
    lstm_seq: int,
    max_windows: Optional[int],
    force_retrain: bool,
    construction_ranges: Optional[List[Tuple[pd.Timestamp, pd.Timestamp]]] = None,
    train_mse_lookup: Optional[Dict[Tuple[str, int], float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int], List[Dict[str, Any]]]:
    strain_col = sensor
    idx = _sensor_idx(sensor)
    temp_col = f'TT({idx})'
    timestamp_col = meta.get('timestamp_col') or (
        'TIMESTAMP' if 'TIMESTAMP' in df.columns else df.columns[0]
    )
    record_col = (
        meta.get('record_col')
        or resolve_record_column(df.columns)
        or ('Record no' if 'Record no' in df.columns else None)
    )
    if record_col is None:
        record_col = '__record__'
        df = df.copy()
        df[record_col] = np.arange(len(df), dtype=float)
    if strain_col not in df.columns or temp_col not in df.columns:
        raise ValueError(f'Missing columns for {sensor}')

    sensor_df = df[[record_col, timestamp_col, strain_col, temp_col]].copy()
    valid_df = _valid_sensor_frame(sensor_df, strain_col, temp_col, timestamp_col)
    if valid_df.empty:
        raise ValueError(f'No valid rows for {sensor}')

    stats = {'loaded': 0, 'trained': 0, 'skipped': 0, 'sklearn_trained': 0}
    ff_model: Optional[StrainAutoencoder] = None
    lstm_model: Optional[StrainLSTMAutoencoder] = None
    window_rows: List[Dict[str, Any]] = []
    train_mse_rows: List[Dict[str, Any]] = []
    train_labels_by_window: Dict[int, str] = {}
    accum: Dict[str, Dict[str, Any]] = {
        VARIANT_FF: {'anomaly_count': 0, 'scored_windows': 0, 'thresholds': [], 'anomaly_dates': set()},
        VARIANT_LSTM_OLD: {
            'anomaly_count': 0, 'scored_windows': 0, 'thresholds': [], 'anomaly_dates': set(),
            'val_points': [], 'threshold_sources': [],
        },
        VARIANT_LSTM_NEW: {
            'anomaly_count': 0, 'scored_windows': 0, 'thresholds': [], 'anomaly_dates': set(),
            'val_points': [], 'threshold_sources': [],
        },
        VARIANT_IF: {
            'anomaly_count': 0, 'scored_windows': 0, 'thresholds': [], 'anomaly_dates': set(),
            'val_points': [], 'threshold_sources': [],
        },
        VARIANT_XGB: {
            'anomaly_count': 0, 'scored_windows': 0, 'thresholds': [], 'anomaly_dates': set(),
            'val_points': [], 'threshold_sources': [],
        },
    }

    weight_dir = _artifacts_dir(artifact_root, source, scheme_id, sensor)

    for bundle in _iter_slide_windows(
        valid_df, timestamp_col, strain_col, temp_col, record_col,
        scheme_id=scheme_id, max_windows=max_windows,
    ):
        widx = int(bundle['window_index'])
        path = _artifact_path(artifact_root, source, scheme_id, sensor, widx)
        art = None if force_retrain else _load_artifact(path)
        source_tag = 'artifact'

        if art is not None and _artifact_complete(art):
            stats['loaded'] += 1
            source_tag = 'artifact'
        elif art is not None and _ae_artifact_complete(art) and not force_retrain:
            # Reuse FF/LSTM scores; only fit IsolationForest + XGBoost
            stats['loaded'] += 1
            try:
                sk = _train_sklearn_detectors(
                    bundle,
                    lstm_seq=lstm_seq,
                    weight_dir=weight_dir,
                    window_index=widx,
                )
                art.update(sk)
                _save_artifact(path, art)
                stats['sklearn_trained'] += 1
                source_tag = 'artifact+sklearn'
            except Exception as exc:
                print(f'[{sensor}] window {widx}: SKIP sklearn ({exc})')
                stats['skipped'] += 1
                continue
        else:
            # Need train for warm-start continuity even when later windows are cached
            try:
                art, ff_model, lstm_model = _train_window_artifact(
                    bundle,
                    ff_model=ff_model,
                    lstm_model=lstm_model,
                    ff_seq=ff_seq,
                    lstm_seq=lstm_seq,
                    weight_dir=weight_dir,
                )
            except Exception as exc:
                print(f'[{sensor}] window {widx}: SKIP train ({exc})')
                stats['skipped'] += 1
                continue
            _save_artifact(path, art)
            stats['trained'] += 1
            source_tag = 'trained+saved'

        train_label = art.get('train_label') or bundle['train_label']
        test_label = art.get('test_label') or bundle['test_label']
        train_labels_by_window[widx] = str(train_label)

        # Prefer external train-MSE CSV; else mean LSTM train MSE from artifact
        train_mse_val: Optional[float] = None
        if train_mse_lookup is not None:
            train_mse_val = train_mse_lookup.get((sensor, widx))
        if train_mse_val is None:
            train_mse_val = _mean_mse(art.get('lstm_train_mse'))
        overlaps = _window_overlaps_construction(train_label, construction_ranges)
        train_mse_rows.append({
            'sensor': sensor,
            'window_index': widx,
            'train_label': train_label,
            'test_label': test_label,
            'train_mse': train_mse_val,
            'ff_train_mse': _mean_mse(art.get('ff_train_mse')),
            'lstm_train_mse': _mean_mse(art.get('lstm_train_mse')),
            'overlaps_construction': bool(overlaps),
        })

        variants = _variants_from_artifact(art)
        for variant, scored in variants.items():
            if variant not in accum:
                continue
            row = {
                'sensor': sensor,
                'window_index': widx,
                'train_label': train_label,
                'test_label': test_label,
                'variant': variant,
                'anomaly_count': scored['anomaly_count'],
                'anomaly_rate': scored['anomaly_rate'],
                'threshold': scored['threshold'],
                'scored_windows': scored['scored_windows'],
                'val_points': scored.get('val_points'),
                'threshold_source': scored.get('threshold_source'),
                'anomaly_dates': ','.join(scored['anomaly_dates']),
                'artifact_source': source_tag,
                'train_mse': train_mse_val,
                'overlaps_construction': bool(overlaps),
            }
            cm = _construction_metrics(scored['anomaly_dates'], construction_days)
            row.update({
                'explained_rate': cm['explained_rate'],
                'unexplained_rate': cm['unexplained_rate'],
                'recall': cm['recall'],
            })
            window_rows.append(row)
            acc = accum[variant]
            acc['anomaly_count'] += int(scored['anomaly_count'])
            acc['scored_windows'] += int(scored['scored_windows'])
            acc['thresholds'].append(float(scored['threshold']))
            acc['anomaly_dates'].update(scored['anomaly_dates'])
            if variant != VARIANT_FF:
                if scored.get('val_points') is not None:
                    acc['val_points'].append(int(scored['val_points']))
                if scored.get('threshold_source'):
                    acc['threshold_sources'].append(scored['threshold_source'])

        if_rate = variants.get(VARIANT_IF, {}).get('anomaly_rate')
        xgb_rate = variants.get(VARIANT_XGB, {}).get('anomaly_rate')
        extra = ''
        if if_rate is not None:
            extra += f' IF={if_rate:.4f}'
        if xgb_rate is not None:
            extra += f' XGB={xgb_rate:.4f}'
        if overlaps:
            extra += ' [train∩construction]'
        print(
            f'[{sensor}] window {widx} ({source_tag}): '
            f'FF={variants[VARIANT_FF]["anomaly_rate"]:.4f} '
            f'LSTM-old={variants[VARIANT_LSTM_OLD]["anomaly_rate"]:.4f} '
            f'LSTM-new={variants[VARIANT_LSTM_NEW]["anomaly_rate"]:.4f}'
            f'{extra}'
        )

    mse_split = _sensor_mse_by_construction(
        pd.DataFrame(train_mse_rows) if train_mse_rows else None,
        sensor,
        construction_ranges,
        train_labels_by_window,
    )

    summary_rows: List[Dict[str, Any]] = []
    for variant, acc in accum.items():
        n = max(int(acc['scored_windows']), 1)
        dates = sorted(acc['anomaly_dates'])
        cm = _construction_metrics(dates, construction_days)
        row = {
            'sensor': sensor,
            'variant': variant,
            'anomaly_count': int(acc['anomaly_count']),
            'anomaly_rate': float(acc['anomaly_count']) / n if acc['scored_windows'] else 0.0,
            'threshold': float(np.mean(acc['thresholds'])) if acc['thresholds'] else None,
            'scored_windows': int(acc['scored_windows']),
            'windows': len(acc['thresholds']),
            'explained_rate': cm['explained_rate'],
            'unexplained_rate': cm['unexplained_rate'],
            'recall': cm['recall'],
            'construction_log': cm['construction_log'],
            'mse_during_construction': mse_split['mse_during_construction'],
            'mse_outside_construction': mse_split['mse_outside_construction'],
            'val_points': (
                float(np.mean(acc['val_points'])) if acc.get('val_points') else None
            ),
            'threshold_source': (
                max(set(acc['threshold_sources']), key=acc['threshold_sources'].count)
                if acc.get('threshold_sources') else None
            ),
        }
        summary_rows.append(row)
    return window_rows, summary_rows, stats, train_mse_rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Compare FF/LSTM thresholds from B27 artifacts (retrain only if missing)',
    )
    parser.add_argument(
        '--sensors',
        nargs='+',
        default=list(DEFAULT_SENSORS),
        help='Sensors to evaluate, or "all" for every Strain(n) with matching TT(n)',
    )
    parser.add_argument('--source', default=DEFAULT_SOURCE_ID)
    parser.add_argument('--scheme', default=DEFAULT_ROLLING_SCHEME)
    parser.add_argument('--ff-seq', type=int, default=5)
    parser.add_argument('--lstm-seq', type=int, default=LSTM_SEQUENCE_LENGTH)
    parser.add_argument('--max-windows', type=int, default=None)
    parser.add_argument('--force-retrain', action='store_true')
    parser.add_argument('--artifacts-dir', default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument('--construction-log', default=None)
    parser.add_argument(
        '--train-mse-csv',
        default=None,
        help='Per-sensor/window train MSE CSV (sensor,window_index,train_mse[,train_label]). '
             'If omitted, built from artifacts into results/train_mse_by_window.csv',
    )
    parser.add_argument(
        '--import-rolling',
        default=None,
        help='Seed artifacts from a saved B27 rolling job/result JSON',
    )
    parser.add_argument(
        '--out',
        default=os.path.join(_REPO, 'results', 'model_comparison.csv'),
    )
    parser.add_argument(
        '--out-windows',
        default=os.path.join(_REPO, 'results', 'model_comparison_windows.csv'),
    )
    parser.add_argument(
        '--out-by-variant',
        default=os.path.join(_REPO, 'results', 'model_comparison_by_variant.csv'),
        help='Sensor×variant detail (used for comparison plots)',
    )
    parser.add_argument(
        '--summary-variant',
        default=None,
        choices=list(VARIANT_ORDER),
        help='If set, primary CSV is one row/sensor for this variant only. '
             'Default: write all variants (incl. isolation_forest, xgboost_forecast) '
             'with a variant column.',
    )
    parser.add_argument(
        '--plots-dir',
        default=os.path.join(_REPO, 'results'),
        help='Directory for comparison PNG graphs',
    )
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args(argv)

    if args.import_rolling:
        import_rolling_payload(
            args.import_rolling,
            args.artifacts_dir,
            args.source,
            args.scheme,
            sensor=(
                None if (not args.sensors or args.sensors == ['all'])
                else args.sensors[0]
            ),
        )

    construction_path = _find_construction_log(args.construction_log)
    construction_days: Optional[Set[str]] = None
    construction_ranges: Optional[List[Tuple[pd.Timestamp, pd.Timestamp]]] = None
    if construction_path:
        try:
            construction_ranges = _load_construction_ranges(construction_path)
            construction_days = _ranges_to_day_set(construction_ranges)
            print(
                f'Construction log: {construction_path} '
                f'({len(construction_ranges)} ranges, {len(construction_days)} days)'
            )
        except Exception as exc:
            print(f'WARNING: construction log skipped ({exc})')
            construction_ranges = None
            construction_days = None
    else:
        print('No construction activity log found; skipping explained/unexplained/recall')

    df, meta, err = _prepare_dataframe(_BACKEND, args.source)
    if err:
        print(f'ERROR loading data: {err}', file=sys.stderr)
        return 1
    if df.empty:
        print('ERROR: empty dataframe', file=sys.stderr)
        return 1

    if len(args.sensors) == 1 and args.sensors[0].lower() == 'all':
        sensors = _list_all_strain_sensors(df)
        print(f'Using all sensors ({len(sensors)}): {", ".join(sensors)}')
    else:
        sensors = list(args.sensors)

    train_mse_path = _find_train_mse_csv(args.train_mse_csv)
    train_mse_lookup: Optional[Dict[Tuple[str, int], float]] = None
    default_train_mse_out = os.path.join(_REPO, 'results', 'train_mse_by_window.csv')
    if train_mse_path:
        try:
            train_mse_df = _load_train_mse_csv(train_mse_path)
            train_mse_lookup = {
                (str(r['sensor']), int(r['window_index'])): float(r['train_mse'])
                for _, r in train_mse_df.iterrows()
                if pd.notna(r['train_mse'])
            }
            print(f'Train MSE CSV: {train_mse_path} ({len(train_mse_lookup)} window rows)')
        except Exception as exc:
            print(f'WARNING: train MSE CSV skipped ({exc})')
            train_mse_lookup = None
    else:
        print(
            f'No train MSE CSV found; will derive mean lstm_train_mse from artifacts '
            f'and write {default_train_mse_out}'
        )

    print(
        f'Artifacts dir: {args.artifacts_dir} '
        f'(load if complete; train+save only when missing'
        f'{"; FORCE RETRAIN" if args.force_retrain else ""})'
    )

    all_windows: List[Dict[str, Any]] = []
    all_summary: List[Dict[str, Any]] = []
    all_train_mse: List[Dict[str, Any]] = []
    total_stats = {'loaded': 0, 'trained': 0, 'skipped': 0, 'sklearn_trained': 0}

    for sensor in sensors:
        print(f'\n=== {sensor} ===')
        try:
            wrows, srows, stats, tmrows = run_sensor_comparison(
                sensor, df, meta, construction_days,
                artifact_root=args.artifacts_dir,
                source=args.source,
                scheme_id=args.scheme,
                ff_seq=args.ff_seq,
                lstm_seq=args.lstm_seq,
                max_windows=args.max_windows,
                force_retrain=args.force_retrain,
                construction_ranges=construction_ranges,
                train_mse_lookup=train_mse_lookup,
            )
        except Exception as exc:
            print(f'ERROR on {sensor}: {exc}', file=sys.stderr)
            continue
        all_windows.extend(wrows)
        all_summary.extend(srows)
        all_train_mse.extend(tmrows)
        for k in total_stats:
            total_stats[k] += stats.get(k, 0)
        print(
            f'[{sensor}] artifacts loaded={stats["loaded"]} '
            f'trained={stats["trained"]} sklearn={stats.get("sklearn_trained", 0)} '
            f'skipped={stats["skipped"]}'
        )

    if not all_summary:
        print('No summary rows produced', file=sys.stderr)
        return 1

    if all_train_mse:
        tm_df = pd.DataFrame(all_train_mse)
        os.makedirs(os.path.dirname(os.path.abspath(default_train_mse_out)) or '.', exist_ok=True)
        tm_df.to_csv(default_train_mse_out, index=False)
        print(f'Wrote {default_train_mse_out}')

    by_variant_df = pd.DataFrame(all_summary)
    by_variant_cols = [
        'sensor', 'variant', 'anomaly_rate', 'threshold',
        'explained_rate', 'unexplained_rate', 'recall',
        'mse_during_construction', 'mse_outside_construction',
        'anomaly_count', 'scored_windows', 'windows',
        'val_points', 'threshold_source', 'construction_log',
    ]
    by_variant_df = by_variant_df[[c for c in by_variant_cols if c in by_variant_df.columns]]

    if args.summary_variant:
        primary = by_variant_df[by_variant_df['variant'] == args.summary_variant].copy()
        if primary.empty:
            primary = by_variant_df.drop_duplicates(subset=['sensor'], keep='first').copy()
        summary_df = primary[[
            'sensor', 'anomaly_rate', 'explained_rate', 'unexplained_rate', 'recall',
            'mse_during_construction', 'mse_outside_construction',
        ]].copy()
        summary_label = f'one row per sensor; variant={args.summary_variant}'
    else:
        # All variants (incl. isolation_forest / xgboost_forecast) with shared metric columns
        summary_df = by_variant_df[[
            'sensor', 'variant', 'anomaly_rate', 'explained_rate', 'unexplained_rate', 'recall',
            'mse_during_construction', 'mse_outside_construction',
        ]].copy()
        summary_label = 'one row per sensor×variant (all detectors)'

    if 'variant' in summary_df.columns:
        summary_df['_sidx'] = summary_df['sensor'].map(_sensor_idx)
        summary_df['_vidx'] = summary_df['variant'].map(
            {v: i for i, v in enumerate(VARIANT_ORDER)}
        )
        summary_df = summary_df.sort_values(['_sidx', '_vidx']).drop(
            columns=['_sidx', '_vidx']
        ).reset_index(drop=True)
    else:
        summary_df = summary_df.sort_values(
            'sensor', key=lambda s: s.map(_sensor_idx),
        ).reset_index(drop=True)

    print(f'\n=== Summary ({summary_label}) ===')
    with pd.option_context('display.max_columns', None, 'display.width', 140):
        print(summary_df.to_string(index=False))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    summary_df.to_csv(args.out, index=False)
    print(f'\nWrote {args.out}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out_by_variant)) or '.', exist_ok=True)
    by_variant_df.to_csv(args.out_by_variant, index=False)
    print(f'Wrote {args.out_by_variant}')

    windows_df = None
    if all_windows:
        windows_df = pd.DataFrame(all_windows)
        windows_df.to_csv(args.out_windows, index=False)
        print(f'Wrote {args.out_windows}')

    if not args.no_plots:
        try:
            paths = write_comparison_graphs(by_variant_df, windows_df, args.plots_dir)
            for p in paths:
                print(f'Wrote {p}')
        except Exception as exc:
            print(f'WARNING: could not write plots ({exc})', file=sys.stderr)

    print(
        f'\nTotals: loaded_artifacts={total_stats["loaded"]} '
        f'trained={total_stats["trained"]} '
        f'sklearn_trained={total_stats.get("sklearn_trained", 0)} '
        f'skipped={total_stats["skipped"]}'
    )
    print(
        'Notes:\n'
        '- model_comparison.csv includes isolation_forest + xgboost_forecast rows '
        '(unless --summary-variant is set).\n'
        '- explained/unexplained/recall use construction_log [date_start, date_end] inclusive.\n'
        '- mse_during/outside_construction = mean window train_mse where train_label overlaps '
        'any construction range vs not.\n'
        '- IF/XGB weights: results/b27_artifacts/.../isolation_forest_wNNNN.joblib, '
        'xgboost_wNNNN.joblib\n'
        '- Sensor×variant detail + plots: model_comparison_by_variant.csv'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
