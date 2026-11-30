"""
B27-only regime adaptation analysis (separate from /dataaaa-analysis 80/20 UI).

Trains feedforward/LSTM on first 80% (valid readings), scores and classifies the last 20%
holdout chronologically (same 80/20 split as Data Analysis).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from analysis.regime_adaptation import (
    RegimeAdaptationParams,
    StrainLevelParams,
    classify_mse_stream,
    classify_strain_level_stream,
    merge_lstm_events,
    merge_regime_results,
)
from etl.data_paths import load_analysis_dataframe, resolve_record_column
from model.autoencoder import (
    StrainAutoencoder,
    ff_feature_dim,
    ff_window_starts,
    set_seed,
    ff_align_to_block_ends,
)
from model.lstm_autoencoder import (
    LSTM_SEQUENCE_OVERLAP,
    StrainLSTMAutoencoder,
    lstm_pick_window_end_values,
    lstm_window_start_indices,
    pearson_r_strain_windows,
)

INVALID_TRAINING_VALUES = {-9999.0, -99999.0}
TRAIN_FRACTION = 0.8
RANDOM_SEED = 42
DEFAULT_SOURCE_ID = 'b27'
REGIME_SOURCE_IDS = frozenset({'b27', 'dataaaa1', 'm16', 'irontonnew_pier2'})
REGIME_FF_EPOCHS = 50
REGIME_LSTM_EPOCHS = 25
_PREPARED_CACHE: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


def _normalize_source_id(source_id: Optional[str]) -> str:
    sid = (source_id or DEFAULT_SOURCE_ID).strip().lower()
    if sid not in REGIME_SOURCE_IDS:
        raise ValueError(
            f'Unsupported source "{source_id}". Use one of: {", ".join(sorted(REGIME_SOURCE_IDS))}.'
        )
    return sid


def _sensor_idx(name: str) -> int:
    try:
        return int(name[name.find('(') + 1:name.find(')')])
    except Exception:
        return 9999


def _prepare_dataframe(
    base_dir: str,
    source_id: str = DEFAULT_SOURCE_ID,
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[str]]:
    source_id = _normalize_source_id(source_id)
    cache_key = (os.path.abspath(base_dir), source_id)
    with _CACHE_LOCK:
        cached = _PREPARED_CACHE.get(cache_key)
        if cached is not None:
            return cached['df'], cached['meta'], None

    df, _path, meta, load_error = load_analysis_dataframe(base_dir, source_id)
    if load_error:
        return pd.DataFrame(), meta or {}, load_error

    record_col = resolve_record_column(df.columns) or (
        'Record no' if 'Record no' in df.columns else None
    )
    if record_col is None:
        return pd.DataFrame(), meta or {}, 'Record number column not found in dataset.'

    timestamp_col = None
    for candidate in ['TIMESTAMP', 'Timestamp', 'timestamp', 'DateTime', 'datetime', 'Date', 'date']:
        if candidate in df.columns:
            timestamp_col = candidate
            break

    strain_cols = sorted(
        [c for c in df.columns if c.startswith('Strain(')],
        key=_sensor_idx,
    )
    temp_cols = sorted(
        [c for c in df.columns if c.startswith('TT(')],
        key=_sensor_idx,
    )
    if not strain_cols or not temp_cols:
        return pd.DataFrame(), meta or {}, 'Strain/Temperature columns not found in dataset.'

    numeric_cols = [record_col] + strain_cols + temp_cols
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[record_col]).copy()

    if timestamp_col is not None:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
        df = df.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)
    else:
        df = df.sort_values(record_col).reset_index(drop=True)
        df['__synthetic_timestamp__'] = pd.to_datetime(df[record_col], unit='s', origin='unix')
        timestamp_col = '__synthetic_timestamp__'

    df.attrs['record_col'] = record_col
    df.attrs['timestamp_col'] = timestamp_col
    df.attrs['strain_cols'] = strain_cols
    df.attrs['temp_cols'] = temp_cols
    with _CACHE_LOCK:
        _PREPARED_CACHE[cache_key] = {'df': df, 'meta': meta or {}}
    return df, meta or {}, None


def _score_full_timeline(
    model: StrainAutoencoder,
    strain_values: List[float],
    temp_values: List[float],
    sequence_length: int,
) -> Tuple[np.ndarray, List[str]]:
    """MSE per non-overlapping strain block (feedforward)."""
    sequences = model.prepare_sequences(strain_values, temp_values, sequence_length=sequence_length)
    if len(sequences) == 0:
        return np.array([]), []

    sequences_reshaped = sequences.reshape(-1, model.input_dim)
    sequences_scaled = model.scaler.transform(sequences_reshaped).reshape(sequences.shape)
    sequences_tensor = torch.FloatTensor(sequences_scaled).to(model.device)

    model.model.eval()
    with torch.no_grad():
        reconstructed = model.model(sequences_tensor)
        mse = torch.mean(torch.pow(sequences_tensor - reconstructed, 2), dim=1)
        mse_scores = mse.cpu().numpy()

    return mse_scores, sequences


def _reconstruct_feedforward_strain_timeline(
    model: StrainAutoencoder,
    strain_values: List[float],
    sequence_length: int,
    timestamps: Optional[List[str]] = None,
    temperature_values: Optional[List[float]] = None,
) -> Tuple[List[str], List[float]]:
    """Feedforward reconstruction on strided windows; strain averaged where windows overlap."""
    temp_values = temperature_values if temperature_values is not None else strain_values
    sequences = model.prepare_sequences(
        strain_values, temp_values, sequence_length=sequence_length,
    )
    if len(sequences) == 0:
        return [], []

    seq_len = int(sequence_length)
    starts = ff_window_starts(len(strain_values), seq_len, getattr(model, 'stride', 2))
    sequences_scaled = model.scale_windows(sequences)
    sequences_tensor = torch.FloatTensor(sequences_scaled).to(model.device)

    model.model.eval()
    with torch.no_grad():
        reconstructed = model.model(sequences_tensor)
        recon_np = reconstructed.cpu().numpy()

    recon_unscaled = model.unscale_windows(recon_np)
    n = len(strain_values)
    strain_sums = [0.0] * n
    counts = [0] * n
    for block_idx, start in enumerate(starts):
        if block_idx >= len(recon_unscaled):
            break
        for j in range(seq_len):
            idx = start + j
            if idx >= n:
                break
            strain_sums[idx] += float(recon_unscaled[block_idx, j])
            counts[idx] += 1
    out_ts: List[str] = []
    out_strain: List[float] = []
    for idx, count in enumerate(counts):
        if count <= 0:
            continue
        out_strain.append(strain_sums[idx] / count)
        if timestamps is not None and idx < len(timestamps):
            out_ts.append(timestamps[idx])
    return out_ts, out_strain


def _reconstruct_lstm_strain_timeline(
    model: StrainLSTMAutoencoder,
    strain_values: List[float],
    temp_values: List[float],
    sequence_length: int,
    timestamps: Optional[List[str]] = None,
    overlap: int = LSTM_SEQUENCE_OVERLAP,
) -> Tuple[List[str], List[float]]:
    """LSTM reconstruction (strided windows); strain channel averaged where windows overlap."""
    sequences = model.prepare_sequences(
        strain_values, temp_values, sequence_length=sequence_length, overlap=overlap,
    )
    if len(sequences) == 0:
        return [], []

    seq_len = int(sequence_length)
    starts = lstm_window_start_indices(len(strain_values), seq_len, overlap)
    sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])
    sequences_scaled = model.scaler.transform(sequences_reshaped).reshape(sequences.shape)
    sequences_tensor = torch.FloatTensor(sequences_scaled).to(model.device)

    model.model.eval()
    with torch.no_grad():
        reconstructed = model.model(sequences_tensor)
        recon_np = reconstructed.cpu().numpy()

    recon_unscaled = model.scaler.inverse_transform(
        recon_np.reshape(-1, recon_np.shape[-1]),
    ).reshape(recon_np.shape)

    n = len(strain_values)
    strain_sums = [0.0] * n
    counts = [0] * n
    for seq_idx, start in enumerate(starts):
        for j in range(seq_len):
            global_idx = start + j
            if global_idx >= n:
                break
            strain_sums[global_idx] += float(recon_unscaled[seq_idx, j, 0])
            counts[global_idx] += 1

    out_ts: List[str] = []
    out_strain: List[float] = []
    for idx in range(n):
        if counts[idx] > 0:
            out_strain.append(strain_sums[idx] / counts[idx])
            if timestamps is not None and idx < len(timestamps):
                out_ts.append(timestamps[idx])
    return out_ts, out_strain


def _score_full_timeline_lstm(
    model: StrainLSTMAutoencoder,
    strain_values: List[float],
    temp_values: List[float],
    sequence_length: int,
    return_pearson: bool = False,
):
    """LSTM MSE per sliding window (same windows as detect_anomalies).

    When ``return_pearson`` is True, also returns per-window Pearson r on the
    strain channel: corrcoef(true_window, recon_window)[0, 1].
    """
    sequences = model.prepare_sequences(strain_values, temp_values, sequence_length=sequence_length)
    if len(sequences) == 0:
        empty = np.array([])
        return (empty, empty) if return_pearson else empty

    sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])
    sequences_scaled = model.scaler.transform(sequences_reshaped).reshape(sequences.shape)
    sequences_tensor = torch.FloatTensor(sequences_scaled).to(model.device)

    model.model.eval()
    with torch.no_grad():
        reconstructed = model.model(sequences_tensor)
        mse = torch.mean(torch.pow(sequences_tensor - reconstructed, 2), dim=(1, 2))
        mse_np = mse.cpu().numpy()
        if not return_pearson:
            return mse_np
        pearson = pearson_r_strain_windows(
            sequences_tensor.cpu().numpy(), reconstructed.cpu().numpy(),
        )
        return mse_np, pearson


def _align_lstm_to_feedforward_timeline(
    ff_timestamps: List[str],
    lstm_block: Dict[str, Any],
) -> Dict[str, Any]:
    """Map LSTM MSE/flags onto feedforward timestamps for merged comparison."""
    lstm_ts = lstm_block.get('timestamps') or []
    lstm_mse = lstm_block.get('mse_scores') or []
    lstm_points = lstm_block.get('points') or []
    lstm_thr = float(lstm_block.get('initial_threshold', 0.0))
    by_ts = {t: i for i, t in enumerate(lstm_ts)}

    aligned_mse: List[Optional[float]] = []
    aligned_flag: List[bool] = []
    aligned_anomaly: List[bool] = []
    for t in ff_timestamps:
        i = by_ts.get(t)
        if i is None:
            aligned_mse.append(None)
            aligned_flag.append(False)
            aligned_anomaly.append(False)
            continue
        mse_val = float(lstm_mse[i])
        pt = lstm_points[i] if i < len(lstm_points) else {}
        aligned_mse.append(mse_val)
        aligned_flag.append(bool(pt.get('flag', False)))
        aligned_anomaly.append(mse_val > lstm_thr)

    return {
        'lstm_mse': aligned_mse,
        'lstm_flag': aligned_flag,
        'lstm_anomaly': aligned_anomaly,
        'lstm_threshold': lstm_thr,
        'aligned_point_count': int(sum(1 for m in aligned_mse if m is not None)),
    }


def _mse_regime_block(
    mse_scores: np.ndarray,
    aligned_ts: List[str],
    base_threshold: float,
) -> Dict[str, Any]:
    mse_list = [float(v) for v in mse_scores.tolist()]
    regime = classify_mse_stream(
        mse_list,
        aligned_ts,
        base_threshold,
        RegimeAdaptationParams(),
    )
    raw_flags = [p['mse'] > base_threshold for p in regime['points']]
    adapted_flags = [p['flag'] for p in regime['points']]
    return {
        'mse_scores': mse_list,
        'initial_threshold': base_threshold,
        'final_threshold': regime['final_threshold'],
        'threshold_history': regime['threshold_history'],
        'points': regime['points'],
        'events': regime['events'],
        'anomaly_point_count': int(sum(1 for f in raw_flags if f)),
        'raw_anomaly_count': int(sum(1 for f in raw_flags if f)),
        'adapted_anomaly_count': int(sum(1 for f in adapted_flags if f)),
        'flagged_point_count': int(sum(1 for f in adapted_flags if f)),
        'regime_change_count': int(sum(1 for e in regime['events'] if e['type'] == 'regime_change')),
        'regime_event_count': int(sum(1 for e in regime['events'] if e['type'] == 'regime_change')),
        'regime_return_count': int(sum(1 for e in regime['events'] if e['type'] == 'regime_return')),
        'sensor_fault_count': int(sum(1 for e in regime['events'] if e['type'] == 'sensor_fault')),
        'true_anomaly_count': int(sum(1 for p in regime['points'] if p['label'] == 'true_anomaly')),
        '_regime': regime,
        '_mse_list': mse_list,
    }


def _analyze_sensor(
    sensor_df: pd.DataFrame,
    record_col: str,
    timestamp_col: str,
    strain_col: str,
    temp_col: str,
    sequence_length: int = 6,
    epochs: int = REGIME_FF_EPOCHS,
    lstm_sequence_length: int = 12,
    lstm_hidden_dim: int = 24,
    lstm_epochs: int = REGIME_LSTM_EPOCHS,
) -> Dict[str, Any]:
    sensor_df = sensor_df.dropna(subset=[strain_col, temp_col, timestamp_col]).copy()
    if sensor_df.empty:
        return {'status': 'skipped', 'reason': 'No valid rows', 'sensor': strain_col}

    raw_strain = sensor_df[strain_col].astype(float).tolist()
    raw_temp = sensor_df[temp_col].astype(float).tolist()
    timestamps = sensor_df[timestamp_col].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()
    records = sensor_df[record_col].astype(float).tolist()

    total = len(raw_strain)
    min_points = max(10, sequence_length)

    if total < min_points:
        return {
            'status': 'skipped',
            'reason': 'Insufficient data',
            'sensor': strain_col,
            'total_points': total,
        }

    split_idx = int(total * TRAIN_FRACTION)
    test_points_count = total - split_idx
    if split_idx < min_points or test_points_count < min_points:
        return {
            'status': 'skipped',
            'reason': 'Insufficient data for 80/20 chronological split',
            'sensor': strain_col,
            'total_points': total,
            'split_index': split_idx,
        }

    train_slice_strain = raw_strain[:split_idx]
    train_slice_temp = raw_temp[:split_idx]
    test_strain = raw_strain[split_idx:]
    test_temp = raw_temp[split_idx:]
    test_timestamps = timestamps[split_idx:]
    test_records = records[split_idx:]

    filtered_train = [
        (s, t) for s, t in zip(train_slice_strain, train_slice_temp)
        if s not in INVALID_TRAINING_VALUES and t not in INVALID_TRAINING_VALUES
    ]
    train_strain = [p[0] for p in filtered_train]
    train_temp = [p[1] for p in filtered_train]

    if len(train_strain) < min_points:
        return {
            'status': 'skipped',
            'reason': 'Insufficient training data after removing invalid codes',
            'sensor': strain_col,
            'train_points': len(train_strain),
        }

    # --- Feedforward autoencoder (train 80%, score 20% holdout) ---
    set_seed(RANDOM_SEED)
    ff_model = StrainAutoencoder(input_dim=ff_feature_dim(sequence_length))
    ff_training = ff_model.fit(
        train_strain,
        train_temp,
        epochs=epochs,
        batch_size=128,
        sequence_length=sequence_length,
    )
    train_ff_mse_scores, _ = _score_full_timeline(
        ff_model, train_strain, train_temp, sequence_length
    )
    ff_mse_scores, _ = _score_full_timeline(
        ff_model, test_strain, test_temp, sequence_length
    )
    if len(ff_mse_scores) == 0:
        return {'status': 'skipped', 'reason': 'No feedforward scoring windows', 'sensor': strain_col}

    baseline = float(raw_strain[0]) if raw_strain else 0.0
    split_timestamp = timestamps[split_idx] if split_idx < len(timestamps) else None

    # Full timeline (original + overlap-averaged reconstructions, same timestamps)
    full_ts = timestamps
    full_strain = raw_strain
    full_temp = raw_temp
    full_records = records
    full_zeroed = [float(v - baseline) for v in full_strain]

    recon_ts, recon_strain = _reconstruct_feedforward_strain_timeline(
        ff_model,
        full_strain,
        sequence_length,
        timestamps=full_ts,
        temperature_values=full_temp,
    )

    # Test holdout only (for MSE scoring and model metrics)
    train_ts_source = timestamps[:len(train_strain)]
    test_ff_ts = ff_align_to_block_ends(test_timestamps, sequence_length, len(ff_mse_scores))
    test_aligned_strain = ff_align_to_block_ends(test_strain, sequence_length, len(ff_mse_scores))
    test_aligned_records = ff_align_to_block_ends(test_records, sequence_length, len(ff_mse_scores))
    test_zeroed_strain = [float(v - baseline) for v in test_aligned_strain]
    train_ff_ts = ff_align_to_block_ends(train_ts_source, sequence_length, len(train_ff_mse_scores))

    ff_block = _mse_regime_block(ff_mse_scores, test_ff_ts, float(ff_model.threshold))
    ff_block['model_type'] = 'feedforward'
    ff_block['sequence_length'] = sequence_length
    ff_block['train_loss'] = float(ff_training.get('loss', 0.0))
    ff_block['timestamps'] = test_ff_ts
    train_ff_block = _mse_regime_block(train_ff_mse_scores, train_ff_ts, float(ff_model.threshold))
    train_ff_block['model_type'] = 'feedforward_train'
    train_ff_block['sequence_length'] = sequence_length
    train_ff_block['timestamps'] = train_ff_ts

    # --- LSTM autoencoder ---
    lstm_min = max(10, lstm_sequence_length + 1)
    lstm_block: Optional[Dict[str, Any]] = None
    if len(train_strain) >= lstm_min:
        set_seed(RANDOM_SEED)
        lstm_model = StrainLSTMAutoencoder(seed=RANDOM_SEED, hidden_dim=int(lstm_hidden_dim))
        lstm_training = lstm_model.fit(
            train_strain,
            train_temp,
            epochs=lstm_epochs,
            batch_size=128,
            sequence_length=lstm_sequence_length,
        )
        lstm_mse_scores, lstm_pearson = _score_full_timeline_lstm(
            lstm_model, test_strain, test_temp, lstm_sequence_length, return_pearson=True,
        )
        if len(lstm_mse_scores) > 0:
            lstm_ts = lstm_pick_window_end_values(
                test_timestamps, lstm_sequence_length, LSTM_SEQUENCE_OVERLAP,
            )
            lstm_block = _mse_regime_block(
                lstm_mse_scores, lstm_ts, float(lstm_model.threshold)
            )
            lstm_block['model_type'] = 'lstm'
            lstm_block['sequence_length'] = lstm_sequence_length
            lstm_block['sequence_overlap'] = LSTM_SEQUENCE_OVERLAP
            lstm_block['hidden_dim'] = int(lstm_hidden_dim)
            lstm_block['train_loss'] = float(lstm_training.get('loss', 0.0))
            lstm_block['timestamps'] = lstm_ts
            finite_r = lstm_pearson[np.isfinite(lstm_pearson)] if len(lstm_pearson) else np.array([])
            lstm_block['pearson_r'] = [None if not np.isfinite(v) else float(v) for v in lstm_pearson]
            lstm_block['mean_test_pearson_r'] = float(np.mean(finite_r)) if len(finite_r) else None

    lstm_recon_ts: List[str] = []
    lstm_recon_strain: List[float] = []
    if lstm_block is not None and len(full_strain) >= lstm_sequence_length:
        lstm_recon_ts, lstm_recon_strain = _reconstruct_lstm_strain_timeline(
            lstm_model,
            full_strain,
            full_temp,
            lstm_sequence_length,
            timestamps=full_ts,
        )

    # --- Strain-level regime on full timeline; MSE regime on test holdout ---
    strain_regime_full = classify_strain_level_stream(
        full_zeroed,
        full_ts,
        StrainLevelParams(),
    )
    mse_regime = ff_block['_regime']
    regime_events = list(mse_regime.get('events', []))
    strain_regime_ts = {
        e.get('timestamp')
        for e in regime_events
        if e.get('type') == 'regime_change'
    }
    test_ts_to_mse = {t: float(m) for t, m in zip(test_ff_ts, ff_block['_mse_list'])}
    for ev in strain_regime_full.get('events', []):
        if ev.get('type') != 'regime_change':
            continue
        if ev.get('timestamp') in strain_regime_ts:
            continue
        regime_events.append({
            **ev,
            'mse': test_ts_to_mse.get(ev.get('timestamp')),
        })
    regime_points = mse_regime.get('points', [])
    strain_change_ts = {
        e.get('timestamp') for e in regime_events if e.get('type') == 'regime_change'
    }
    for pt in regime_points:
        if pt.get('timestamp') in strain_change_ts:
            pt['label'] = 'regime_change'
            pt['strain_regime'] = True
            pt['flag'] = False
            pt['suppressed'] = False
    regime = {
        **mse_regime,
        'points': regime_points,
        'events': regime_events,
    }
    ff_block.pop('_regime', None)
    ff_block.pop('_mse_list', None)

    raw_flags = [p['mse'] > ff_block['initial_threshold'] for p in regime['points']]
    adapted_flags = [p['flag'] for p in regime['points']]

    if lstm_block is not None:
        lstm_block.pop('_regime', None)
        lstm_block.pop('_mse_list', None)

    strain_level_regime_count = int(
        sum(1 for e in strain_regime_full.get('events', []) if e.get('type') == 'regime_change')
    )
    ts_to_full_strain = {t: float(s) for t, s in zip(full_ts, full_strain)}
    ts_to_full_zeroed = {t: float(s) for t, s in zip(full_ts, full_zeroed)}
    for ev in regime['events']:
        ts = ev.get('timestamp')
        if ts in ts_to_full_strain:
            ev['strain_raw'] = ts_to_full_strain[ts]
        if ts in ts_to_full_zeroed:
            ev['zeroed_strain'] = ts_to_full_zeroed[ts]

    merged_mse: Optional[Dict[str, Any]] = None
    all_events = list(regime['events'])
    if lstm_block is not None:
        alignment = _align_lstm_to_feedforward_timeline(test_ff_ts, lstm_block)
        ff_anomaly = [m > ff_block['initial_threshold'] for m in ff_block['mse_scores']]
        ff_flag = [bool(p.get('flag', False)) for p in regime['points']]
        lstm_anom = alignment['lstm_anomaly']
        lstm_flag = alignment['lstm_flag']
        both_anomaly = int(
            sum(
                1
                for i in range(len(test_ff_ts))
                if ff_anomaly[i] or lstm_anom[i]
            )
        )
        both_flagged = int(
            sum(1 for i in range(len(test_ff_ts)) if ff_flag[i] or lstm_flag[i])
        )
        both_agree_anomaly = int(
            sum(
                1
                for i in range(len(test_ff_ts))
                if ff_anomaly[i] and lstm_anom[i]
            )
        )
        merged_mse = {
            'timestamps': test_ff_ts,
            'feedforward_mse': ff_block['mse_scores'],
            'lstm_mse': alignment['lstm_mse'],
            'feedforward_threshold': ff_block['initial_threshold'],
            'lstm_threshold': alignment['lstm_threshold'],
            'both_anomaly_count': both_anomaly,
            'both_flagged_count': both_flagged,
            'both_agree_anomaly_count': both_agree_anomaly,
            'aligned_lstm_points': alignment['aligned_point_count'],
        }
        lstm_mse_by_ts = {
            t: float(m)
            for t, m in zip(lstm_block['timestamps'], lstm_block['mse_scores'])
        }
        all_events = merge_lstm_events(
            all_events,
            lstm_block.get('events', []),
            lstm_mse_by_ts,
        )
    for ev in all_events:
        ts = ev.get('timestamp')
        if ts in ts_to_full_strain and ev.get('strain_raw') is None:
            ev['strain_raw'] = ts_to_full_strain[ts]
        if ts in ts_to_full_zeroed and ev.get('zeroed_strain') is None:
            ev['zeroed_strain'] = ts_to_full_zeroed[ts]

    def _model_counts(block: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
        if block is None:
            return None
        return {
            'anomaly_points': block.get('anomaly_point_count', block.get('raw_anomaly_count', 0)),
            'flagged_points': block.get('flagged_point_count', block.get('adapted_anomaly_count', 0)),
            'regime_change_mse': block.get('regime_change_count', block.get('regime_event_count', 0)),
            'regime_return': block.get('regime_return_count', 0),
            'true_anomaly_points': block.get('true_anomaly_count', 0),
            'sensor_fault_events': block.get('sensor_fault_count', 0),
        }

    return {
        'status': 'ok',
        'sensor': strain_col,
        'temperature_sensor': temp_col,
        'total_points': total,
        'split_index': split_idx,
        'train_points': len(train_strain),
        'train_rows': split_idx,
        'test_points': test_points_count,
        'test_rows': test_points_count,
        'train_fraction': TRAIN_FRACTION,
        'scoring_set': 'test_holdout_20_percent',
        'train_timestamps': {
            'start': timestamps[0] if timestamps else None,
            'end': timestamps[split_idx - 1] if split_idx > 0 and timestamps else None,
        },
        'test_timestamps': {
            'start': test_timestamps[0] if test_timestamps else None,
            'end': test_timestamps[-1] if test_timestamps else None,
        },
        'sequence_length': sequence_length,
        'train_loss': ff_block['train_loss'],
        'initial_threshold': ff_block['initial_threshold'],
        'final_threshold': regime['final_threshold'],
        'baseline': baseline,
        'split_timestamp': split_timestamp,
        'full_timeline': {
            'timestamps': full_ts,
            'record_numbers': [float(v) for v in full_records],
            'strain_raw': [float(v) for v in full_strain],
            'strain_zeroed': full_zeroed,
            'temperature': [float(v) for v in full_temp],
            'reconstructed_strain': recon_strain,
            'reconstructed_strain_timestamps': recon_ts,
            'reconstructed_strain_lstm': lstm_recon_strain,
            'reconstructed_strain_lstm_timestamps': lstm_recon_ts,
            'point_count': len(full_ts),
        },
        'test': {
            'timestamps': test_ff_ts,
            'record_numbers': [float(v) for v in test_aligned_records],
            'strain_raw': [float(v) for v in test_aligned_strain],
            'strain_zeroed': test_zeroed_strain,
            'mse_scores': ff_block['mse_scores'],
            'threshold_history': regime['threshold_history'],
            'points': regime['points'],
            'merged_mse': merged_mse,
            'point_count': len(test_ff_ts),
        },
        'timestamps': full_ts,
        'record_numbers': [float(v) for v in full_records],
        'strain_raw': [float(v) for v in full_strain],
        'strain_zeroed': full_zeroed,
        'mse_scores': ff_block['mse_scores'],
        'test_mse_timestamps': test_ff_ts,
        'strain_regime_events': strain_regime_full.get('events', []),
        'threshold_history': regime['threshold_history'],
        'points': regime['points'],
        'events': all_events,
        'merged_mse': merged_mse,
        'raw_anomaly_count': int(sum(1 for f in raw_flags if f)),
        'adapted_anomaly_count': int(sum(1 for f in adapted_flags if f)),
        'regime_event_count': int(sum(1 for e in all_events if e['type'] == 'regime_change')),
        'regime_return_count': int(sum(1 for e in all_events if e['type'] == 'regime_return')),
        'sensor_fault_count': int(sum(1 for e in all_events if e['type'] == 'sensor_fault')),
        'true_anomaly_count': int(
            sum(1 for p in regime['points'] if p['label'] == 'true_anomaly')
        ),
        'strain_level_regime_count': strain_level_regime_count,
        'counts': {
            'feedforward': _model_counts(ff_block),
            'feedforward_train': _model_counts(train_ff_block),
            'lstm': _model_counts(lstm_block),
            'strain_level_regime_change': strain_level_regime_count,
            'combined_regime_change': int(
                sum(1 for e in all_events if e.get('type') == 'regime_change')
            ),
            'merged': (
                {
                    'both_anomaly_points': merged_mse['both_anomaly_count'],
                    'both_flagged_points': merged_mse['both_flagged_count'],
                    'both_agree_anomaly_points': merged_mse['both_agree_anomaly_count'],
                }
                if merged_mse
                else None
            ),
        },
        'models': {
            'feedforward': ff_block,
            'feedforward_train': train_ff_block,
            'lstm': lstm_block,
        },
    }


def list_b27_strain_sensors(
    base_dir: str,
    source_id: str = DEFAULT_SOURCE_ID,
) -> Dict[str, Any]:
    """Return strain sensor names (header read only — fast for dropdown)."""
    from etl.data_paths import resolve_analysis_csv

    try:
        source_id = _normalize_source_id(source_id)
    except ValueError as exc:
        return {'error': str(exc), 'source': source_id}

    csv_path, meta = resolve_analysis_csv(base_dir, source_id)
    if not csv_path:
        return {'error': f'CSV not found for source "{source_id}".', 'source': source_id}

    strain_cols: List[str] = []
    try:
        header = pd.read_csv(csv_path, nrows=0)
        header.columns = [str(c).strip().lstrip('\ufeff') for c in header.columns]
        strain_cols = sorted(
            [c for c in header.columns if str(c).startswith('Strain(')],
            key=_sensor_idx,
        )
    except Exception:
        strain_cols = []

    if not strain_cols:
        df, meta, err = _prepare_dataframe(base_dir, source_id)
        if err:
            return {'error': err, 'source': source_id}
        strain_cols = df.attrs.get('strain_cols', [])

    return {
        'source': source_id,
        'source_label': (meta or {}).get('label', source_id),
        'filename': (meta or {}).get('filename'),
        'sensors': strain_cols,
        'sensor_count': len(strain_cols),
    }


def run_b27_regime_adaptation(
    base_dir: str,
    sensor: Optional[str] = None,
    sequence_length: int = 6,
    source_id: str = DEFAULT_SOURCE_ID,
) -> Dict[str, Any]:
    """Run regime adaptation for one sensor on B27, dataaaa1, or M16."""
    try:
        source_id = _normalize_source_id(source_id)
    except ValueError as exc:
        return {'error': str(exc), 'source': source_id}

    if not sensor or not str(sensor).strip():
        listing = list_b27_strain_sensors(base_dir, source_id)
        return {
            'error': (
                'sensor is required (e.g. sensor=Strain(1)). '
                f'{source_id} has {listing.get("sensor_count", "?")} strain channels; '
                'running all at once exceeds proxy timeouts.'
            ),
            'available_sensors': listing.get('sensors', []),
            'source': source_id,
        }

    sensor = str(sensor).strip()
    df, meta, err = _prepare_dataframe(base_dir, source_id)
    if err:
        return {'error': err, 'source': source_id}

    record_col = df.attrs['record_col']
    timestamp_col = df.attrs['timestamp_col']
    strain_cols = df.attrs['strain_cols']
    temp_cols = df.attrs['temp_cols']
    temp_set = set(temp_cols)

    if sensor not in strain_cols:
        return {'error': f'Sensor {sensor} not found in {source_id}.', 'available': strain_cols}
    strain_cols = [sensor]

    sensors_out: List[Dict[str, Any]] = []
    for strain_col in strain_cols:
        idx = _sensor_idx(strain_col)
        temp_col = f'TT({idx})'
        if temp_col not in temp_set:
            continue
        cols = [record_col, timestamp_col, strain_col, temp_col]
        sensor_df = df[cols].copy()
        t0 = time.perf_counter()
        sensor_result = _analyze_sensor(
            sensor_df,
            record_col,
            timestamp_col,
            strain_col,
            temp_col,
            sequence_length=sequence_length,
        )
        sensor_result['processing_seconds'] = round(time.perf_counter() - t0, 2)
        sensors_out.append(sensor_result)

    processing_seconds = sensors_out[0].get('processing_seconds') if sensors_out else None
    return {
        'source': source_id,
        'source_label': meta.get('label', source_id),
        'filename': meta.get('filename'),
        'sensor': sensor,
        'processing_seconds': processing_seconds,
        'analysis': 'regime_adaptation',
        'train_test_split': '80% train / 20% test; full_timeline strain plots + test holdout MSE/metrics',
        'regime_detection': (
            'Feedforward + LSTM trained on first 80%; scored on last 20%; '
            'events = FF MSE + strain level + LSTM MSE on test window'
        ),
        'sensors': sensors_out,
    }
