"""
B27 rolling walk-forward: feedforward + LSTM autoencoders + Isolation Forest.

Train/test windows count only days that have valid readings; gap days are skipped
when measuring month/test length and are marked on the strain chart.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from analysis.b27_regime_service import (
    DEFAULT_SOURCE_ID,
    INVALID_TRAINING_VALUES,
    RANDOM_SEED,
    _normalize_source_id,
    _prepare_dataframe,
    _score_full_timeline,
    _score_full_timeline_lstm,
    _reconstruct_feedforward_strain_timeline,
    _reconstruct_lstm_strain_timeline,
    _sensor_idx,
    list_b27_strain_sensors,
)
from model.autoencoder import (
    StrainAutoencoder,
    FF_VAL_FRACTION,
    ff_feature_dim,
    set_seed,
    ff_align_to_block_ends,
)
from model.isolation_forest import StrainIsolationForest
from model.lstm_autoencoder import (
    LSTM_SEQUENCE_OVERLAP,
    LSTM_VAL_FRACTION,
    StrainLSTMAutoencoder,
    lstm_pick_window_end_values,
)

TRAIN_MONTHS = 2
TEST_DAYS = 15
DEFAULT_ROLLING_SCHEME = '2mo_15d'
WINDOW_BASIS = 'data_present_days'
DAYS_PER_MONTH = 30
# Window 0: train on initial block. Later windows: warm-start + fine-tune on previous test block only.
ROLLING_INITIAL_FF_EPOCHS = 80
ROLLING_INITIAL_LSTM_EPOCHS = 80
ROLLING_FINETUNE_EPOCHS = 30
# Primary LSTM seq (backward-compatible key models.lstm) plus comparison lengths.
LSTM_SEQUENCE_LENGTH = 12
LSTM_COMPARE_SEQUENCE_LENGTHS: Tuple[int, ...] = (6, 12, 25, 35, 48)
# 0 = do not merge nearby flags; each detection window is its own event.
ANOMALY_EVENT_MERGE_DAYS = 0.0


def _timestamp_to_pandas(value) -> Optional[pd.Timestamp]:
    ts = pd.to_datetime(value, errors='coerce')
    if pd.isna(ts):
        return None
    return pd.Timestamp(ts)


def merge_anomaly_events(
    timestamps: List[Any],
    merge_days: float = ANOMALY_EVENT_MERGE_DAYS,
) -> List[Dict[str, Any]]:
    """Cluster flagged detection times; a new event starts when the gap exceeds merge_days."""
    times = []
    for value in timestamps:
        parsed = _timestamp_to_pandas(value)
        if parsed is not None:
            times.append(parsed)
    times = sorted(set(times))
    if not times:
        return []
    gap = pd.Timedelta(days=float(merge_days))
    events: List[Dict[str, Any]] = []
    start = prev = times[0]
    n_flags = 1
    for stamp in times[1:]:
        if stamp - prev <= gap:
            n_flags += 1
            prev = stamp
        else:
            events.append({
                'start': start.strftime('%Y-%m-%d %H:%M:%S'),
                'end': prev.strftime('%Y-%m-%d %H:%M:%S'),
                'flagged_windows': n_flags,
            })
            start = prev = stamp
            n_flags = 1
    events.append({
        'start': start.strftime('%Y-%m-%d %H:%M:%S'),
        'end': prev.strftime('%Y-%m-%d %H:%M:%S'),
        'flagged_windows': n_flags,
    })
    return events


def _flagged_timestamps(points: Optional[List[Dict[str, Any]]]) -> List[Any]:
    return [p.get('timestamp') for p in (points or []) if p.get('flag')]


def _annotate_mse_block(block: Optional[Dict[str, Any]]) -> None:
    if not block:
        return
    events = merge_anomaly_events(_flagged_timestamps(block.get('points')))
    unique_flags = {
        str(_timestamp_to_pandas(ts))
        for ts in _flagged_timestamps(block.get('points'))
        if _timestamp_to_pandas(ts) is not None
    }
    block['flagged_window_count'] = len(unique_flags)
    block['event_count'] = len(events)
    block['events'] = events
    block['anomaly_event_merge_days'] = ANOMALY_EVENT_MERGE_DAYS
    block['anomaly_count'] = len(events)


def _collect_flagged_timestamps(windows: List[Dict[str, Any]], seq_key: Optional[str] = None) -> List[Any]:
    stamps: List[Any] = []
    for window in windows:
        models = window.get('models') or {}
        if seq_key is None:
            block = models.get('feedforward') or {}
        elif seq_key == 'isolation_forest':
            block = models.get('isolation_forest') or {}
        else:
            block = (models.get('lstm_by_seq') or {}).get(seq_key) or {}
            if not block and seq_key == str(LSTM_SEQUENCE_LENGTH):
                block = models.get('lstm') or {}
        stamps.extend(_flagged_timestamps(block.get('points')))
    return stamps


def annotate_rolling_event_counts(sensor_data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Annotate event counts (merge_days=0 → one event per flagged window)."""
    if not sensor_data or sensor_data.get('status') not in (None, 'ok'):
        return sensor_data
    ok_windows = [w for w in (sensor_data.get('windows') or []) if w.get('status') == 'ok']
    for window in ok_windows:
        models = window.get('models') or {}
        _annotate_mse_block(models.get('feedforward'))
        _annotate_mse_block(models.get('isolation_forest'))
        lstm_by_seq = models.get('lstm_by_seq') or {}
        for block in lstm_by_seq.values():
            _annotate_mse_block(block)
        if models.get('lstm') and models.get('lstm') not in lstm_by_seq.values():
            _annotate_mse_block(models.get('lstm'))
        zeroed = window.get('models_zeroed') or {}
        _annotate_mse_block(zeroed.get('feedforward'))
        _annotate_mse_block(zeroed.get('isolation_forest'))
        for block in (zeroed.get('lstm_by_seq') or {}).values():
            _annotate_mse_block(block)
        ff_block = models.get('feedforward') or {}
        if_block = models.get('isolation_forest') or {}
        lstm_block = models.get('lstm') or lstm_by_seq.get(str(LSTM_SEQUENCE_LENGTH)) or {}
        window['anomaly_count'] = int(ff_block.get('event_count') or 0)
        window['flagged_window_count'] = int(ff_block.get('flagged_window_count') or 0)
        window['if_anomaly_count'] = int(if_block.get('event_count') or 0)
        window['if_flagged_window_count'] = int(if_block.get('flagged_window_count') or 0)
        window['lstm_anomaly_count'] = int(lstm_block.get('event_count') or 0)
        window['lstm_flagged_window_count'] = int(lstm_block.get('flagged_window_count') or 0)
        window['lstm_anomaly_counts'] = {
            k: int(v.get('event_count') or 0) for k, v in lstm_by_seq.items()
        }
        window['lstm_flagged_window_counts'] = {
            k: int(v.get('flagged_window_count') or 0) for k, v in lstm_by_seq.items()
        }
        for row in window.get('lstm_seq_comparison') or []:
            key = str(row.get('sequence_length'))
            block = lstm_by_seq.get(key) or {}
            row['anomaly_count'] = int(block.get('event_count') or 0)
            row['flagged_window_count'] = int(block.get('flagged_window_count') or 0)
            row['event_count'] = int(block.get('event_count') or 0)

    ff_stamps = _collect_flagged_timestamps(ok_windows, None)
    ff_events = merge_anomaly_events(ff_stamps)
    sensor_data['feedforward_flagged_window_count'] = len({
        str(_timestamp_to_pandas(ts))
        for ts in ff_stamps
        if _timestamp_to_pandas(ts) is not None
    })
    sensor_data['feedforward_anomaly_count'] = len(ff_events)
    sensor_data['feedforward_events'] = ff_events

    if_stamps = _collect_flagged_timestamps(ok_windows, 'isolation_forest')
    if_events = merge_anomaly_events(if_stamps)
    sensor_data['isolation_forest_flagged_window_count'] = len({
        str(_timestamp_to_pandas(ts))
        for ts in if_stamps
        if _timestamp_to_pandas(ts) is not None
    })
    sensor_data['isolation_forest_anomaly_count'] = len(if_events)
    sensor_data['isolation_forest_events'] = if_events

    total_lstm_by_seq: Dict[str, int] = {}
    flagged_lstm_by_seq: Dict[str, int] = {}
    seqs = sensor_data.get('lstm_sequence_lengths') or list(LSTM_COMPARE_SEQUENCE_LENGTHS)
    for seq_len in seqs:
        key = str(seq_len)
        events = merge_anomaly_events(_collect_flagged_timestamps(ok_windows, key))
        total_lstm_by_seq[key] = len(events)
        flagged_lstm_by_seq[key] = len({
            str(_timestamp_to_pandas(ts))
            for ts in _collect_flagged_timestamps(ok_windows, key)
            if _timestamp_to_pandas(ts) is not None
        })
    primary_key = str(LSTM_SEQUENCE_LENGTH)
    sensor_data['lstm_anomaly_count_by_seq'] = total_lstm_by_seq
    sensor_data['lstm_flagged_window_count_by_seq'] = flagged_lstm_by_seq
    sensor_data['lstm_anomaly_count'] = int(total_lstm_by_seq.get(primary_key) or 0)
    sensor_data['lstm_flagged_window_count'] = int(flagged_lstm_by_seq.get(primary_key) or 0)
    sensor_data['anomaly_event_merge_days'] = ANOMALY_EVENT_MERGE_DAYS
    sensor_data['counts'] = {
        **(sensor_data.get('counts') or {}),
        'feedforward_anomalies_test': sensor_data['feedforward_anomaly_count'],
        'feedforward_flagged_windows_test': sensor_data['feedforward_flagged_window_count'],
        'isolation_forest_anomalies_test': sensor_data['isolation_forest_anomaly_count'],
        'isolation_forest_flagged_windows_test': sensor_data['isolation_forest_flagged_window_count'],
        'lstm_anomalies_test': sensor_data['lstm_anomaly_count'],
        'lstm_anomalies_by_seq': total_lstm_by_seq,
        'lstm_flagged_windows_by_seq': flagged_lstm_by_seq,
        'anomaly_event_merge_days': ANOMALY_EVENT_MERGE_DAYS,
    }
    return sensor_data

_SCHEME_ALIASES = {
    '1mo_5d_slide1d': '1mo_1d',
    '1mo_15d': '1mo_1d',
    '2mo_10d': '2mo_15d',
}

ROLLING_WINDOW_SCHEMES: Dict[str, Dict[str, Any]] = {
    '2mo_15d': {
        'id': '2mo_15d',
        'label': '2 months train + 15 days test (slide: drop oldest 15 when adding next 15)',
        'train_months': 2,
        'test_days': 15,
        'step_days': 15,
        'advance_mode': 'slide',
        'advance': (
            'train on initial 60 data-days, test next 15 days; '
            'next train drops the oldest 15 days and adds those 15 tested days '
            '(train stays ~60 days), then test the next 15 days, repeat'
        ),
    },
    '3mo_20d': {
        'id': '3mo_20d',
        'label': '3 months train + 20 days test (expand train after each test)',
        'train_months': 3,
        'test_days': 20,
        'step_days': None,
        'advance_mode': 'expand',
        'advance': (
            'train on initial 3 months, test 20 days and flag anomalies; '
            'next train adds that 20 days, then test the next 20 days, repeat'
        ),
    },
    '1mo_1d': {
        'id': '1mo_1d',
        'label': '1 month train + 1 day test (expand train after each test)',
        'train_months': 1,
        'test_days': 1,
        'step_days': None,
        'advance_mode': 'expand',
        'advance': (
            'train on initial 1 month, test 1 day and flag anomalies; '
            'next train adds that 1 day, then test the next 1 day, repeat'
        ),
    },
}


def _normalize_rolling_scheme(scheme_id: Optional[str]) -> str:
    sid = (scheme_id or DEFAULT_ROLLING_SCHEME).strip().lower()
    sid = _SCHEME_ALIASES.get(sid, sid)
    if sid not in ROLLING_WINDOW_SCHEMES:
        raise ValueError(
            f'Unsupported window_scheme "{scheme_id}". '
            f'Use one of: {", ".join(sorted(ROLLING_WINDOW_SCHEMES))}.'
        )
    return sid


def list_rolling_window_schemes() -> List[Dict[str, Any]]:
    return list(ROLLING_WINDOW_SCHEMES.values())


def _valid_sensor_frame(
    sensor_df: pd.DataFrame,
    strain_col: str,
    temp_col: str,
    timestamp_col: str,
) -> pd.DataFrame:
    """Rows with parseable timestamp and non-sentinel strain/temperature."""
    df = sensor_df.dropna(subset=[strain_col, temp_col, timestamp_col]).copy()
    if df.empty:
        return df
    strain = df[strain_col].astype(float)
    temp = df[temp_col].astype(float)
    ok = (~strain.isin(INVALID_TRAINING_VALUES)) & (~temp.isin(INVALID_TRAINING_VALUES))
    return df.loc[ok].sort_values(timestamp_col).reset_index(drop=True)


def _active_data_days(valid_df: pd.DataFrame, timestamp_col: str) -> List[pd.Timestamp]:
    if valid_df.empty:
        return []
    days = valid_df[timestamp_col].dt.normalize().drop_duplicates().sort_values()
    return [pd.Timestamp(d) for d in days]


def _find_gap_regions(
    active_day_set: Set[Any],
    range_start: pd.Timestamp,
    range_end: pd.Timestamp,
) -> List[Dict[str, str]]:
    """Calendar days in [range_start, range_end] with no valid readings."""
    gaps: List[Dict[str, str]] = []
    cursor = pd.Timestamp(range_start).normalize()
    end = pd.Timestamp(range_end).normalize()
    gap_start: Optional[pd.Timestamp] = None

    while cursor <= end:
        if cursor.date() not in active_day_set:
            if gap_start is None:
                gap_start = cursor
        elif gap_start is not None:
            gap_end = cursor - pd.Timedelta(days=1)
            gaps.append({
                'type': 'gap',
                'x0': gap_start.strftime('%Y-%m-%d 00:00:00'),
                'x1': (gap_end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).strftime(
                    '%Y-%m-%d %H:%M:%S'
                ),
            })
            gap_start = None
        cursor += pd.Timedelta(days=1)

    if gap_start is not None:
        gaps.append({
            'type': 'gap',
            'x0': gap_start.strftime('%Y-%m-%d 00:00:00'),
            'x1': (end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).strftime(
                '%Y-%m-%d %H:%M:%S'
            ),
        })
    return gaps


def _rows_for_active_days(
    valid_df: pd.DataFrame,
    timestamp_col: str,
    day_set: Set[pd.Timestamp],
) -> pd.DataFrame:
    if not day_set:
        return valid_df.iloc[0:0]
    normalized = valid_df[timestamp_col].dt.normalize()
    return valid_df.loc[normalized.isin(day_set)]


def _day_range_label(active_days: List[pd.Timestamp], start_idx: int, end_idx: int) -> str:
    if start_idx >= end_idx or start_idx >= len(active_days):
        return '—'
    d0 = active_days[start_idx]
    d1 = active_days[end_idx - 1]
    count = end_idx - start_idx
    return f'{count} data-days ({d0.strftime("%Y-%m-%d")} → {d1.strftime("%Y-%m-%d")})'


def _filter_valid_pairs(strain: List[float], temp: List[float]) -> Tuple[List[float], List[float]]:
    pairs = [
        (s, t)
        for s, t in zip(strain, temp)
        if s not in INVALID_TRAINING_VALUES and t not in INVALID_TRAINING_VALUES
    ]
    if not pairs:
        return [], []
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _mse_simple_block(
    mse_scores: np.ndarray,
    aligned_ts: List[str],
    threshold: float,
    model_type: str,
) -> Dict[str, Any]:
    """Score test MSE with the threshold active for this window (no regime adaptation)."""
    mse_list = [float(v) for v in mse_scores.tolist()]
    thr = float(threshold)
    points: List[Dict[str, Any]] = []
    for idx, (score, ts) in enumerate(zip(mse_list, aligned_ts)):
        flagged = score > thr
        points.append({
            'index': idx,
            'timestamp': ts,
            'mse': score,
            'flag': flagged,
            'label': 'anomaly' if flagged else 'normal',
            'threshold': thr,
        })
    anomaly_count = int(sum(1 for p in points if p['flag']))
    return {
        'mse_scores': mse_list,
        'threshold': thr,
        'initial_threshold': thr,
        'final_threshold': thr,
        'threshold_history': [thr] * len(mse_list),
        'points': points,
        'events': [],
        'anomaly_count': anomaly_count,
        'model_type': model_type,
        'timestamps': aligned_ts,
    }


def _run_window(
    window_index: int,
    train_label: str,
    test_label: str,
    train_strain: List[float],
    train_temp: List[float],
    test_strain: List[float],
    test_temp: List[float],
    test_timestamps: List[str],
    test_records: List[float],
    test_days: int = TEST_DAYS,
    sequence_length: int = 6,
    lstm_sequence_lengths: Tuple[int, ...] = LSTM_COMPARE_SEQUENCE_LENGTHS,
    lstm_hidden_dim: int = 24,
    strain_baseline: Optional[float] = None,
    ff_model: Optional[StrainAutoencoder] = None,
    lstm_models: Optional[Dict[int, StrainLSTMAutoencoder]] = None,
    if_model: Optional[StrainIsolationForest] = None,
    finetune_strain: Optional[List[float]] = None,
    finetune_temp: Optional[List[float]] = None,
    warm_start: bool = False,
) -> Tuple[Dict[str, Any], Optional[StrainAutoencoder], Dict[int, StrainLSTMAutoencoder]]:
    if lstm_models is None:
        lstm_models = {}

    if strain_baseline is not None:
        base = float(strain_baseline)
        train_strain = [float(s - base) for s in train_strain]
        test_strain = [float(s - base) for s in test_strain]
        if finetune_strain is not None:
            finetune_strain = [float(s - base) for s in finetune_strain]

    min_points = max(10, sequence_length)
    train_strain, train_temp = _filter_valid_pairs(train_strain, train_temp)
    test_strain_f, test_temp_f = _filter_valid_pairs(test_strain, test_temp)

    fit_strain = finetune_strain if finetune_strain is not None else train_strain
    fit_temp = finetune_temp if finetune_temp is not None else train_temp
    fit_strain, fit_temp = _filter_valid_pairs(fit_strain, fit_temp)

    if len(train_strain) < min_points or len(test_strain_f) < min_points:
        return {
            'window_index': window_index,
            'status': 'skipped',
            'reason': 'Insufficient valid points in train or test window',
            'train_label': train_label,
            'test_label': test_label,
        }, ff_model, lstm_models, if_model

    if len(fit_strain) < min_points:
        return {
            'window_index': window_index,
            'status': 'skipped',
            'reason': 'Insufficient valid points in fine-tune window',
            'train_label': train_label,
            'test_label': test_label,
        }, ff_model, lstm_models, if_model

    training_mode = 'finetune' if warm_start and ff_model is not None else 'initial'
    ff_epochs = ROLLING_FINETUNE_EPOCHS if training_mode == 'finetune' else ROLLING_INITIAL_FF_EPOCHS
    lstm_epochs = ROLLING_FINETUNE_EPOCHS if training_mode == 'finetune' else ROLLING_INITIAL_LSTM_EPOCHS

    if float(FF_VAL_FRACTION) <= 0.0:
        ff_val_kwargs = {'val_fraction': 0.0}
    else:
        ff_explicit_val = (
            warm_start
            and finetune_strain is not None
            and finetune_temp is not None
            and len(finetune_strain) >= max(10, sequence_length + 1)
        )
        if ff_explicit_val:
            ff_val_kwargs = {
                'val_strain': finetune_strain,
                'val_temp': finetune_temp,
                'val_fraction': float(FF_VAL_FRACTION),
            }
        else:
            ff_val_kwargs = {'val_fraction': float(FF_VAL_FRACTION)}

    if ff_model is None:
        set_seed(RANDOM_SEED)
        ff_model = StrainAutoencoder(input_dim=ff_feature_dim(sequence_length))
        ff_training = ff_model.fit(
            fit_strain,
            fit_temp,
            epochs=ff_epochs,
            batch_size=128,
            sequence_length=sequence_length,
            **ff_val_kwargs,
        )
    else:
        ff_training = ff_model.continue_fit(
            fit_strain,
            fit_temp,
            epochs=ff_epochs,
            batch_size=128,
            sequence_length=sequence_length,
            **ff_val_kwargs,
        )

    ff_mse_scores, _ = _score_full_timeline(
        ff_model, test_strain_f, test_temp_f, sequence_length
    )
    if len(ff_mse_scores) == 0:
        return {
            'window_index': window_index,
            'status': 'skipped',
            'reason': 'No feedforward scoring windows',
            'train_label': train_label,
            'test_label': test_label,
        }, ff_model, lstm_models, if_model

    test_ff_ts = ff_align_to_block_ends(test_timestamps, sequence_length, len(ff_mse_scores))
    test_aligned_records = ff_align_to_block_ends(test_records, sequence_length, len(ff_mse_scores))

    ff_block = _mse_simple_block(
        ff_mse_scores, test_ff_ts, float(ff_model.threshold), 'feedforward',
    )

    if if_model is None:
        if_model = StrainIsolationForest(sequence_length=sequence_length, seed=RANDOM_SEED)
    if_training = if_model.fit(
        train_strain,
        train_temp,
        sequence_length=sequence_length,
        **ff_val_kwargs,
    )
    if_raw_scores = if_model.score_series(test_strain_f, test_temp_f, sequence_length)
    if_ts = ff_align_to_block_ends(test_timestamps, sequence_length, len(if_raw_scores))
    # Invert sklearn scores so higher = more anomalous (same flag rule as MSE).
    if_block = _mse_simple_block(
        -np.asarray(if_raw_scores, dtype=float),
        if_ts,
        float(-if_model.threshold) if if_model.threshold is not None else 0.0,
        'isolation_forest',
    )
    if_block['train_loss'] = float(if_training.get('loss', 0.0))
    if_block['threshold_source'] = if_training.get('threshold_source')
    if_block['split_mode'] = if_training.get('split_mode')
    if_block['raw_if_threshold'] = float(if_model.threshold) if if_model.threshold is not None else None

    lstm_by_seq: Dict[str, Any] = {}
    for seq_len in lstm_sequence_lengths:
        seq_len = int(seq_len)
        lstm_min = max(10, seq_len + 1)
        # Learn on the full train window (e.g. ~60 days); hold out val for threshold.
        lstm_train_strain = train_strain
        lstm_train_temp = train_temp
        if len(lstm_train_strain) < lstm_min:
            continue

        if float(LSTM_VAL_FRACTION) <= 0.0:
            val_kwargs = {'val_fraction': 0.0}
        else:
            explicit_val = (
                warm_start
                and finetune_strain is not None
                and finetune_temp is not None
                and len(finetune_strain) >= lstm_min
            )
            if explicit_val:
                val_fraction = float(np.clip(len(finetune_strain) / max(len(lstm_train_strain), 1), 0.15, 0.30))
                val_kwargs = {
                    'val_strain': finetune_strain,
                    'val_temp': finetune_temp,
                    'val_fraction': val_fraction,
                }
            else:
                val_kwargs = {'val_fraction': float(LSTM_VAL_FRACTION)}

        model = lstm_models.get(seq_len)
        if model is None:
            set_seed(RANDOM_SEED)
            model = StrainLSTMAutoencoder(seed=RANDOM_SEED, hidden_dim=int(lstm_hidden_dim))
            lstm_training = model.fit(
                lstm_train_strain,
                lstm_train_temp,
                epochs=lstm_epochs,
                batch_size=128,
                sequence_length=seq_len,
                **val_kwargs,
            )
            lstm_models[seq_len] = model
        else:
            lstm_training = model.continue_fit(
                lstm_train_strain,
                lstm_train_temp,
                epochs=lstm_epochs,
                batch_size=128,
                sequence_length=seq_len,
                **val_kwargs,
            )
        lstm_mse_scores, lstm_pearson = _score_full_timeline_lstm(
            model, test_strain_f, test_temp_f, seq_len, return_pearson=True,
        )
        if len(lstm_mse_scores) == 0:
            continue
        lstm_ts = lstm_pick_window_end_values(
            test_timestamps, seq_len, LSTM_SEQUENCE_OVERLAP,
        )
        block = _mse_simple_block(
            lstm_mse_scores, lstm_ts, float(model.threshold), 'lstm',
        )
        block['train_loss'] = float(lstm_training.get('loss', 0.0))
        block['sequence_length'] = seq_len
        block['threshold_source'] = lstm_training.get('threshold_source')
        block['split_mode'] = lstm_training.get('split_mode')
        # fit() threshold stats (validation MSE)
        mean_mse = lstm_training.get('mean_mse', lstm_training.get('val_mse_mean'))
        std_mse = lstm_training.get('std_mse', lstm_training.get('val_mse_std'))
        block['mean_mse'] = float(mean_mse) if mean_mse is not None else None
        block['std_mse'] = float(std_mse) if std_mse is not None else None
        # detect_anomalies()-style test stats from scored windows
        block['mean_test_mse'] = float(np.mean(lstm_mse_scores)) if len(lstm_mse_scores) else None
        block['max_test_mse'] = float(np.max(lstm_mse_scores)) if len(lstm_mse_scores) else None
        finite_r = lstm_pearson[np.isfinite(lstm_pearson)] if len(lstm_pearson) else np.array([])
        block['pearson_r'] = [None if not np.isfinite(v) else float(v) for v in lstm_pearson]
        block['mean_test_pearson_r'] = float(np.mean(finite_r)) if len(finite_r) else None
        for idx, point in enumerate(block.get('points') or []):
            if idx < len(lstm_pearson):
                val = lstm_pearson[idx]
                point['pearson_r'] = None if not np.isfinite(val) else float(val)
        lstm_by_seq[str(seq_len)] = block

    lstm_seq_comparison = []
    for seq_key in [str(s) for s in lstm_sequence_lengths]:
        b = lstm_by_seq.get(seq_key)
        if not b:
            continue
        lstm_seq_comparison.append({
            'sequence_length': int(b.get('sequence_length', seq_key)),
            'mean_mse': b.get('mean_mse'),
            'std_mse': b.get('std_mse'),
            'threshold': b.get('threshold'),
            'mean_test_mse': b.get('mean_test_mse'),
            'max_test_mse': b.get('max_test_mse'),
            'mean_test_pearson_r': b.get('mean_test_pearson_r'),
            'anomaly_count': b.get('anomaly_count'),
        })

    if lstm_seq_comparison:
        print(
            f'LSTM seq comparison (window {window_index}, '
            f'train={train_label}, test={test_label}):'
        )
        print(
            f"{'seq':>5}  {'mean_mse':>12}  {'std_mse':>12}  {'threshold':>12}  "
            f"{'mean_test_mse':>14}  {'max_test_mse':>12}  {'pearson_r':>10}  {'anomaly_count':>13}"
        )
        for row in lstm_seq_comparison:
            print(
                f"{row['sequence_length']:>5}  "
                f"{float(row['mean_mse'] or 0):>12.6f}  "
                f"{float(row['std_mse'] or 0):>12.6f}  "
                f"{float(row['threshold'] or 0):>12.6f}  "
                f"{float(row['mean_test_mse'] or 0):>14.6f}  "
                f"{float(row['max_test_mse'] or 0):>12.6f}  "
                f"{float(row['mean_test_pearson_r'] or 0):>10.4f}  "
                f"{int(row['anomaly_count'] or 0):>13d}"
            )

    primary_key = str(LSTM_SEQUENCE_LENGTH)
    lstm_block = lstm_by_seq.get(primary_key) or (
        next(iter(lstm_by_seq.values()), None) if lstm_by_seq else None
    )

    ff_anomalies = int(ff_block.get('anomaly_count', 0))
    if_anomalies = int(if_block.get('anomaly_count', 0))
    lstm_anomalies = int(lstm_block.get('anomaly_count', 0)) if lstm_block else 0
    lstm_anomaly_counts = {
        k: int(v.get('anomaly_count', 0)) for k, v in lstm_by_seq.items()
    }

    return {
        'window_index': window_index,
        'status': 'ok',
        'train_label': train_label,
        'test_label': test_label,
        'training_mode': training_mode,
        'training_epochs': ff_epochs,
        'lstm_training_epochs': lstm_epochs if lstm_block else None,
        'lstm_sequence_lengths': [int(k) for k in lstm_by_seq.keys()],
        'lstm_seq_comparison': lstm_seq_comparison,
        'finetune_points': len(fit_strain),
        'train_months': [train_label],
        'test_month': test_label,
        'test_period': {
            'label': test_label,
            'start': test_ff_ts[0] if test_ff_ts else None,
            'end': test_ff_ts[-1] if test_ff_ts else None,
            'point_count': len(test_ff_ts),
            'days': test_days,
        },
        'train_points': len(train_strain),
        'test_points': len(test_strain_f),
        'train_loss': float(ff_training.get('loss', 0.0)),
        'initial_threshold': ff_block['initial_threshold'],
        'final_threshold': ff_block['final_threshold'],
        'lstm_initial_threshold': (
            float(lstm_block['initial_threshold']) if lstm_block else None
        ),
        'lstm_final_threshold': (
            float(lstm_block['final_threshold']) if lstm_block else None
        ),
        'anomaly_count': ff_anomalies,
        'if_anomaly_count': if_anomalies,
        'if_initial_threshold': if_block.get('initial_threshold'),
        'lstm_anomaly_count': lstm_anomalies,
        'lstm_anomaly_counts': lstm_anomaly_counts,
        'events': [],
        'models': {
            'feedforward': ff_block,
            'isolation_forest': if_block,
            'lstm': lstm_block,
            'lstm_by_seq': lstm_by_seq,
        },
        'test_timestamps': test_ff_ts,
        'test_record_numbers': [float(v) for v in test_aligned_records],
    }, ff_model, lstm_models, if_model


def _analyze_sensor_rolling(
    sensor_df: pd.DataFrame,
    record_col: str,
    timestamp_col: str,
    strain_col: str,
    temp_col: str,
    sequence_length: int = 6,
    window_scheme: str = DEFAULT_ROLLING_SCHEME,
    include_zeroed: bool = False,
    lstm_hidden_dim: int = 24,
) -> Dict[str, Any]:
    scheme = ROLLING_WINDOW_SCHEMES[window_scheme]
    train_months = int(scheme['train_months'])
    test_days = int(scheme['test_days'])
    step_days = scheme.get('step_days')
    advance_mode = scheme.get('advance_mode', 'nonoverlap')
    initial_train_active_days = train_months * DAYS_PER_MONTH

    valid_df = _valid_sensor_frame(sensor_df, strain_col, temp_col, timestamp_col)
    if valid_df.empty:
        return {'status': 'skipped', 'reason': 'No valid rows', 'sensor': strain_col}

    ts_col = valid_df[timestamp_col]
    data_start = ts_col.min()
    data_end = ts_col.max()
    if pd.isna(data_start) or pd.isna(data_end):
        return {'status': 'skipped', 'reason': 'No valid timestamps', 'sensor': strain_col}

    active_days = _active_data_days(valid_df, timestamp_col)
    active_day_set = {d.date() for d in active_days}
    min_active_days = initial_train_active_days + test_days
    if len(active_days) < min_active_days:
        return {
            'status': 'skipped',
            'reason': (
                f'Need at least {initial_train_active_days} train data-days '
                f'+ {test_days} test data-days '
                f'({min_active_days} days with valid readings; have {len(active_days)})'
            ),
            'sensor': strain_col,
            'window_scheme': window_scheme,
        }

    gap_regions = _find_gap_regions(active_day_set, data_start, data_end)

    raw_strain = valid_df[strain_col].astype(float).tolist()
    raw_temp = valid_df[temp_col].astype(float).tolist()
    timestamps = valid_df[timestamp_col].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()
    records = valid_df[record_col].astype(float).tolist()
    baseline = float(raw_strain[0]) if raw_strain else 0.0

    full_ts = timestamps
    full_strain = raw_strain
    full_temp = raw_temp
    full_zeroed = [float(v - baseline) for v in full_strain]

    windows_out: List[Dict[str, Any]] = []

    window_index = 0
    min_points = max(10, sequence_length)
    ff_model: Optional[StrainAutoencoder] = None
    lstm_models: Dict[int, StrainLSTMAutoencoder] = {}
    if_model: Optional[StrainIsolationForest] = None
    ff_model_zeroed: Optional[StrainAutoencoder] = None
    lstm_models_zeroed: Dict[int, StrainLSTMAutoencoder] = {}
    if_model_zeroed: Optional[StrainIsolationForest] = None
    last_test_day_set: Optional[Set[pd.Timestamp]] = None

    while True:
        if advance_mode == 'expand':
            train_active_count = initial_train_active_days + window_index * test_days
            test_start_idx = train_active_count
            test_end_idx = test_start_idx + test_days
            if test_end_idx > len(active_days):
                break

            train_day_set = set(active_days[0:train_active_count])
            test_day_set = set(active_days[test_start_idx:test_end_idx])
            train_label = _day_range_label(active_days, 0, train_active_count)
            if window_index == 0:
                train_label = (
                    f'{train_months} mo = {initial_train_active_days} data-days '
                    f'({active_days[0].strftime("%Y-%m-%d")} → '
                    f'{active_days[train_active_count - 1].strftime("%Y-%m-%d")})'
                )
            else:
                extra = window_index * test_days
                train_label = (
                    f'{initial_train_active_days} + {extra} tested data-days '
                    f'({active_days[0].strftime("%Y-%m-%d")} → '
                    f'{active_days[train_active_count - 1].strftime("%Y-%m-%d")})'
                )
            test_label = _day_range_label(active_days, test_start_idx, test_end_idx)
        elif advance_mode == 'slide':
            # Fixed-length train: after 60-day initial learn, drop oldest test_days
            # when the next test block is folded into training.
            step = int(step_days) if step_days else test_days
            train_start_idx = window_index * step
            train_end_idx = train_start_idx + initial_train_active_days
            test_start_idx = train_end_idx
            test_end_idx = test_start_idx + test_days
            if test_end_idx > len(active_days):
                break

            train_day_set = set(active_days[train_start_idx:train_end_idx])
            test_day_set = set(active_days[test_start_idx:test_end_idx])
            if window_index == 0:
                train_label = (
                    f'{train_months} mo = {initial_train_active_days} data-days '
                    f'({active_days[train_start_idx].strftime("%Y-%m-%d")} → '
                    f'{active_days[train_end_idx - 1].strftime("%Y-%m-%d")})'
                )
            else:
                train_label = (
                    f'slide {initial_train_active_days} data-days '
                    f'(dropped oldest {step}; '
                    f'{active_days[train_start_idx].strftime("%Y-%m-%d")} → '
                    f'{active_days[train_end_idx - 1].strftime("%Y-%m-%d")})'
                )
            test_label = _day_range_label(active_days, test_start_idx, test_end_idx)
        else:
            train_start_idx = window_index * (initial_train_active_days + test_days)
            train_end_idx = train_start_idx + initial_train_active_days
            test_start_idx = train_end_idx
            test_end_idx = test_start_idx + test_days
            if test_end_idx > len(active_days):
                break

            train_day_set = set(active_days[train_start_idx:train_end_idx])
            test_day_set = set(active_days[test_start_idx:test_end_idx])
            train_label = _day_range_label(active_days, train_start_idx, train_end_idx)
            test_label = _day_range_label(active_days, test_start_idx, test_end_idx)

        train_rows = _rows_for_active_days(valid_df, timestamp_col, train_day_set)
        test_rows = _rows_for_active_days(valid_df, timestamp_col, test_day_set)

        if len(train_rows) < min_points or len(test_rows) < min_points:
            windows_out.append({
                'window_index': window_index,
                'status': 'skipped',
                'reason': 'Insufficient valid points in train or test window',
                'train_label': train_label,
                'test_label': test_label,
            })
            window_index += 1
            continue

        if advance_mode in ('expand', 'slide') and window_index > 0 and last_test_day_set:
            finetune_rows = _rows_for_active_days(valid_df, timestamp_col, last_test_day_set)
            warm_start = True
        else:
            finetune_rows = train_rows
            warm_start = False

        window_kwargs = dict(
            window_index=window_index,
            train_label=train_label,
            test_label=test_label,
            train_strain=train_rows[strain_col].astype(float).tolist(),
            train_temp=train_rows[temp_col].astype(float).tolist(),
            test_strain=test_rows[strain_col].astype(float).tolist(),
            test_temp=test_rows[temp_col].astype(float).tolist(),
            test_timestamps=test_rows[timestamp_col].dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            test_records=test_rows[record_col].astype(float).tolist(),
            test_days=test_days,
            sequence_length=sequence_length,
            lstm_sequence_lengths=LSTM_COMPARE_SEQUENCE_LENGTHS,
            finetune_strain=finetune_rows[strain_col].astype(float).tolist(),
            finetune_temp=finetune_rows[temp_col].astype(float).tolist(),
            warm_start=warm_start,
            ff_model=ff_model,
            lstm_models=lstm_models,
            if_model=if_model,
            lstm_hidden_dim=int(lstm_hidden_dim),
        )

        result, ff_model, lstm_models, if_model = _run_window(**window_kwargs)

        if include_zeroed:
            zeroed_kwargs = {
                **window_kwargs,
                'strain_baseline': baseline,
                'ff_model': ff_model_zeroed,
                'lstm_models': lstm_models_zeroed,
                'if_model': if_model_zeroed,
            }
            zeroed_result, ff_model_zeroed, lstm_models_zeroed, if_model_zeroed = _run_window(
                **zeroed_kwargs,
            )
            if result.get('status') == 'ok' and zeroed_result.get('status') == 'ok':
                result['models_zeroed'] = zeroed_result.get('models')
                result['zeroed_anomaly_count'] = zeroed_result.get('anomaly_count', 0)
                result['zeroed_lstm_anomaly_count'] = zeroed_result.get('lstm_anomaly_count', 0)
                result['zeroed_lstm_anomaly_counts'] = zeroed_result.get('lstm_anomaly_counts', {})
                result['zeroed_initial_threshold'] = zeroed_result.get('initial_threshold')
                result['zeroed_lstm_initial_threshold'] = zeroed_result.get('lstm_initial_threshold')

        if result.get('status') == 'ok':
            t0 = train_rows[timestamp_col].min()
            t1 = train_rows[timestamp_col].max()
            result['train_period'] = {
                'label': train_label,
                'start': t0.strftime('%Y-%m-%d %H:%M:%S') if pd.notna(t0) else None,
                'end': t1.strftime('%Y-%m-%d %H:%M:%S') if pd.notna(t1) else None,
                'point_count': int(len(train_rows)),
                'months': train_months,
                'data_days': len(train_day_set),
                'expand_mode': advance_mode == 'expand',
                'slide_mode': advance_mode == 'slide',
            }
            if advance_mode == 'expand' and window_index > 0:
                result['train_period']['includes_prior_test_data_days'] = window_index * test_days
            if advance_mode == 'slide' and window_index > 0:
                result['train_period']['dropped_oldest_data_days'] = (
                    int(step_days) if step_days else test_days
                )

        windows_out.append(result)
        last_test_day_set = test_day_set
        window_index += 1

    window_shapes = []
    train_shapes = []
    for w in windows_out:
        if w.get('status') != 'ok':
            continue
        tr = w.get('train_period') or {}
        tx0 = tr.get('start')
        tx1 = tr.get('end')
        if tx0 and tx1:
            train_shapes.append({
                'window_index': w['window_index'],
                'type': 'train',
                'x0': tx0,
                'x1': tx1,
                'train_months': train_months,
            })
        tp = w.get('test_period') or {}
        x0 = tp.get('start')
        x1 = tp.get('end')
        if x0 and x1:
            window_shapes.append({
                'window_index': w['window_index'],
                'type': 'test',
                'x0': x0,
                'x1': x1,
                'train_months': w.get('train_months'),
                'test_month': w.get('test_month'),
            })

    ok_windows = [w for w in windows_out if w.get('status') == 'ok']
    total_ff_anomalies = int(sum(w.get('anomaly_count', 0) for w in ok_windows))
    total_if_anomalies = int(sum(w.get('if_anomaly_count', 0) for w in ok_windows))
    total_lstm_anomalies = int(sum(w.get('lstm_anomaly_count', 0) for w in ok_windows))
    total_ff_anomalies_zeroed = int(sum(w.get('zeroed_anomaly_count', 0) for w in ok_windows))
    total_lstm_anomalies_zeroed = int(
        sum(w.get('zeroed_lstm_anomaly_count', 0) for w in ok_windows)
    )
    total_lstm_by_seq: Dict[str, int] = {}
    mean_pearson_by_seq: Dict[str, Optional[float]] = {}
    for seq_len in LSTM_COMPARE_SEQUENCE_LENGTHS:
        key = str(seq_len)
        total_lstm_by_seq[key] = int(sum(
            (w.get('lstm_anomaly_counts') or {}).get(key, 0) for w in ok_windows
        ))
        pooled: List[float] = []
        for w in ok_windows:
            block = ((w.get('models') or {}).get('lstm_by_seq') or {}).get(key) or {}
            for val in block.get('pearson_r') or []:
                if val is not None:
                    pooled.append(float(val))
        mean_pearson_by_seq[key] = float(np.mean(pooled)) if pooled else None

    recon_ts: List[str] = []
    recon_strain: List[float] = []
    if ff_model is not None and len(full_strain) >= sequence_length:
        recon_ts, recon_strain = _reconstruct_feedforward_strain_timeline(
            ff_model,
            full_strain,
            sequence_length,
            timestamps=full_ts,
            temperature_values=full_temp,
        )

    lstm_recon_by_seq: Dict[str, Dict[str, Any]] = {}
    for seq_len, model in lstm_models.items():
        if len(full_strain) < seq_len:
            continue
        lts, lstrain = _reconstruct_lstm_strain_timeline(
            model,
            full_strain,
            full_temp,
            seq_len,
            timestamps=full_ts,
        )
        lstm_recon_by_seq[str(seq_len)] = {
            'timestamps': lts,
            'reconstructed_strain': lstrain,
            'sequence_length': int(seq_len),
        }

    primary_lstm = lstm_models.get(LSTM_SEQUENCE_LENGTH)
    lstm_recon_ts: List[str] = []
    lstm_recon_strain: List[float] = []
    if primary_lstm is not None and len(full_strain) >= LSTM_SEQUENCE_LENGTH:
        lstm_recon_ts, lstm_recon_strain = _reconstruct_lstm_strain_timeline(
            primary_lstm,
            full_strain,
            full_temp,
            LSTM_SEQUENCE_LENGTH,
            timestamps=full_ts,
        )
    elif lstm_recon_by_seq:
        first = next(iter(lstm_recon_by_seq.values()))
        lstm_recon_ts = first.get('timestamps') or []
        lstm_recon_strain = first.get('reconstructed_strain') or []

    payload = {
        'status': 'ok',
        'sensor': strain_col,
        'temperature_sensor': temp_col,
        'window_scheme': window_scheme,
        'window_basis': WINDOW_BASIS,
        'window_basis_note': (
            f'1 month = {DAYS_PER_MONTH} days with valid readings (gaps skipped). '
            f'Test blocks use {test_days} data-present days. '
            f'Gray bands on the chart = calendar days with no valid data.'
        ),
        'initial_train_data_days': initial_train_active_days,
        'days_per_month': DAYS_PER_MONTH,
        'scheme_train_label': (
            f'{train_months} month ({initial_train_active_days} data-days initial train)'
        ),
        'active_data_day_count': len(active_days),
        'gap_day_count': len(gap_regions),
        'gap_regions': gap_regions,
        'scheme': (
            f'{train_months}mo_train_{test_days}d_test_'
            f'{advance_mode}'
        ),
        'scheme_label': scheme.get('label'),
        'train_months': train_months,
        'test_days': test_days,
        'step_days': step_days,
        'advance_mode': advance_mode,
        'advance': scheme.get('advance'),
        'lstm_sequence_lengths': list(LSTM_COMPARE_SEQUENCE_LENGTHS),
        'timeline_range': {
            'start': data_start.strftime('%Y-%m-%d %H:%M:%S'),
            'end': data_end.strftime('%Y-%m-%d %H:%M:%S'),
        },
        'calendar_month_range': {
            'start': data_start.strftime('%Y-%m'),
            'end': data_end.strftime('%Y-%m'),
        },
        'window_count': len(windows_out),
        'windows_completed': len(ok_windows),
        'baseline': baseline,
        'full_timeline': {
            'timestamps': full_ts,
            'strain_raw': [float(v) for v in full_strain],
            'temperature': [float(v) for v in full_temp],
            'reconstructed_strain': recon_strain,
            'reconstructed_strain_timestamps': recon_ts,
            'reconstructed_strain_lstm': lstm_recon_strain,
            'reconstructed_strain_lstm_timestamps': lstm_recon_ts,
            'reconstructed_strain_lstm_by_seq': lstm_recon_by_seq,
            'point_count': len(full_ts),
        },
        'full_timeline_zeroed': {
            'timestamps': full_ts,
            'strain_zeroed': full_zeroed,
            'baseline': baseline,
            'point_count': len(full_ts),
            'note': 'strain − first valid reading; FF/LSTM trained on zeroed strain',
        },
        'feedforward_anomaly_count': total_ff_anomalies,
        'isolation_forest_anomaly_count': total_if_anomalies,
        'lstm_anomaly_count': total_lstm_anomalies,
        'lstm_anomaly_count_by_seq': total_lstm_by_seq,
        'lstm_mean_pearson_r_by_seq': mean_pearson_by_seq,
        'feedforward_anomaly_count_zeroed': total_ff_anomalies_zeroed if include_zeroed else None,
        'lstm_anomaly_count_zeroed': total_lstm_anomalies_zeroed if include_zeroed else None,
        'include_zeroed': include_zeroed,
        'rolling_training': {
            'warm_start': True,
            'initial_feedforward_epochs': ROLLING_INITIAL_FF_EPOCHS,
            'initial_lstm_epochs': ROLLING_INITIAL_LSTM_EPOCHS,
            'finetune_epochs': ROLLING_FINETUNE_EPOCHS,
            'finetune_data': f'previous_{test_days}_data_days_only_after_window_0',
            'lstm_sequence_lengths': list(LSTM_COMPARE_SEQUENCE_LENGTHS),
            'lstm_threshold_policy': (
                'calibrated on held-out validation MSE (last ~15–20% of the train '
                'window, or previous 15-day test when warm-starting) — not in-sample train MSE'
            ),
            'threshold_policy': (
                'FF: from train MSE; LSTM: from held-out validation MSE after each window '
                '(window 0: last ~18% of initial train; later: previous test slice / trailing holdout)'
            ),
        },
        'windows': windows_out,
        'window_test_regions': window_shapes,
        'window_train_regions': train_shapes,
        'counts': {
            'windows_total': len(windows_out),
            'windows_ok': len(ok_windows),
            'feedforward_anomalies_test': total_ff_anomalies,
            'isolation_forest_anomalies_test': total_if_anomalies,
            'lstm_anomalies_test': total_lstm_anomalies,
            'lstm_anomalies_by_seq': total_lstm_by_seq,
        },
    }
    annotate_rolling_event_counts(payload)
    return payload


def run_b27_regime_rolling(
    base_dir: str,
    sensor: Optional[str] = None,
    sequence_length: int = 6,
    source_id: str = DEFAULT_SOURCE_ID,
    window_scheme: str = DEFAULT_ROLLING_SCHEME,
    include_zeroed: bool = False,
    lstm_hidden_dim: int = 24,
) -> Dict[str, Any]:
    """Rolling walk-forward for one sensor (scheme selectable)."""
    try:
        source_id = _normalize_source_id(source_id)
        window_scheme = _normalize_rolling_scheme(window_scheme)
    except ValueError as exc:
        return {'error': str(exc), 'source': source_id}

    if not sensor or not str(sensor).strip():
        listing = list_b27_strain_sensors(base_dir, source_id)
        return {
            'error': 'sensor is required (e.g. sensor=Strain(1)).',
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

    idx = _sensor_idx(sensor)
    temp_col = f'TT({idx})'
    if temp_col not in temp_set:
        return {'error': f'Temperature {temp_col} not found for {sensor}.'}

    cols = [record_col, timestamp_col, sensor, temp_col]
    sensor_df = df[cols].copy()

    t0 = time.perf_counter()
    sensor_result = _analyze_sensor_rolling(
        sensor_df,
        record_col,
        timestamp_col,
        sensor,
        temp_col,
        sequence_length=sequence_length,
        window_scheme=window_scheme,
        include_zeroed=include_zeroed,
        lstm_hidden_dim=int(lstm_hidden_dim),
    )
    processing_seconds = round(time.perf_counter() - t0, 2)
    sensor_result['processing_seconds'] = processing_seconds
    sensors_out = [sensor_result]

    scheme_meta = ROLLING_WINDOW_SCHEMES[window_scheme]
    return {
        'source': source_id,
        'source_label': meta.get('label', source_id),
        'filename': meta.get('filename'),
        'sensor': sensor,
        'processing_seconds': processing_seconds,
        'include_zeroed': include_zeroed,
        'analysis': 'regime_adaptation_rolling',
        'window_scheme': window_scheme,
        'description': (
            f'Walk-forward ({scheme_meta["label"]}): '
            f'train {scheme_meta["train_months"]} month(s) = '
            f'{scheme_meta["train_months"] * DAYS_PER_MONTH} data-present days, '
            f'test {scheme_meta["test_days"]} data-present days (gaps ignored); '
            f'{scheme_meta["advance"]}. '
            'Feedforward + LSTM autoencoders at sequence lengths 6, 12, 25, 35, and 48; '
            'anomaly = MSE above training threshold.'
        ),
        'sensors': sensors_out,
    }
