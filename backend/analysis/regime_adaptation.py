"""
Change-point / regime adaptation on a chronological MSE stream.

Classifies windows into true anomaly, regime shift (step change), or sensor fault,
and adapts the active threshold after confirmed stable regime changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RegimeAdaptationParams:
    """30-min sampling: 48 points/day, 192 points = 4 days confirmation."""
    day_samples: int = 48
    confirmation_samples: int = 192
    low_cv: float = 0.20
    high_cv: float = 0.45
    regime_min_ratio: float = 1.5
    regime_max_ratio: float = 3.0
    true_anomaly_ratio: float = 3.0
    sensor_fault_ratio: float = 5.0
    elevated_fraction: float = 0.80
    return_drop_ratio: float = 0.85


@dataclass
class StrainLevelParams:
    """Detect sustained level shifts in zeroed strain (matches Data Analysis plots)."""
    window_days: int = 14
    baseline_days: int = 60
    confirmation_samples: int = 192
    shift_floor: float = 55.0
    baseline_separation_ratio: float = 0.60


def _cv(mean_val: float, std_val: float) -> float:
    if mean_val <= 1e-12:
        return 1.0
    return float(std_val / mean_val)


def _window_stats(values: np.ndarray) -> Tuple[float, float, float]:
    if len(values) == 0:
        return 0.0, 0.0, 1.0
    mean_val = float(np.mean(values))
    std_val = float(np.std(values))
    return mean_val, std_val, _cv(mean_val, std_val)


def classify_mse_stream(
    scores: List[float],
    timestamps: List[str],
    initial_threshold: float,
    params: Optional[RegimeAdaptationParams] = None,
) -> Dict[str, Any]:
    """
    Apply regime adaptation logic to aligned MSE scores (oldest -> newest).

    Returns per-point labels, adaptive thresholds, flags, and discrete events.
    """
    p = params or RegimeAdaptationParams()
    n = len(scores)
    if n == 0:
        return {
            'points': [],
            'events': [],
            'final_threshold': initial_threshold,
            'initial_threshold': initial_threshold,
        }

    score_arr = np.array(scores, dtype=float)
    active_threshold = float(initial_threshold)
    initial_thr = float(initial_threshold)

    in_adapted_regime = False
    prior_regime_level: Optional[float] = None
    regime_level: Optional[float] = None
    last_regime_start_idx: Optional[int] = None

    points: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    threshold_history = [active_threshold] * n

    for idx in range(n):
        score = float(score_arr[idx])
        thr = active_threshold
        ts = timestamps[idx] if idx < len(timestamps) else None

        recent_mean = recent_std = recent_cv = None
        prev_mean = prev_std = prev_cv = None
        if idx >= p.day_samples:
            recent_mean, recent_std, recent_cv = _window_stats(
                score_arr[idx - p.day_samples:idx]
            )
        if idx >= 2 * p.day_samples:
            prev_mean, prev_std, prev_cv = _window_stats(
                score_arr[idx - 2 * p.day_samples:idx - p.day_samples]
            )

        label = 'normal'
        should_flag = False
        suppressed = False

        ratio = score / thr if thr > 1e-12 else 0.0
        cv_recent = recent_cv if recent_cv is not None else 0.0

        # --- Sensor fault: extreme + erratic ---
        if ratio >= p.sensor_fault_ratio and cv_recent >= p.high_cv:
            label = 'sensor_fault'
            should_flag = True
            events.append({
                'type': 'sensor_fault',
                'index': idx,
                'timestamp': ts,
                'mse': score,
                'threshold': thr,
                'ratio_to_threshold': ratio,
            })

        # --- True anomaly: sharp spike + high variance ---
        elif ratio >= p.true_anomaly_ratio and cv_recent >= p.high_cv:
            label = 'true_anomaly'
            should_flag = True

        # --- Regime return: signal drops after adapted elevated regime ---
        elif (
            in_adapted_regime
            and prior_regime_level is not None
            and recent_mean is not None
            and idx >= p.day_samples
            and recent_mean <= prior_regime_level * p.return_drop_ratio
            and recent_cv < p.low_cv
        ):
            label = 'regime_return'
            should_flag = False
            change_idx = max(0, idx - p.day_samples)
            events.append({
                'type': 'regime_return',
                'index': change_idx,
                'timestamp': timestamps[change_idx] if change_idx < len(timestamps) else ts,
                'mse': float(score_arr[change_idx]),
                'threshold_before': thr,
                'recent_mean': recent_mean,
                'prior_regime_level': prior_regime_level,
            })
            stable = score_arr[max(0, idx - p.day_samples):idx]
            active_threshold = float(max(np.percentile(stable, 95), np.mean(stable) + np.std(stable)))
            in_adapted_regime = False
            regime_level = None
            prior_regime_level = None
            last_regime_start_idx = None

        # --- Confirm regime shift (stable elevation for 4 days) ---
        elif idx >= p.confirmation_samples - 1:
            window = score_arr[idx - p.confirmation_samples + 1:idx + 1]
            w_mean, w_std, w_cv = _window_stats(window)
            frac_above = float(np.mean(window > thr))
            elevated_band = (
                w_mean >= p.regime_min_ratio * thr
                and w_mean <= p.regime_max_ratio * thr
            )
            stable_elevated = (
                frac_above >= p.elevated_fraction
                and w_cv < p.low_cv
                and elevated_band
            )
            if stable_elevated and not in_adapted_regime:
                start_idx = idx - p.confirmation_samples + 1
                label = 'regime_change'
                should_flag = False
                events.append({
                    'type': 'regime_change',
                    'index': start_idx,
                    'timestamp': timestamps[start_idx] if start_idx < len(timestamps) else ts,
                    'mse': float(score_arr[start_idx]),
                    'threshold_before': thr,
                    'window_mean_mse': w_mean,
                    'window_cv': w_cv,
                })
                prior_regime_level = float(np.mean(score_arr[:start_idx])) if start_idx > 0 else w_mean
                regime_level = w_mean
                active_threshold = float(max(np.percentile(window, 95), w_mean + 1.5 * w_std))
                in_adapted_regime = True
                last_regime_start_idx = start_idx
            elif in_adapted_regime and score > thr:
                label = 'regime_continues'
                suppressed = True
                should_flag = False
            elif score > thr:
                label = 'above_threshold'
                should_flag = True
        elif score > thr:
            label = 'above_threshold'
            should_flag = True

        threshold_history[idx] = active_threshold

        points.append({
            'index': idx,
            'timestamp': ts,
            'mse': score,
            'threshold': thr,
            'ratio_to_threshold': ratio,
            'label': label,
            'flag': should_flag,
            'suppressed': suppressed,
            'in_adapted_regime': in_adapted_regime,
            'recent_mean': recent_mean,
            'recent_cv': recent_cv,
            'prev_mean': prev_mean,
            'prev_cv': prev_cv,
        })

    return {
        'points': points,
        'events': events,
        'initial_threshold': initial_thr,
        'final_threshold': float(active_threshold),
        'threshold_history': threshold_history,
        'params': {
            'day_samples': p.day_samples,
            'confirmation_samples': p.confirmation_samples,
            'low_cv': p.low_cv,
            'high_cv': p.high_cv,
            'regime_min_ratio': p.regime_min_ratio,
            'regime_max_ratio': p.regime_max_ratio,
            'true_anomaly_ratio': p.true_anomaly_ratio,
            'sensor_fault_ratio': p.sensor_fault_ratio,
        },
    }


def classify_strain_level_stream(
    zeroed_strain: List[float],
    timestamps: List[str],
    params: Optional[StrainLevelParams] = None,
) -> Dict[str, Any]:
    """
    Detect sustained baseline shifts in zeroed strain (first reading = 0).

    Compares rolling 14-day mean vs the previous 14-day mean; requires the shift
    to persist for confirmation_samples (4 days at 30-min sampling) and the new level to separate from the
    initial baseline (first baseline_days).
    """
    sp = params or StrainLevelParams()
    n = len(zeroed_strain)
    if n == 0:
        return {'points': [], 'events': [], 'params': {}}

    z = np.array(zeroed_strain, dtype=float)
    w = sp.window_days * 48
    baseline_len = min(sp.baseline_days * 48, n)
    confirm = sp.confirmation_samples
    floor = float(sp.shift_floor)
    sep = floor * sp.baseline_separation_ratio

    cs = np.concatenate([[0.0], np.cumsum(z)])

    def rmean(i0: int, i1: int) -> float:
        return float((cs[i1] - cs[i0]) / (i1 - i0))

    initial_baseline = rmean(0, baseline_len) if baseline_len > 0 else 0.0

    points: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    in_regime = False
    min_idx = 2 * w + confirm - 1

    for idx in range(n):
        ts = timestamps[idx] if idx < len(timestamps) else None
        label = 'normal'
        shift_mag = None
        recent_mean = None

        if idx >= w:
            recent_mean = rmean(idx - w, idx)

        if not in_regime and idx >= min_idx:
            sustained = True
            max_shift = 0.0
            for j in range(confirm):
                i = idx - confirm + 1 + j
                prev_m = rmean(i - 2 * w, i - w)
                rec_m = rmean(i - w, i)
                shift = abs(rec_m - prev_m)
                max_shift = max(max_shift, shift)
                if shift <= floor or abs(rec_m - initial_baseline) < sep:
                    sustained = False
                    break
            if sustained:
                start_idx = idx - confirm + 1
                label = 'regime_change'
                in_regime = True
                shift_mag = max_shift
                events.append({
                    'type': 'regime_change',
                    'source': 'strain_level',
                    'index': start_idx,
                    'timestamp': timestamps[start_idx] if start_idx < len(timestamps) else ts,
                    'zeroed_strain': float(z[start_idx]),
                    'window_shift': float(max_shift),
                    'initial_baseline': float(initial_baseline),
                    'recent_mean': float(recent_mean) if recent_mean is not None else None,
                })
        elif in_regime:
            label = 'regime_continues'

        points.append({
            'index': idx,
            'timestamp': ts,
            'label': label,
            'zeroed_strain': float(z[idx]),
            'recent_mean': recent_mean,
            'shift_magnitude': shift_mag,
            'in_regime': in_regime,
        })

    return {
        'points': points,
        'events': events,
        'initial_baseline': float(initial_baseline),
        'params': {
            'window_days': sp.window_days,
            'baseline_days': sp.baseline_days,
            'confirmation_samples': sp.confirmation_samples,
            'shift_floor': sp.shift_floor,
        },
    }


def merge_regime_results(
    mse_result: Dict[str, Any],
    strain_result: Dict[str, Any],
    mse_scores: List[float],
) -> Dict[str, Any]:
    """Combine MSE-based and strain-level regime events; strain fills missed step changes."""
    merged_events = list(mse_result.get('events', []))
    strain_events = [
        e for e in strain_result.get('events', [])
        if e.get('type') == 'regime_change'
    ]
    mse_regime_ts = {
        e.get('timestamp') for e in merged_events if e.get('type') == 'regime_change'
    }

    for ev in strain_events:
        if ev.get('timestamp') in mse_regime_ts:
            continue
        idx = int(ev.get('index', 0))
        mse_val = float(mse_scores[idx]) if 0 <= idx < len(mse_scores) else None
        merged_events.append({**ev, 'mse': mse_val})

    points = mse_result.get('points', [])
    strain_by_idx = {p['index']: p for p in strain_result.get('points', [])}
    for pt in points:
        si = pt.get('index')
        sp = strain_by_idx.get(si)
        if sp and sp.get('label') == 'regime_change':
            pt['label'] = 'regime_change'
            pt['strain_regime'] = True
            pt['flag'] = False
            pt['suppressed'] = False

    merged_events.sort(key=lambda e: (e.get('timestamp') or '', e.get('index', 0)))

    return {
        **mse_result,
        'points': points,
        'events': merged_events,
        'strain_level': strain_result,
    }


def merge_lstm_events(
    primary_events: List[Dict[str, Any]],
    lstm_events: List[Dict[str, Any]],
    lstm_mse_by_ts: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Append LSTM MSE events not already present (same type + timestamp)."""
    seen = {(e.get('type'), e.get('timestamp')) for e in primary_events}
    merged = list(primary_events)
    for ev in lstm_events:
        key = (ev.get('type'), ev.get('timestamp'))
        if key in seen:
            continue
        ts = ev.get('timestamp')
        out = {**ev, 'source': ev.get('source') or 'lstm'}
        if out.get('mse') is None and ts in lstm_mse_by_ts:
            out['mse'] = lstm_mse_by_ts[ts]
        merged.append(out)
        seen.add(key)
    merged.sort(key=lambda e: (e.get('timestamp') or '', e.get('index', 0)))
    return merged
