"""Tool implementations for the triage agent (no model training)."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from triage.paths import (
    MODEL_COMPARISON_BY_VARIANT_CSV,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_WINDOWS_CSV,
    find_construction_log,
)
from triage.rag import query_uploaded_documents as rag_query


def _parse_date(value: Any) -> Optional[pd.Timestamp]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    ts = pd.to_datetime(value, errors='coerce')
    if pd.isna(ts):
        return None
    return pd.Timestamp(ts).normalize()


def parse_date_range_text(date_range: Optional[str]) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """
    Parse human date ranges used by the chat agent.

    Supports:
      - "2016-06" / "June 2016"
      - "2016-06-01:2016-08-31"
      - "summer 2016" / "spring|fall|autumn|winter YYYY"
    """
    if not date_range:
        return None, None
    dr = str(date_range).strip()
    if not dr:
        return None, None

    if ':' in dr:
        left, right = dr.split(':', 1)
        return _parse_date(left), _parse_date(right)

    m = re.match(
        r'(?i)^(spring|summer|fall|autumn|winter)\s+(20\d{2})$',
        dr,
    )
    if m:
        season = m.group(1).lower()
        y = int(m.group(2))
        seasons = {
            'spring': (3, 1, 5, 31),
            'summer': (6, 1, 8, 31),
            'fall': (9, 1, 11, 30),
            'autumn': (9, 1, 11, 30),
            'winter': (12, 1, 2, 28),  # Dec of y through Feb of y+1 handled below
        }
        mo0, d0, mo1, d1 = seasons[season]
        if season == 'winter':
            return (
                pd.Timestamp(year=y, month=12, day=1),
                pd.Timestamp(year=y + 1, month=2, day=28),
            )
        return (
            pd.Timestamp(year=y, month=mo0, day=d0),
            pd.Timestamp(year=y, month=mo1, day=d1),
        )

    m = re.match(r'^(\d{4})-(\d{2})$', dr)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        q_start = pd.Timestamp(year=y, month=mo, day=1)
        if mo == 12:
            q_end = pd.Timestamp(year=y + 1, month=1, day=1) - timedelta(days=1)
        else:
            q_end = pd.Timestamp(year=y, month=mo + 1, day=1) - timedelta(days=1)
        return q_start, q_end

    # Month name + year (e.g. "June 2016")
    try:
        ts = pd.to_datetime(dr, errors='coerce')
        if not pd.isna(ts):
            q_start = pd.Timestamp(ts).normalize().replace(day=1)
            nxt = q_start + pd.offsets.MonthBegin(1)
            q_end = nxt - timedelta(days=1)
            return q_start, q_end
    except Exception:
        pass
    return None, None


def _normalize_sensor(sensor: Optional[str]) -> Optional[str]:
    if not sensor:
        return None
    s = str(sensor).strip()
    m = re.match(r'(?i)^strain\s*\(?\s*(\d+)\s*\)?$', s)
    if m:
        return f'Strain({int(m.group(1))})'
    m = re.match(r'(?i)^tt\s*\(?\s*(\d+)\s*\)?$', s)
    if m:
        return f'TT({int(m.group(1))})'
    m = re.match(r'^(\d+)$', s)
    if m:
        return f'Strain({int(m.group(1))})'
    return s


def _sensor_index(sensor: str) -> Optional[int]:
    m = re.search(r'(\d+)', sensor or '')
    return int(m.group(1)) if m else None


def _channels_match(channels_affected: str, sensor: Optional[str]) -> bool:
    if not sensor:
        return True
    idx = _sensor_index(sensor)
    if idx is None:
        return True
    text = str(channels_affected or '').strip().lower()
    if not text or text in ('all', 'both', '*'):
        return True
    for part in re.split(r'[,;]+', text):
        part = part.strip()
        m = re.match(r'^(\d+)\s*-\s*(\d+)$', part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo <= idx <= hi:
                return True
            continue
        m = re.match(r'^(\d+)$', part)
        if m and int(m.group(1)) == idx:
            return True
    return False


def _overlap(a0: pd.Timestamp, a1: pd.Timestamp, b0: pd.Timestamp, b1: pd.Timestamp) -> bool:
    return a0 <= b1 and b0 <= a1


def query_construction_log(
    date_range: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    sensor: Optional[str] = None,
) -> Dict[str, Any]:
    path = find_construction_log()
    if not path:
        return {
            'events': [],
            'source': 'construction_log',
            'message': 'construction_log.csv not found',
        }
    df = pd.read_csv(path)
    sensor_n = _normalize_sensor(sensor)
    q_start = _parse_date(start)
    q_end = _parse_date(end)
    if date_range and (q_start is None or q_end is None):
        p0, p1 = parse_date_range_text(date_range)
        q_start = q_start or p0
        q_end = q_end or p1

    events = []
    for _, row in df.iterrows():
        d0 = _parse_date(row.get('date_start'))
        d1 = _parse_date(row.get('date_end')) or d0
        if d0 is None:
            continue
        if q_start is not None and q_end is not None and not _overlap(d0, d1, q_start, q_end):
            continue
        if sensor_n and not _channels_match(str(row.get('channels_affected', '')), sensor_n):
            continue
        events.append({
            'date_start': str(d0.date()),
            'date_end': str(d1.date()),
            'event': row.get('event'),
            'side': row.get('side'),
            'channels_affected': row.get('channels_affected'),
            'confidence': row.get('confidence'),
            'notes': row.get('notes'),
        })
    return {
        'events': events,
        'count': len(events),
        'query': {
            'date_range': date_range,
            'start': str(q_start.date()) if q_start is not None else None,
            'end': str(q_end.date()) if q_end is not None else None,
            'sensor': sensor_n,
        },
        'source': 'construction_log',
        'path': path,
    }


def query_anomaly_results(
    sensor: Optional[str] = None,
    date_range: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    variant: Optional[str] = None,
) -> Dict[str, Any]:
    sensor_n = _normalize_sensor(sensor)
    variant_n = (variant or 'lstm_new_threshold').strip()

    summary = None
    if os.path.isfile(MODEL_COMPARISON_BY_VARIANT_CSV):
        byv = pd.read_csv(MODEL_COMPARISON_BY_VARIANT_CSV)
        if sensor_n:
            byv = byv[byv['sensor'].astype(str) == sensor_n]
        if 'variant' in byv.columns:
            sub = byv[byv['variant'].astype(str) == variant_n]
            if sub.empty:
                sub = byv
        else:
            sub = byv
        if not sub.empty:
            summary = sub.iloc[0].to_dict()
    elif os.path.isfile(MODEL_COMPARISON_CSV) and sensor_n:
        cmp_df = pd.read_csv(MODEL_COMPARISON_CSV)
        if 'variant' in cmp_df.columns:
            cmp_df = cmp_df[cmp_df['variant'].astype(str) == variant_n]
        rows = cmp_df[cmp_df['sensor'].astype(str) == sensor_n]
        if not rows.empty:
            summary = rows.iloc[0].to_dict()

    windows: List[Dict[str, Any]] = []
    anomaly_dates: Set[str] = set()
    if os.path.isfile(MODEL_COMPARISON_WINDOWS_CSV):
        wdf = pd.read_csv(MODEL_COMPARISON_WINDOWS_CSV)
        if sensor_n and 'sensor' in wdf.columns:
            wdf = wdf[wdf['sensor'].astype(str) == sensor_n]
        if 'variant' in wdf.columns:
            wdf = wdf[wdf['variant'].astype(str) == variant_n]
        # date filter via anomaly_dates or test_label
        q_start = _parse_date(start)
        q_end = _parse_date(end)
        if date_range and (q_start is None or q_end is None):
            p0, p1 = parse_date_range_text(date_range)
            q_start = q_start or p0
            q_end = q_end or p1

        for _, row in wdf.iterrows():
            dates_raw = str(row.get('anomaly_dates') or '')
            dates = [d.strip() for d in dates_raw.split(',') if d.strip()]
            keep_dates = dates
            if q_start is not None and q_end is not None:
                keep_dates = [
                    d for d in dates
                    if (ts := _parse_date(d)) is not None and q_start <= ts <= q_end
                ]
                if not keep_dates:
                    continue
            anomaly_dates.update(keep_dates)
            if float(row.get('anomaly_count') or 0) <= 0 and not keep_dates:
                continue
            windows.append({
                'window_index': int(row['window_index']) if 'window_index' in row and pd.notna(row['window_index']) else None,
                'train_label': row.get('train_label'),
                'test_label': row.get('test_label'),
                'anomaly_count': row.get('anomaly_count'),
                'anomaly_rate': row.get('anomaly_rate'),
                'explained_rate': row.get('explained_rate'),
                'unexplained_rate': row.get('unexplained_rate'),
                'recall': row.get('recall'),
                'overlaps_construction': row.get('overlaps_construction'),
                'anomaly_dates': keep_dates[:40],
            })

    # Sort by anomaly_count desc, limit
    windows = sorted(
        windows,
        key=lambda r: float(r.get('anomaly_count') or 0),
        reverse=True,
    )[:25]

    return {
        'sensor': sensor_n,
        'variant': variant_n,
        'summary': summary,
        'windows': windows,
        'anomaly_dates': sorted(anomaly_dates)[:80],
        'window_count': len(windows),
        'source': 'anomaly_results',
    }


def get_correlated_sensors(
    sensor: Optional[str] = None,
    date: Optional[str] = None,
    date_range: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Nearby / related channels using MUX layout:
      Strain(n) ↔ TT(n); neighbors Strain(n±1) in same bank of 16.
    Also reports anomaly flags for those neighbors on the same date(s).
    """
    sensor_n = _normalize_sensor(sensor)
    if not sensor_n:
        return {'error': 'sensor required', 'source': 'sensor_correlation'}
    idx = _sensor_index(sensor_n)
    if idx is None:
        return {'error': f'Could not parse sensor index from {sensor}', 'source': 'sensor_correlation'}

    related: List[Dict[str, Any]] = []
    # Paired temperature
    related.append({
        'sensor': f'TT({idx})',
        'relation': 'co-located_temperature',
        'note': 'Same physical gauge location (thermistor paired with strain)',
    })
    bank_lo = ((idx - 1) // 16) * 16 + 1
    bank_hi = bank_lo + 15
    for nbr in (idx - 1, idx + 1):
        if bank_lo <= nbr <= bank_hi:
            related.append({
                'sensor': f'Strain({nbr})',
                'relation': 'adjacent_mux_channel',
                'note': f'Adjacent channel in MUX bank {bank_lo}-{bank_hi}',
            })
            related.append({
                'sensor': f'TT({nbr})',
                'relation': 'adjacent_temperature',
                'note': f'Temperature for adjacent Strain({nbr})',
            })

    # Same-day anomaly cross-check for strain neighbors
    neighbor_anomaly = []
    for item in related:
        s = item['sensor']
        if not s.startswith('Strain('):
            continue
        res = query_anomaly_results(
            sensor=s,
            date_range=date_range or date,
            start=date,
            end=date,
        )
        neighbor_anomaly.append({
            'sensor': s,
            'anomaly_dates': res.get('anomaly_dates') or [],
            'window_count': res.get('window_count'),
            'summary_anomaly_rate': (res.get('summary') or {}).get('anomaly_rate'),
            'summary_explained_rate': (res.get('summary') or {}).get('explained_rate'),
        })

    return {
        'sensor': sensor_n,
        'date': date,
        'date_range': date_range,
        'related_channels': related,
        'neighbor_anomaly_snapshot': neighbor_anomaly,
        'mux_mapping_note': (
            'MUX1D Strain(1-16)/TT(1-16); MUX2D Strain(17-32)/TT(17-32) '
            '(see backend/etl/column_mapping.py)'
        ),
        'source': 'sensor_correlation',
    }


TOOL_SPECS = [
    {
        'name': 'query_construction_log',
        'description': (
            'Look up construction / schedule events overlapping a date range. '
            'Optional sensor filters by channels_affected.'
        ),
        'parameters': {
            'date_range': 'string like "2016-06" or "June 2016" or "2016-06-01:2016-06-30"',
            'start': 'optional YYYY-MM-DD',
            'end': 'optional YYYY-MM-DD',
            'sensor': 'optional Strain(n)',
        },
    },
    {
        'name': 'query_anomaly_results',
        'description': (
            'Read anomaly comparison CSVs / per-window anomaly dates for a sensor '
            'and optional date range.'
        ),
        'parameters': {
            'sensor': 'Strain(n)',
            'date_range': 'optional month or range',
            'start': 'optional',
            'end': 'optional',
            'variant': 'optional; default lstm_new_threshold',
        },
    },
    {
        'name': 'query_uploaded_documents',
        'description': 'RAG search over uploaded / seeded project PDFs and DOCX knowledge base.',
        'parameters': {'question': 'natural language query'},
    },
    {
        'name': 'get_correlated_sensors',
        'description': (
            'List nearby/related sensor channels (paired TT, adjacent MUX strains) '
            'and whether they also flagged anomalies on that date.'
        ),
        'parameters': {
            'sensor': 'Strain(n)',
            'date': 'optional YYYY-MM-DD',
            'date_range': 'optional',
        },
    },
]


def dispatch_tool(name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    args = args or {}
    if name == 'query_construction_log':
        return query_construction_log(
            date_range=args.get('date_range'),
            start=args.get('start'),
            end=args.get('end'),
            sensor=args.get('sensor'),
        )
    if name == 'query_anomaly_results':
        return query_anomaly_results(
            sensor=args.get('sensor'),
            date_range=args.get('date_range'),
            start=args.get('start'),
            end=args.get('end'),
            variant=args.get('variant'),
        )
    if name == 'query_uploaded_documents':
        return rag_query(str(args.get('question') or args.get('query') or ''))
    if name == 'get_correlated_sensors':
        return get_correlated_sensors(
            sensor=args.get('sensor'),
            date=args.get('date'),
            date_range=args.get('date_range'),
        )
    return {'error': f'Unknown tool: {name}'}
