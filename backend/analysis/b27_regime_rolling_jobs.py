"""Background jobs for B27 rolling 3+1 month regime analysis."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def _run_rolling(
    base_dir: str,
    sensor: str,
    sequence_length: int,
    source_id: str,
    window_scheme: str,
    include_zeroed: bool = False,
):
    from analysis.b27_regime_rolling_service import run_b27_regime_rolling
    return run_b27_regime_rolling(
        base_dir,
        sensor=sensor,
        sequence_length=sequence_length,
        source_id=source_id,
        window_scheme=window_scheme,
        include_zeroed=include_zeroed,
    )


_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
_MAX_JOBS = 32


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')


def _prune_jobs() -> None:
    if len(_jobs) <= _MAX_JOBS:
        return
    ordered = sorted(_jobs.items(), key=lambda item: item[1].get('created', ''))
    for job_id, _ in ordered[: len(_jobs) - _MAX_JOBS]:
        _jobs.pop(job_id, None)


def start_rolling_regime_job(
    base_dir: str,
    sensor: str,
    sequence_length: int = 5,
    source_id: str = 'b27',
    window_scheme: str = '2mo_15d',
    include_zeroed: bool = False,
) -> str:
    job_id = str(uuid.uuid4())
    with _lock:
        _prune_jobs()
        _jobs[job_id] = {
            'job_id': job_id,
            'status': 'pending',
            'sensor': sensor,
            'source': source_id,
            'window_scheme': window_scheme,
            'sequence_length': sequence_length,
            'include_zeroed': include_zeroed,
            'created': _utc_now(),
            'started': None,
            'finished': None,
            'error': None,
            'result': None,
        }

    def _worker() -> None:
        with _lock:
            if job_id in _jobs:
                _jobs[job_id]['status'] = 'running'
                _jobs[job_id]['started'] = _utc_now()
        try:
            payload = _run_rolling(
                base_dir,
                sensor=sensor,
                sequence_length=sequence_length,
                source_id=source_id,
                window_scheme=window_scheme,
                include_zeroed=include_zeroed,
            )
            with _lock:
                if job_id not in _jobs:
                    return
                if payload.get('error'):
                    _jobs[job_id]['status'] = 'error'
                    _jobs[job_id]['error'] = payload.get('error')
                    _jobs[job_id]['result'] = payload
                else:
                    _jobs[job_id]['status'] = 'complete'
                    _jobs[job_id]['result'] = payload
                _jobs[job_id]['finished'] = _utc_now()
        except Exception as exc:
            with _lock:
                if job_id in _jobs:
                    _jobs[job_id]['status'] = 'error'
                    _jobs[job_id]['error'] = str(exc)
                    _jobs[job_id]['finished'] = _utc_now()

    threading.Thread(target=_worker, daemon=True).start()
    return job_id


def get_rolling_regime_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        return dict(job)
