"""Background jobs for B27 rolling walk-forward.

Training runs in a child process so the Flask HTTP server stays responsive.
Job state is stored under results/b27_jobs/ so overlapping in-memory jobs cannot
hide a dead worker, and only one rolling job is allowed at a time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')


def _jobs_dir() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'b27_jobs'))
    os.makedirs(root, exist_ok=True)
    return root


def _job_path(job_id: str) -> str:
    return os.path.join(_jobs_dir(), f'{job_id}.json')


def _write_job(job: Dict[str, Any]) -> None:
    path = _job_path(job['job_id'])
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as handle:
        json.dump(job, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_job(job_id: str) -> Optional[Dict[str, Any]]:
    path = _job_path(job_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _age_seconds(stamp: Optional[str]) -> float:
    if not stamp:
        return 0.0
    try:
        created = datetime.strptime(str(stamp).replace(' UTC', ''), '%Y-%m-%d %H:%M:%S')
        created = created.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - created).total_seconds())
    except ValueError:
        return 0.0


# Worker imports torch before it can write pid; do not treat that startup window as a crash.
_STARTUP_GRACE_SECONDS = 180


def _mark_dead_if_needed(job: Dict[str, Any]) -> Dict[str, Any]:
    if job.get('status') not in ('pending', 'running'):
        return job
    pid = job.get('pid')
    if _pid_alive(pid):
        return job
    # Pending with no pid yet, or process still launching: wait.
    if _age_seconds(job.get('created')) < _STARTUP_GRACE_SECONDS:
        return job
    job['status'] = 'error'
    job['error'] = (
        'Training process is no longer running. Check results/b27_jobs/*.log, then click Run once more.'
    )
    job['finished'] = _utc_now()
    _write_job(job)
    return job


def get_active_rolling_job() -> Optional[Dict[str, Any]]:
    for name in os.listdir(_jobs_dir()):
        if not name.endswith('.json'):
            continue
        job = _read_job(name[:-5])
        if not job:
            continue
        job = _mark_dead_if_needed(job)
        if job.get('status') in ('pending', 'running'):
            return job
    return None


def _rolling_worker(
    job_id: str,
    base_dir: str,
    sensor: str,
    sequence_length: int,
    source_id: str,
    window_scheme: str,
    include_zeroed: bool,
) -> None:
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    from analysis.b27_regime_rolling_service import run_b27_regime_rolling

    job = _read_job(job_id) or {'job_id': job_id}
    job.update({
        'status': 'running',
        'pid': os.getpid(),
        'started': job.get('started') or _utc_now(),
        'error': None,
        'finished': None,
    })
    _write_job(job)
    try:
        payload = run_b27_regime_rolling(
            base_dir,
            sensor=sensor,
            sequence_length=sequence_length,
            source_id=source_id,
            window_scheme=window_scheme,
            include_zeroed=include_zeroed,
        )
        job = _read_job(job_id) or job
        if payload.get('error'):
            job['status'] = 'error'
            job['error'] = payload.get('error')
            job['result'] = payload
        else:
            job['status'] = 'complete'
            job['error'] = None
            job['result'] = payload
        job['finished'] = _utc_now()
        _write_job(job)
    except Exception as exc:
        job = _read_job(job_id) or job
        job['status'] = 'error'
        job['error'] = str(exc)
        job['finished'] = _utc_now()
        _write_job(job)


def start_rolling_regime_job(
    base_dir: str,
    sensor: str,
    sequence_length: int = 6,
    source_id: str = 'b27',
    window_scheme: str = '2mo_15d',
    include_zeroed: bool = False,
) -> str:
    active = get_active_rolling_job()
    if active:
        same = (
            active.get('sensor') == sensor
            and active.get('source') == source_id
            and active.get('window_scheme') == window_scheme
            and bool(active.get('include_zeroed')) == bool(include_zeroed)
        )
        if same:
            return str(active['job_id'])
        raise RollingJobBusy(active)

    job_id = str(uuid.uuid4())
    job = {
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
        'pid': None,
    }
    _write_job(job)

    env = os.environ.copy()
    env['PYTHONPATH'] = os.path.abspath(base_dir) + os.pathsep + env.get('PYTHONPATH', '')
    log_path = os.path.join(_jobs_dir(), f'{job_id}.log')
    with open(log_path, 'w', encoding='utf-8') as log_handle:
        proc = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'analysis.b27_regime_rolling_jobs',
                job_id,
                os.path.abspath(base_dir),
                sensor,
                str(sequence_length),
                source_id,
                window_scheme,
                '1' if include_zeroed else '0',
            ],
            cwd=os.path.abspath(base_dir),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    job['pid'] = proc.pid
    _write_job(job)
    return job_id


def get_rolling_regime_job(job_id: str) -> Optional[Dict[str, Any]]:
    job = _read_job(job_id)
    if job is None:
        return None
    job = _mark_dead_if_needed(job)
    result = job.get('result')
    if job.get('status') == 'complete' and isinstance(result, dict):
        from analysis.b27_regime_rolling_service import annotate_rolling_event_counts
        for sensor in result.get('sensors') or []:
            annotate_rolling_event_counts(sensor)
        if result.get('windows'):
            annotate_rolling_event_counts(result)
    return job


class RollingJobBusy(Exception):
    def __init__(self, active: Dict[str, Any]):
        self.active = active
        sensor = active.get('sensor') or 'unknown sensor'
        scheme = active.get('window_scheme') or 'rolling'
        super().__init__(
            f'A rolling job is already running ({sensor}, {scheme}). '
            'Wait for it to finish before starting another.'
        )


if __name__ == '__main__':
    _job_id, _base_dir, _sensor, _seq, _source, _scheme, _zeroed = sys.argv[1:8]
    _rolling_worker(
        _job_id,
        _base_dir,
        _sensor,
        int(_seq),
        _source,
        _scheme,
        _zeroed == '1',
    )
