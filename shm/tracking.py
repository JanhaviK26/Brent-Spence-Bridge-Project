"""MLflow if installed; otherwise a JSON run directory under results/mlruns."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from shm import REPO_ROOT


class RunLogger:
    def __init__(self, experiment: str, run_dir: Path):
        self.experiment = experiment
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics: Dict[str, float] = {}
        self.params: Dict[str, Any] = {}
        self._mlflow = None
        try:
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(str(REPO_ROOT / "mlruns"))
            mlflow.set_experiment(experiment)
            self._mlflow = mlflow
        except Exception:
            self._mlflow = None

    def log_params(self, params: Dict[str, Any]) -> None:
        self.params.update(params)
        if self._mlflow:
            self._mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        self.metrics.update({k: float(v) for k, v in metrics.items() if v is not None})
        if self._mlflow:
            self._mlflow.log_metrics(self.metrics if step is None else metrics, step=step)

    def close(self) -> None:
        payload = {
            "experiment": self.experiment,
            "params": self.params,
            "metrics": self.metrics,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        (self.run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if self._mlflow:
            try:
                self._mlflow.end_run()
            except Exception:
                pass


@contextmanager
def start_run(experiment: str = "shm-grant-ironton") -> Iterator[RunLogger]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = REPO_ROOT / "results" / "shm_runs" / f"{experiment}_{stamp}"
    logger = RunLogger(experiment, run_dir)
    if logger._mlflow:
        logger._mlflow.start_run(run_name=stamp)
    try:
        yield logger
    finally:
        logger.close()
