from __future__ import annotations

from typing import Dict

import numpy as np

from shm.eval.metrics import score_detections
from shm.models.baselines import zscore


def sweep_threshold(y, train_n, timestamps, events, ks=(3.0, 5.0, 8.0, 12.0)) -> Dict[str, float]:
    best = {"event_f1": -1.0, "k": None}
    for k in ks:
        flags = zscore(y, train_n, k)
        s = score_detections(timestamps, flags, events)
        if s["event_f1"] > best["event_f1"]:
            best = {**s, "k": k}
    return best


def optuna_k(y, train_n, timestamps, events, n_trials: int = 8, seed: int = 0) -> Dict[str, float]:
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            k = trial.suggest_float("k", 2.0, 15.0)
            flags = zscore(y, train_n, k)
            return score_detections(timestamps, flags, events)["event_f1"]

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials)
        k = float(study.best_params["k"])
        flags = zscore(y, train_n, k)
        return {**score_detections(timestamps, flags, events), "k": k, "optuna_best": study.best_value}
    except Exception:
        return sweep_threshold(y, train_n, timestamps, events)
