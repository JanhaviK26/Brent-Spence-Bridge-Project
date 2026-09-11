"""
XGBoost forecast residual anomaly detector.

Trains an XGBoost regressor per rolling window to predict strain(t) from
strain/temp at (t-n ... t-1), using the same strided windows as the LSTM.
Anomaly score = absolute prediction residual; threshold via
compute_lstm_training_threshold on held-out validation residuals.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from model.autoencoder import RANDOM_SEED, set_seed
from model.lstm_autoencoder import (
    LSTM_SEQUENCE_OVERLAP,
    LSTM_VAL_FRACTION,
    _chronological_train_val_split,
    compute_lstm_training_threshold,
    lstm_pick_window_end_values,
    lstm_window_stride,
)

try:
    from xgboost import XGBRegressor
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        'xgboost is required for xgboost_forecast; pip install xgboost'
    ) from exc


class StrainXGBoostForecast:
    """Forecast strain(t) from lagged strain/temp; residual = anomaly score."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        seed: int = RANDOM_SEED,
    ):
        set_seed(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.window_overlap = int(LSTM_SEQUENCE_OVERLAP)
        self.feature_scaler = StandardScaler()
        self.model: Optional[XGBRegressor] = None
        self.sequence_length: Optional[int] = None
        self.threshold: Optional[float] = None
        self.threshold_source: Optional[str] = None

    def prepare_xy(
        self,
        strain_data,
        temperature_data,
        sequence_length: int = 12,
        overlap=None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build supervised pairs aligned to LSTM window ends.

        For a window covering indices [i, i+seq):
          X = flatten(strain/temp at i .. i+seq-2)  # (t-n ... t-1)
          y = strain[i+seq-1]                       # strain(t)
        """
        overlap = self.window_overlap if overlap is None else int(overlap)
        seq = int(sequence_length)
        if seq < 2:
            raise ValueError('sequence_length must be >= 2 for forecast features')
        stride = lstm_window_stride(seq, overlap)
        Xs: List[np.ndarray] = []
        ys: List[float] = []
        for i in range(0, len(strain_data) - seq + 1, stride):
            strain_lag = np.asarray(strain_data[i:i + seq - 1], dtype=float)
            temp_lag = np.asarray(temperature_data[i:i + seq - 1], dtype=float)
            Xs.append(np.column_stack([strain_lag, temp_lag]).reshape(-1))
            ys.append(float(strain_data[i + seq - 1]))
        if not Xs:
            return np.empty((0, 0), dtype=float), np.empty((0,), dtype=float)
        return np.asarray(Xs, dtype=float), np.asarray(ys, dtype=float)

    def _make_model(self) -> XGBRegressor:
        return XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective='reg:squarederror',
            random_state=self.seed,
            n_jobs=-1,
            verbosity=0,
        )

    def residual_scores(
        self,
        strain_data,
        temperature_data,
        sequence_length: Optional[int] = None,
    ) -> np.ndarray:
        if self.model is None:
            raise ValueError('XGBoost forecast model not fitted')
        seq = int(sequence_length or self.sequence_length or 12)
        X, y = self.prepare_xy(strain_data, temperature_data, seq)
        if len(X) == 0:
            return np.asarray([], dtype=float)
        X_scaled = self.feature_scaler.transform(X)
        pred = np.asarray(self.model.predict(X_scaled), dtype=float)
        return np.abs(y - pred)

    def _calibrate_threshold(
        self,
        val_strain,
        val_temp,
        sequence_length: int,
        train_residuals_fallback: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        min_points = max(int(sequence_length) + 1, 10)
        source = 'validation'
        if val_strain is None or val_temp is None or len(val_strain) < min_points:
            if train_residuals_fallback is None or len(train_residuals_fallback) == 0:
                raise ValueError('No validation or train residuals for threshold')
            residuals = train_residuals_fallback
            source = 'train_fallback'
        else:
            residuals = self.residual_scores(val_strain, val_temp, sequence_length)
            if len(residuals) == 0:
                if train_residuals_fallback is None or len(train_residuals_fallback) == 0:
                    raise ValueError('No validation residuals for threshold')
                residuals = train_residuals_fallback
                source = 'train_fallback'

        self.threshold = float(compute_lstm_training_threshold(residuals))
        self.threshold_source = source
        return {
            'threshold': float(self.threshold),
            'threshold_source': source,
            'val_points': int(len(residuals)),
            'val_residuals': residuals,
        }

    def fit(
        self,
        strain_data,
        temperature_data,
        sequence_length: int = 12,
        val_strain=None,
        val_temp=None,
        val_fraction: float = LSTM_VAL_FRACTION,
    ) -> Dict[str, Any]:
        """
        Fit regressor on train lags; calibrate residual threshold on validation.
        """
        set_seed(self.seed)
        self.sequence_length = int(sequence_length)

        train_s, train_t, val_s, val_t, split_mode = _chronological_train_val_split(
            strain_data,
            temperature_data,
            sequence_length,
            val_strain=val_strain,
            val_temp=val_temp,
            val_fraction=val_fraction,
        )
        if (
            split_mode == 'explicit'
            and val_s is not None
            and len(train_s) > len(val_s)
            and list(train_s[-len(val_s):]) == list(val_s)
        ):
            train_s = train_s[:-len(val_s)]
            train_t = train_t[:-len(val_t)]

        X, y = self.prepare_xy(train_s, train_t, sequence_length)
        if len(X) == 0:
            raise ValueError('No forecast samples generated from training data')

        X_scaled = self.feature_scaler.fit_transform(X)
        self.model = self._make_model()
        self.model.fit(X_scaled, y)

        train_residuals = np.abs(
            y - np.asarray(self.model.predict(X_scaled), dtype=float)
        )
        cal = self._calibrate_threshold(
            val_s, val_t, sequence_length, train_residuals_fallback=train_residuals,
        )
        return {
            'threshold': cal['threshold'],
            'threshold_source': cal['threshold_source'],
            'val_points': cal['val_points'],
            'train_points': int(len(train_residuals)),
            'train_residual_mean': float(np.mean(train_residuals)),
            'val_residuals': cal['val_residuals'],
            'train_residuals': train_residuals,
        }

    def detect_anomalies(
        self,
        strain_data,
        temperature_data,
        timestamps=None,
        sequence_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self.threshold is None:
            raise ValueError('Threshold not calibrated; call fit() first')
        seq = int(sequence_length or self.sequence_length or 12)
        scores = self.residual_scores(strain_data, temperature_data, seq)
        flags = scores > self.threshold
        ts = []
        if timestamps is not None:
            ts = list(
                lstm_pick_window_end_values(timestamps, seq, self.window_overlap)
            )[: len(scores)]
        return {
            'scores': scores,
            'is_anomaly': flags,
            'anomaly_count': int(np.sum(flags)),
            'anomaly_rate': float(np.mean(flags)) if len(flags) else 0.0,
            'threshold': float(self.threshold),
            'timestamps': ts,
        }

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
        payload = {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'seed': self.seed,
            'window_overlap': self.window_overlap,
            'sequence_length': self.sequence_length,
            'threshold': self.threshold,
            'threshold_source': self.threshold_source,
            'feature_scaler': self.feature_scaler,
            'model': self.model,
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: str) -> 'StrainXGBoostForecast':
        payload = joblib.load(path)
        obj = cls(
            n_estimators=payload.get('n_estimators', 100),
            max_depth=payload.get('max_depth', 4),
            learning_rate=payload.get('learning_rate', 0.08),
            seed=payload.get('seed', RANDOM_SEED),
        )
        obj.window_overlap = int(payload.get('window_overlap', LSTM_SEQUENCE_OVERLAP))
        obj.sequence_length = payload.get('sequence_length')
        thr = payload.get('threshold')
        obj.threshold = float(thr) if thr is not None else None
        obj.threshold_source = payload.get('threshold_source')
        obj.feature_scaler = payload['feature_scaler']
        obj.model = payload['model']
        return obj
