"""
Isolation Forest anomaly detector on flattened LSTM-style strain+temp windows.

Does not modify StrainAutoencoder / StrainLSTMAutoencoder. Uses the same
sequence windowing (sequence_length + overlap) as the LSTM, flattens each
window to a feature vector, and scores with IsolationForest.decision_function.
Anomalies are flagged where decision_function < 0 (sklearn's native offset).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Union

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from model.autoencoder import RANDOM_SEED, set_seed
from model.lstm_autoencoder import (
    LSTM_SEQUENCE_OVERLAP,
    lstm_pick_window_end_values,
    lstm_window_stride,
)


class StrainIsolationForest:
    """Per-window Isolation Forest on flattened (strain, temp) sequences."""

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.01,
        max_samples: Union[str, int] = 'auto',
        seed: int = RANDOM_SEED,
    ):
        set_seed(seed)
        self.n_estimators = int(n_estimators)
        self.contamination = float(contamination)
        self.max_samples = max_samples
        self.seed = int(seed)
        self.window_overlap = int(LSTM_SEQUENCE_OVERLAP)
        self.scaler = StandardScaler()
        self.model: Optional[IsolationForest] = None
        self.sequence_length: Optional[int] = None
        self.threshold = 0.0  # native: decision_function < 0

    def prepare_sequences(
        self,
        strain_data,
        temperature_data,
        sequence_length: int = 12,
        overlap=None,
    ) -> np.ndarray:
        """Same windows as LSTM: (n_windows, sequence_length, 2)."""
        overlap = self.window_overlap if overlap is None else int(overlap)
        stride = lstm_window_stride(sequence_length, overlap)
        sequences = []
        for i in range(0, len(strain_data) - sequence_length + 1, stride):
            strain_seq = strain_data[i:i + sequence_length]
            temp_seq = temperature_data[i:i + sequence_length]
            sequences.append(np.column_stack([strain_seq, temp_seq]))
        if not sequences:
            return np.empty((0, int(sequence_length), 2), dtype=float)
        return np.asarray(sequences, dtype=float)

    def _flatten(self, sequences: np.ndarray) -> np.ndarray:
        if len(sequences) == 0:
            return np.empty((0, 0), dtype=float)
        return sequences.reshape(len(sequences), -1)

    def fit(
        self,
        strain_data,
        temperature_data,
        sequence_length: int = 12,
    ) -> Dict[str, Any]:
        """Fit IsolationForest on flattened train windows."""
        set_seed(self.seed)
        self.sequence_length = int(sequence_length)
        sequences = self.prepare_sequences(strain_data, temperature_data, sequence_length)
        if len(sequences) == 0:
            raise ValueError('No sequences generated for IsolationForest training')
        X = self._flatten(sequences)
        X_scaled = self.scaler.fit_transform(X)
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.model.fit(X_scaled)
        scores = self.decision_scores(strain_data, temperature_data, sequence_length)
        n_anom = int(np.sum(scores < self.threshold))
        return {
            'threshold': float(self.threshold),
            'threshold_source': 'isolation_forest_native',
            'train_points': int(len(scores)),
            'train_anomaly_rate': float(n_anom) / max(len(scores), 1),
        }

    def decision_scores(
        self,
        strain_data,
        temperature_data,
        sequence_length: Optional[int] = None,
    ) -> np.ndarray:
        """Native decision_function scores (lower / negative ⇒ more anomalous)."""
        if self.model is None:
            raise ValueError('IsolationForest not fitted')
        seq = int(sequence_length or self.sequence_length or 12)
        sequences = self.prepare_sequences(strain_data, temperature_data, seq)
        if len(sequences) == 0:
            return np.asarray([], dtype=float)
        X = self.scaler.transform(self._flatten(sequences))
        return np.asarray(self.model.decision_function(X), dtype=float)

    def detect_anomalies(
        self,
        strain_data,
        temperature_data,
        timestamps=None,
        sequence_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        seq = int(sequence_length or self.sequence_length or 12)
        scores = self.decision_scores(strain_data, temperature_data, seq)
        flags = scores < self.threshold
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
            'contamination': self.contamination,
            'max_samples': self.max_samples,
            'seed': self.seed,
            'window_overlap': self.window_overlap,
            'sequence_length': self.sequence_length,
            'threshold': self.threshold,
            'scaler': self.scaler,
            'model': self.model,
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: str) -> 'StrainIsolationForest':
        payload = joblib.load(path)
        obj = cls(
            n_estimators=payload.get('n_estimators', 100),
            contamination=payload.get('contamination', 0.01),
            max_samples=payload.get('max_samples', 'auto'),
            seed=payload.get('seed', RANDOM_SEED),
        )
        obj.window_overlap = int(payload.get('window_overlap', LSTM_SEQUENCE_OVERLAP))
        obj.sequence_length = payload.get('sequence_length')
        obj.threshold = float(payload.get('threshold', 0.0))
        obj.scaler = payload['scaler']
        obj.model = payload['model']
        return obj


def score_isolation_forest_timeline(
    model: StrainIsolationForest,
    strain_values,
    temp_values,
    sequence_length: int,
) -> np.ndarray:
    """Convenience: decision_function scores aligned to LSTM window ends."""
    return model.decision_scores(strain_values, temp_values, sequence_length)
