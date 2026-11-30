"""Isolation Forest on the same flattened 12-d strain+temp windows as the FF AE."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

from model.autoencoder import (
    FF_DEFAULT_SEQUENCE_LENGTH,
    FF_STRIDE,
    FF_VAL_FRACTION,
    ff_feature_dim,
    ff_window_starts,
    set_seed,
    RANDOM_SEED,
)
from model.lstm_autoencoder import LSTM_TRAINING_THRESHOLD_SIGMA, _chronological_train_val_split

IF_N_ESTIMATORS = 300
IF_CONTAMINATION = 'auto'
IF_SCORE_PERCENTILE = 0.9  # lower tail of sklearn score_samples (more anomalous)


class StrainIsolationForest:
    """Flag windows whose Isolation Forest score is below mean − kσ (k matches LSTM)."""

    def __init__(self, sequence_length: int = FF_DEFAULT_SEQUENCE_LENGTH, seed: int = RANDOM_SEED):
        set_seed(seed)
        self.sequence_length = int(sequence_length)
        self.stride = FF_STRIDE
        self.input_dim = ff_feature_dim(self.sequence_length)
        self.strain_scaler = MinMaxScaler()
        self.temp_scaler = MinMaxScaler()
        self.seed = int(seed)
        self.model = IsolationForest(
            n_estimators=IF_N_ESTIMATORS,
            contamination=IF_CONTAMINATION,
            random_state=self.seed,
            n_jobs=1,
        )
        # Raw sklearn score_samples; anomaly if score < threshold (lower = worse).
        self.threshold = None

    def prepare_sequences(self, strain_data, temperature_data=None, sequence_length=None, stride=None):
        seq_len = int(self.sequence_length if sequence_length is None else sequence_length)
        step = int(self.stride if stride is None else stride)
        strain = list(strain_data)
        temp = list(temperature_data) if temperature_data is not None else [0.0] * len(strain)
        n = min(len(strain), len(temp))
        sequences = []
        for start in ff_window_starts(n, seq_len, step):
            end = start + seq_len
            sequences.append(strain[start:end] + temp[start:end])
        if not sequences:
            return np.zeros((0, seq_len * 2), dtype=float)
        return np.array(sequences, dtype=float)

    def _seq_len_from_windows(self, sequences) -> int:
        arr = np.asarray(sequences)
        if arr.ndim != 2 or arr.shape[1] % 2 != 0:
            return int(self.sequence_length)
        return int(arr.shape[1] // 2)

    def fit_channel_scalers(self, strain_data, temperature_data):
        self.strain_scaler.fit(np.asarray(strain_data, dtype=float).reshape(-1, 1))
        self.temp_scaler.fit(np.asarray(temperature_data, dtype=float).reshape(-1, 1))

    def scale_windows(self, sequences) -> np.ndarray:
        arr = np.asarray(sequences, dtype=float)
        if arr.size == 0:
            return arr
        seq_len = self._seq_len_from_windows(arr)
        s = self.strain_scaler.transform(arr[:, :seq_len].reshape(-1, 1)).reshape(arr.shape[0], seq_len)
        t = self.temp_scaler.transform(arr[:, seq_len:].reshape(-1, 1)).reshape(arr.shape[0], seq_len)
        return np.concatenate([s, t], axis=1)

    def window_scores(self, scaled_windows: np.ndarray) -> np.ndarray:
        if len(scaled_windows) == 0:
            return np.array([])
        return self.model.score_samples(scaled_windows)

    def _calibrate_threshold(self, scores: np.ndarray) -> float:
        if scores is None or len(scores) == 0:
            return 0.0
        mean_s = float(np.mean(scores))
        std_s = float(np.std(scores))
        sigma_cut = mean_s - float(LSTM_TRAINING_THRESHOLD_SIGMA) * std_s
        p_cut = float(np.percentile(scores, IF_SCORE_PERCENTILE))
        return float(min(sigma_cut, p_cut))

    def fit(
        self,
        strain_data,
        temperature_data,
        sequence_length=6,
        val_strain=None,
        val_temp=None,
        val_fraction=FF_VAL_FRACTION,
        **kwargs,
    ):
        del kwargs
        self.sequence_length = int(sequence_length)
        train_s, train_t, val_s, val_t, split_mode = _chronological_train_val_split(
            strain_data,
            temperature_data,
            sequence_length,
            val_strain=val_strain,
            val_temp=val_temp,
            val_fraction=val_fraction,
        )
        self.fit_channel_scalers(train_s, train_t)
        train_windows = self.scale_windows(
            self.prepare_sequences(train_s, train_t, sequence_length=sequence_length),
        )
        if len(train_windows) == 0:
            raise ValueError('No Isolation Forest windows from training data')
        self.model = IsolationForest(
            n_estimators=IF_N_ESTIMATORS,
            contamination=IF_CONTAMINATION,
            random_state=self.seed,
            n_jobs=1,
        )
        self.model.fit(train_windows)
        train_scores = self.window_scores(train_windows)
        source = 'validation'
        if val_s is not None and val_t is not None and len(val_s) >= int(sequence_length) + 1:
            val_windows = self.scale_windows(
                self.prepare_sequences(val_s, val_t, sequence_length=sequence_length),
            )
            cal_scores = self.window_scores(val_windows) if len(val_windows) else train_scores
            if len(val_windows) == 0:
                source = 'train_fallback'
        else:
            cal_scores = train_scores
            source = 'train_fallback'
        self.threshold = self._calibrate_threshold(cal_scores)
        return {
            'loss': float(-np.mean(train_scores)),
            'threshold': float(self.threshold),
            'split_mode': split_mode,
            'threshold_source': source,
            'mean_score': float(np.mean(cal_scores)),
            'std_score': float(np.std(cal_scores)),
            'val_points': int(len(cal_scores)),
        }

    def continue_fit(self, *args, **kwargs):
        return self.fit(*args, **kwargs)

    def score_series(self, strain_data, temperature_data, sequence_length=None):
        seq = int(self.sequence_length if sequence_length is None else sequence_length)
        windows = self.scale_windows(
            self.prepare_sequences(strain_data, temperature_data, sequence_length=seq),
        )
        return self.window_scores(windows)
