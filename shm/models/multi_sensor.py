from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class MultiSensorPCA:
    """Joint PCA on several gauges at the same timestamps."""

    def __init__(self, n_components: int = 3):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.mean_ = None
        self.std_ = None

    def fit(self, X_train: np.ndarray) -> "MultiSensorPCA":
        self.mean_ = np.nanmean(X_train, axis=0)
        self.std_ = np.nanstd(X_train, axis=0)
        self.std_[self.std_ == 0] = 1.0
        z = (X_train - self.mean_) / self.std_
        z = np.nan_to_num(z)
        n_comp = min(self.n_components, z.shape[1], max(1, z.shape[0] - 1))
        self.pca = PCA(n_components=n_comp)
        self.pca.fit(z)
        return self

    def reconstruction_mse(self, X: np.ndarray) -> np.ndarray:
        z = (X - self.mean_) / self.std_
        z = np.nan_to_num(z)
        recon = self.pca.inverse_transform(self.pca.transform(z))
        return np.mean((z - recon) ** 2, axis=1)

    def flags(self, X: np.ndarray, train_n: int, k: float = 8.0) -> np.ndarray:
        mse = self.reconstruction_mse(X)
        mu, sd = float(np.mean(mse[:train_n])), float(np.std(mse[:train_n]) or 1.0)
        return mse > (mu + k * sd)

    def per_feature_error(self, X: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((X - self.mean_) / self.std_)
        recon = self.pca.inverse_transform(self.pca.transform(z))
        return (z - recon) ** 2
