from __future__ import annotations

from typing import Dict, Optional

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover
    torch = None
    nn = None


def _windows(y: np.ndarray, length: int, stride: int) -> np.ndarray:
    starts = range(0, len(y) - length + 1, stride)
    return np.stack([y[s : s + length] for s in starts]) if starts else np.zeros((0, length))


def _align_scores(n: int, length: int, stride: int, mse: np.ndarray) -> np.ndarray:
    scores = np.full(n, np.nan)
    starts = list(range(0, n - length + 1, stride))
    for s, v in zip(starts, mse):
        scores[s + length - 1] = v
    s = pd_ffill(scores)
    return s


def pd_ffill(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    last = np.nanmin(out) if np.isfinite(out).any() else 0.0
    for i, v in enumerate(out):
        if np.isfinite(v):
            last = v
        else:
            out[i] = last
    return out


def _threshold(scores: np.ndarray, train_n: int, k: float, cal_n: int = 0) -> np.ndarray:
    lo = train_n if cal_n else 0
    hi = train_n + cal_n if cal_n else train_n
    cal = scores[lo:hi]
    mu, sd = float(np.nanmean(cal)), float(np.nanstd(cal) or 1.0)
    return scores > (mu + k * sd)


class _FF(nn.Module if nn else object):
    def __init__(self, n: int, hidden=16, bottleneck=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n),
        )

    def forward(self, x):
        return self.net(x)


class _LSTM_AE(nn.Module if nn else object):
    def __init__(self, hidden=24):
        super().__init__()
        self.enc = nn.LSTM(1, hidden, batch_first=True)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        reps = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        y, _ = self.dec(reps)
        return self.out(y)


class _TCN(nn.Module if nn else object):
    def __init__(self, channels=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1, dilation=2),
            nn.ReLU(),
            nn.Conv1d(channels, 1, 1),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class _VAE(nn.Module if nn else object):
    def __init__(self, hidden=16, z=4):
        super().__init__()
        self.enc = nn.LSTM(1, hidden, batch_first=True)
        self.mu = nn.Linear(hidden, z)
        self.logv = nn.Linear(hidden, z)
        self.dec = nn.LSTM(z, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        mu, logv = self.mu(h[-1]), self.logv(h[-1])
        std = torch.exp(0.5 * logv)
        z = mu + std * torch.randn_like(std)
        reps = z.unsqueeze(1).repeat(1, x.size(1), 1)
        y, _ = self.dec(reps)
        return self.out(y)


class _Forecast(nn.Module if nn else object):
    def __init__(self, hidden=16):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.head(y[:, -1])


def _as_seq(windows):
    return torch.tensor(windows, dtype=torch.float32).unsqueeze(-1)


def _fit_predict_ae(model, windows, epochs=40, lr=1e-3, kind="ae"):
    model = model.cpu()
    x3 = _as_seq(windows)
    x2 = torch.tensor(windows, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        if kind == "forecast":
            pred = model(x3[:, :-1])
            loss = ((pred.squeeze() - x3[:, -1, 0]) ** 2).mean()
        elif kind == "ff":
            recon = model(x2)
            loss = ((recon - x2) ** 2).mean()
        else:
            recon = model(x3)
            loss = ((recon - x3) ** 2).mean()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        if kind == "forecast":
            pred = model(x3[:, :-1]).reshape(-1).numpy()
            mse = (pred - windows[:, -1]) ** 2
        elif kind == "ff":
            recon = model(x2).numpy()
            mse = np.mean((recon - windows) ** 2, axis=1)
        else:
            recon = model(x3).squeeze(-1).numpy()
            mse = np.mean((recon - windows) ** 2, axis=1)
    return mse


def _run_deep(kind: str, y: np.ndarray, train_n: int, k: float, length=12, stride=2, seed=0, cal_n=0):
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed in this environment, so deep models "
            "cannot run (they previously returned 0 flags)."
        )
    torch.manual_seed(seed)
    np.random.seed(seed)
    wins = _windows(y, length, stride)
    if len(wins) < 8:
        return np.zeros(len(y), dtype=bool)
    train_wins = max(1, (train_n - length) // stride)
    train_x = wins[:train_wins]
    if kind == "ff_ae":
        model = _FF(length)
        _fit_predict_ae(model, train_x, kind="ff")
        mse = _fit_predict_ae(model, wins, epochs=0, kind="ff")
    elif kind == "lstm_ae":
        model = _LSTM_AE()
        _fit_predict_ae(model, train_x)
        mse = _fit_predict_ae(model, wins, epochs=0)
    elif kind == "tcn_ae":
        model = _TCN()
        _fit_predict_ae(model, train_x)
        mse = _fit_predict_ae(model, wins, epochs=0)
    elif kind == "lstm_vae":
        model = _VAE()
        _fit_predict_ae(model, train_x)
        mse = _fit_predict_ae(model, wins, epochs=0)
    elif kind == "lstm_forecast":
        model = _Forecast()
        _fit_predict_ae(model, train_x, kind="forecast")
        mse = _fit_predict_ae(model, wins, epochs=0, kind="forecast")
    else:
        raise ValueError(kind)
    scores = _align_scores(len(y), length, stride, mse)
    return _threshold(scores, train_n, k, cal_n)


def ff_ae(y, train_n, k=8.0, seed=0, cal_n=0):
    return _run_deep("ff_ae", y, train_n, k, seed=seed, cal_n=cal_n)


def lstm_ae(y, train_n, k=8.0, seed=0, cal_n=0):
    return _run_deep("lstm_ae", y, train_n, k, seed=seed, cal_n=cal_n)


def tcn_ae(y, train_n, k=8.0, seed=0, cal_n=0):
    return _run_deep("tcn_ae", y, train_n, k, seed=seed, cal_n=cal_n)


def lstm_vae(y, train_n, k=8.0, seed=0, cal_n=0):
    return _run_deep("lstm_vae", y, train_n, k, seed=seed, cal_n=cal_n)


def lstm_forecast(y, train_n, k=8.0, seed=0, cal_n=0):
    return _run_deep("lstm_forecast", y, train_n, k, seed=seed, cal_n=cal_n)


DEEP_MODELS = {
    "ff_ae": ff_ae,
    "lstm_ae": lstm_ae,
    "tcn_ae": tcn_ae,
    "lstm_vae": lstm_vae,
    "lstm_forecast": lstm_forecast,
}
