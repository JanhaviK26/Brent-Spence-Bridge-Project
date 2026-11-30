import numpy as np
import pandas as pd
import pytest

from shm.eval.metrics import score_detections
from shm.eval.inject import inject_events
from shm.data.gaps import split_windows
from shm.data.features import add_time_features


def test_event_f1_perfect():
    ts = pd.date_range("2020-01-01", periods=20, freq="h")
    flags = np.zeros(20, dtype=bool)
    flags[5:8] = True
    events = [(ts[5], ts[7], 4.0)]
    s = score_detections(ts, flags, events)
    assert s["event_f1"] == 1.0
    assert s["fp"] == 0


def test_inject_only_on_test():
    y = pd.Series(np.zeros(100))
    ts = pd.Series(pd.date_range("2020-01-01", periods=100, freq="h"))
    out, events = inject_events(y, ts, train_end=70, amplitudes_sigma=[8], duration_points=5, n_events=2)
    assert events
    assert np.all(out[:70] == 0)


def test_gap_windows():
    ts = list(pd.date_range("2020-01-01", periods=5, freq="h"))
    ts.append(pd.Timestamp("2020-01-05"))
    df = pd.DataFrame({"timestamp": ts, "strain": range(6)})
    w = split_windows(df, gap_hours=2)
    assert w["window_id"].nunique() == 2


def test_time_features_range():
    df = pd.DataFrame({"timestamp": pd.date_range("2020-06-01", periods=4, freq="h")})
    out = add_time_features(df)
    assert out["hour_sin"].between(-1, 1).all()


def test_zscore_flags_outlier():
    baselines = pytest.importorskip("shm.models.baselines")
    y = np.zeros(80)
    y[75] = 50
    flags = baselines.zscore(y, train_n=60, k=8)
    assert flags[75]


def test_rolling_49_11_15():
    from shm.data.rolling import rolling_windows
    ts = pd.date_range("2007-03-03", periods=75 * 2, freq="12h")
    df = pd.DataFrame({"timestamp": ts, "strain": np.ones(len(ts))})
    wins = rolling_windows(df, 49, 11, 15, 15)
    assert wins
    assert wins[0]["train_label"].startswith("2007-03-03")
