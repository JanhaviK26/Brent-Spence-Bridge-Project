import inspect
from typing import Dict

from shm.models.baselines import BASELINES, score_series
from shm.models.deep import DEEP_MODELS, _FF, _LSTM_AE, _TCN, _VAE, _Forecast
from shm.models.multi_sensor import MultiSensorPCA

_CLASS_FOR = {
    "ff_ae": _FF,
    "lstm_ae": _LSTM_AE,
    "tcn_ae": _TCN,
    "lstm_vae": _VAE,
    "lstm_forecast": _Forecast,
}


def model_sources() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, fn in {**BASELINES, **DEEP_MODELS}.items():
        parts = []
        cls = _CLASS_FOR.get(name)
        if cls is not None:
            try:
                parts.append(inspect.getsource(cls))
            except OSError:
                pass
        try:
            parts.append(inspect.getsource(fn))
        except OSError:
            parts.append(f"# see shm/models for {name}")
        out[name] = "\n".join(parts).strip()
    return out
