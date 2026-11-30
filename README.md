# Grant / Ironton SHM experiments

One pipeline for **Grant (B27)** and **Ironton (Pier 2)**: load both into `timestamp, site, sensor, strain, temperature`, train detectors, score synthetic events, then check Ironton against the construction log and Grant `Strain(5)`.

## Results UI

```bash
# API
cd /path/to/repo
python -m uvicorn shm.serving.api:app --host 127.0.0.1 --port 8000

# App (new terminal)
npm start
```

Open [http://localhost:3000](http://localhost:3000) — **Results** is the only page. Run an experiment from the form; the table is event F1, detection delay, false alarms per month.

CLI:

```bash
PYTHONPATH=. python -m shm.pipeline --site grant --sensor 'Strain(1)'
PYTHONPATH=. python -m shm.pipeline --site ironton --sensor 'Strain(1)' --deep
```

Latest JSON: `results/shm_latest.json`. MLflow (if installed) writes `mlruns/`.

## Phases

| Phase | What |
|---|---|
| 1 Setup | `shm/configs/default.yaml`, MLflow/JSON tracking, unified loader |
| 2 Data | Split at gaps, hour/doy features, temp OLS residual, scalers on train only |
| 3 Eval | Synthetic injection on Grant healthy gauges; F1 / delay / FA/month / F1 vs amplitude; Ironton construction log; Grant Strain(5) |
| 4 Models | z-score, EWMA, CUSUM, STL residual, Isolation Forest, PCA; FF / LSTM / TCN AE, LSTM-VAE, LSTM forecaster; multi-sensor PCA |
| 5 Tuning | Optuna on threshold k, 5 seeds, threshold sweep |
| 6 Interpret | Per-feature recon error, fault vs structural logistic |
| 7 Eng | `tests/`, GitHub Actions, FastAPI, ONNX/joblib export |
| 8 Portfolio | This README + Results page |

## Résumé bullets

- Built a Grant/Ironton SHM pipeline with train-only scaling, temperature compensation, and gap-aware windows.
- Compared six statistical baselines and five deep sequence models on event F1, detection delay, and false alarms per month using synthetic injections plus construction-log events.
- Served results through FastAPI and a single-page experiment dashboard; CI runs metric and ONNX-export tests.

## Tests

```bash
python -m pytest tests -q
```
