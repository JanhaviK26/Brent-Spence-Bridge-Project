# Grant / Ironton SHM experiments

One pipeline for **Grant (B27)** and **Ironton (Pier 2)**: load both into `timestamp, site, sensor, strain, temperature`, train detectors, score synthetic events, then check Ironton against the construction log and Grant `Strain(5)`.

## Data analysis page

```bash
# API
cd backend
python app.py

# App (new terminal, from the repo root)
npm start
```

Open [http://localhost:3000](http://localhost:3000). **Data Analysis** is the page. It reads the sensor CSVs and scores them with the feedforward autoencoder and the LSTM autoencoder.

## Phases

| Phase | What |
|---|---|
| 1 Setup | `shm/configs/default.yaml`, MLflow/JSON tracking, unified loader |
| 2 Data | Split at gaps, hour/doy features, temp OLS residual, scalers on train only |
| 3 Eval | Synthetic injection on Grant healthy gauges; F1 / delay / FA/month / F1 vs amplitude; Ironton construction log; Grant Strain(5) |
| 4 Models | Feedforward autoencoder and LSTM autoencoder on the Data Analysis page |
| 5 Tuning | Optuna on threshold k, 5 seeds, threshold sweep |
| 6 Interpret | Per-feature recon error, fault vs structural logistic |
| 7 Eng | `tests/`, GitHub Actions, FastAPI, ONNX/joblib export |
| 8 Portfolio | This README + Data Analysis page |


## Tests

```bash
python -m pytest tests -q
```
