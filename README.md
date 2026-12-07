# Brent Spence Bridge Project

Sensor readings from the U.S. Grant Bridge and the Ironton-Russell Bridge (B27). The site is the **Data Analysis** page: choose a CSV, then score a strain channel with a feedforward autoencoder or an LSTM autoencoder.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd backend
python app.py
```

In a second terminal, from the repo root:

```bash
npm install
npm start
```

Open [http://localhost:3000](http://localhost:3000). Flask listens on port 5001. The React dev server sends `/api` there.

## Data

CSVs are in `data/`. The page lists the files registered in `backend/etl/data_paths.py`:

- B27 training file
- U.S. Grant `endpier1/dataaaa1.csv`
- `train 2/dataaaa1.csv`
- `endpier1/IrontonNew_Pier2.csv`
- CR1000XE tables for the pylons and the superstructure

## API

The page uses four Flask routes (nginx serves them under `/api/`):

| Route | Purpose |
|---|---|
| `GET /` | Liveness message |
| `GET /health` | Health check for nginx, Apache and Docker |
| `GET /analysis-files` | Datasets registered in `backend/etl/data_paths.py` |
| `GET /dataaaa-analysis` | Trains and scores the selected model on one dataset (one training job at a time) |

The site has no database, upload or chatbot endpoints.

## Thesis chatbot (separate)

`thesis_rag/` is standalone research code (Streamlit app, index build, retrieval evals). The website does not use it. See [thesis_rag/README.md](thesis_rag/README.md).

## Docker

```bash
docker compose up --build
```

nginx serves the built site on `127.0.0.1:3001` and forwards `/api/` to Flask. Apache proxies the public site to that port. Flask also listens on `127.0.0.1:5001` for `npm start`. `restart_services.sh` builds the site and restarts both containers.

## Layout

| Path | Contents |
|---|---|
| `src/` | React page (`DataaaaAnalysis.js`) and its layout |
| `backend/app.py` | The four Flask routes |
| `backend/model/` | Feedforward and LSTM autoencoders |
| `backend/etl/` | CSV discovery and column mapping |
| `data/` | Sensor CSVs |
| `results/` | Model comparison tables read by `thesis_rag/` |
| `thesis_rag/` | Standalone thesis chatbot |
| `docker-compose.yml`, `Dockerfile.backend`, `nginx.conf` | Deployment |
