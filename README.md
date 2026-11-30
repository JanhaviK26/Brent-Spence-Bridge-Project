# Brent Spence Bridge Project

Bridge Structural Health Monitoring System

An end-to-end ML system for real-time structural health monitoring of the Brent Spence Bridge, built for the Ohio DOT and Michael Baker International.

What it does:

Ingests and validates 200K+ multivariate strain and temperature records from field dataloggers through an automated ETL pipeline into MySQL.
Detects structural anomalies with an LSTM autoencoder (unsupervised, validated against construction logs), benchmarked against feedforward autoencoder and Isolation Forest baselines.
Answers natural-language questions through a LangGraph ReAct agent that routes across document retrieval, anomaly results, sensor data, and a rule-based risk scorer.
Serves insights through a containerized (Docker) inference pipeline and a React + Flask dashboard used daily by engineers.

Stack: Python, PyTorch, LangGraph, Ollama, MySQL, Docker, FastAPI, Flask, React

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

## Chatbot

`POST /chatbot/chat` answers from the local thesis index. Setup, the Ollama models, and the index build are in [thesis_rag/README.md](thesis_rag/README.md).

## Docker

Set `MYSQL_ROOT_PASSWORD` in the environment, then:

```bash
docker compose up --build
```

nginx serves the built site on port 3001 and forwards `/api/` to Flask.

## Tests

```bash
python -m pytest tests -q
```
