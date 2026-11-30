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
