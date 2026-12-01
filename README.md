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

Set `MYSQL_ROOT_PASSWORD` and `MYSQL_APP_PASSWORD` in `.env`, then:

```bash
docker compose up --build
```

nginx serves the built site on `127.0.0.1:3001` and forwards `/api/` to Flask. Apache proxies the public site to that port. MySQL and Ollama are not published outside Docker; Flask (`5001`) and Adminer (`8080`) listen on localhost only.

Flask connects to MySQL as `brent_app`, which can only use `brent_db1`. A new database volume creates that user automatically. For an existing volume, run this once with the stack up:

```bash
bash scripts/create_db_app_user.sh
```

Load sensor CSVs with `insert_data.sh`. The site has no upload endpoint.

## Tests

```bash
python -m pytest tests -q
```
