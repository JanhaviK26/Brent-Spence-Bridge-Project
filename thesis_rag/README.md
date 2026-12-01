# Thesis RAG chatbot (fully local)

Offline Q&A over the master’s thesis on a MacBook Air (Apple Silicon).  
**No API keys. No cloud models.** LLM and embeddings come from **Ollama** on `127.0.0.1:11434`. Vectors stay in a local **Chroma** folder under `thesis_rag/storage/`.

> **Website integration removed.** The Flask backend no longer has `/chatbot/*` routes, so references below to `/chatbot/chat`, `/chatbot/agent`, and `run_eval.py --production` describe the earlier integration (see git history before the "Remove everything the Data Analysis page does not use" commit). The Streamlit app, `ingest.py`, `agent_once.py`, `agent_react_once.py`, and the retrieval evals still run on their own.

## What it does

- Parses LaTeX chapter files under `./thesis/` (via `\input` / `\include` in `main.tex`) **or** the PDF in `THESIS_PDF`. Ingest does not choose a file. Set it to the final thesis, then run `python ingest.py`, which prints that file's name, page count, and modified time.
- Drops acknowledgements, bibliography/references, and any heading listed in `EXCLUDED_SECTION_TITLES` (the references list and the CRBasic appendix). Figure, table, and table-of-contents lines are not section headings. PDF line breaks are joined inside chunks.
- Embeds child chunks (~300 words, 60-word overlap) and returns the parent subsection to the LLM. Tables, equations, and listings stay unsplit. `/chatbot` retrieves with hybrid rerank. The Streamlit app uses its own hybrid.
- Optional **contextual prefixes** (`USE_CONTEXTUAL_PREFIX`, default off) generated with `llama3.2:3b` and cached in `storage/context_cache.json`.

## 1. Ollama (already installed)

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama serve   # if it is not already running
```

Confirm locally:

```bash
curl -s http://127.0.0.1:11434/api/tags
```

## 2. Python env (3.11)

Keep this **separate** from the Brent Spence Flask `torch` environment.

```bash
cd thesis_rag
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `python3.11` is missing, Homebrew `python3.12` is fine (`/opt/homebrew/bin/python3.12`).

## 3. Thesis files

Preferred:

```
thesis/main.tex          # \input{chapter2} …
thesis/chapter2.tex
```

Fallback used automatically: `data/bridgebot/uploads/*.pdf`.

## 4. Ingest (once per index)

```bash
cd thesis_rag
source .venv/bin/activate
python ingest.py
```

Contextual prefixes (slow; cached):

```bash
python ingest.py --contextual
```

Other chunk sizes (for eval):

```bash
python ingest.py --chunk-size 300
python ingest.py --chunk-size 500
```

Writes:

- `storage/chroma/` — child embeddings  
- `storage/parents.json` — parent subsection text  
- `storage/context_cache.json` — prefix cache (only if `--contextual`)

RAM: embedding batches are size 8; `num_ctx` is 4096.

## 5. Chat UI

```bash
cd thesis_rag
source .venv/bin/activate
streamlit run app.py
```

Opens locally (typically `http://127.0.0.1:8501`). Answers stream from Ollama. Each reply lists **chapter › section** expanders with the parent text that was sent to the model.

## 6. Evaluation

Retrieval metrics use the 52 answerable questions in `eval_questions.json`. A hit means every key fact is in the top-k parent passages (line breaks ignored). The 8 out-of-scope questions are not part of recall.

| Metric | Definition |
|---|---|
| recall@k | 1 if the top k parents together contain every key fact |
| MRR | 1 / rank of the parent that completes the key-fact set |
| precision@5 | fraction of the top 5 parents that contain at least one key fact |
| correct abstention | share of the 8 out-of-scope answers that match `ABSTAIN_PHRASES` |
| false abstention | share of the 52 answerable answers that match that list |

Abstention is a phrase list in `config.py`, not a model. The LLM judge is off unless you pass `--judge`.

```bash
export THESIS_PDF="/absolute/path/to/final-thesis.pdf"
python ingest.py
python coverage_check.py
python eval/run_eval.py --retriever all --k 5 --latency
python eval/run_eval.py --retriever hybrid_rerank --paraphrases
python eval/run_eval.py --retriever hybrid_rerank --generate --grading-sheet
python eval/score_human.py
python eval/run_eval.py --production
```

`THESIS_PDF` is the only file ingest will index. `RETRIEVER` is `hybrid_rerank` or `dense` (default `hybrid_rerank`) and is what `/chatbot` uses. `MAX_PARENT_WORDS` is unset, so long parents stay whole. `--latency` times one warm-up pass and then three passes, and records p50/p95 for retrieval, rerank, and the total. `--generate` calls `llama3.2:3b` at temperature 0 with a fixed seed and writes `eval/human_grading.csv`. A filled `correct` value is kept when the new answer text is identical; otherwise that grade is cleared. Fill the `correct` column, then run `score_human.py`. Blank rows are skipped. `--production` sends all 60 questions to the local Flask `/chatbot/chat` endpoint and checks that its passage ids match eval `hybrid_rerank`.

## Agent

The ReAct agent answers from saved detector outputs and the thesis index. It does not run the LSTM. `/chatbot/chat`, its prompt, and its retriever are unchanged.

```
question
  -> LangGraph agent node (AGENT_MODEL, defaults to the chat model; temperature 0, native tool calls)
  -> tool node
       list_sensors
       get_readings
       get_anomalies
       get_construction_events
       search_thesis          (eval hybrid_rerank)
       risk_score             (rule-based weights in config.py)
  -> agent node, until an answer or AGENT_MAX_STEPS (default 6)
POST /chatbot/agent   only if AGENT_ENABLED=true
POST /chatbot/chat    unchanged
```

Readings: `data/endpier1/dataaaa1.csv` (U.S. Grant) and `data/endpier4/B27.csv` (Ironton-Russell, MUX columns renamed to Strain/TT). Anomalies: `results/model_comparison_windows.csv`, variants `lstm_new_threshold` (default), `lstm_old_threshold`, `feedforward`, `isolation_forest`. B27 peak test MSE and the error/threshold ratio come from `results/b27_artifacts/b27/2mo_15d/Strain*/window_*.json`. Construction: `results/construction_log.csv`, and every result says it was read from a chart, not an official schedule.

File access is in `agent/data.py` so MySQL can replace it later. The agent does not open a database.

Risk weights in `config.py`: ratio 0.40, persistence 0.25, neighbors 0.20, construction 0.15. Each component is scaled to 0–1, the weighted average uses only components that exist, and the level is high at or above 0.66, medium at or above 0.33, otherwise low. A missing piece is the string `insufficient data`.

Thesis position labels T, W, DL, DU are not confirmed against file columns; the agent uses file channel names. The one confirmed alias is the thesis fault sensor: the 5.1.2 heading calls it Sensor DU and the paragraph calls it Sensor BU, and that channel is Grant Strain(5). After 11 June 2007 only Strain(5) dips and recovers, with a minimum of 820.73 on 2007-06-19. B27 "Sensor 3 (OPRWI)" is not tied to a file column.

`python eval/run_agent_eval.py` prints three scores. There is no LLM judge.

- Tool-selection accuracy is an exact match of the tool set. It shows the agent routes correctly. Precision and recall on tool names are printed beside it.
- Groundedness is the share of answers whose numbers all appear in a tool result or in the question. It shows the agent does not invent numbers. Failures are counted separately: answers that failed only because of a computed number (a sum, a difference, or rounding of those values), and answers with a number that appears nowhere in the tools or the question. A date or a calendar year is accepted when it is repeated, and is not used as an addend.
- Answer accuracy is the share of answers that contain every key fact. An out-of-scope question counts only when the answer abstains, using the same phrase list as the RAG eval. It shows the answer is useful. A plain number may be rounded within 0.001 or 0.01%. The `correct` column in `eval/agent_grading.csv` stays empty for a hand grade.

```bash
cd thesis_rag
python eval/build_agent_candidates.py
# review eval/agent_candidates.json, copy accepted rows to eval/agent_questions.json
python eval/run_agent_eval.py
AGENT_ENABLED=true python agent_react_once.py <<'EOF'
{"question": "Was B27 Strain(1) flagged in May 2016?"}
EOF
```

`POST /chatbot/agent` with `{"message": "..."}` returns `answer` and `trace`. It stays off until `AGENT_ENABLED=true`. Runs are appended to `agent/run_log.jsonl`.

## Layout

| File | Role |
|------|------|
| `config.py` | chunk size, overlap, top_k, models, `THESIS_PDF`, `RETRIEVER`, `MAX_PARENT_WORDS` |
| `latex_parse.py` / `pdf_parse.py` | sources |
| `chunking.py` | heading split + child windows; atomic tables/eqs/code |
| `ingest.py` | embed → Chroma |
| `retrieval.py` | dense search, BM25, and rerank for the Streamlit app |
| `rag.py` | retrieve + generate |
| `app.py` | Streamlit |
| `eval.py` | recall / keywords |
| `eval/retrievers.py` | eval and `/chatbot` retrieval, including hybrid rerank |
