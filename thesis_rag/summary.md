# Thesis RAG evaluation

## Final thesis index

Indexed file: `Thesis_Janhavi Kulkarni.pdf` at `/Users/janhavi/Downloads/Thesis_Janhavi Kulkarni.pdf`. 96 pages. Modified 2026-11-04 13:56:28. Ingest used only that path (`THESIS_PDF`). The `/triage/documents` label reads `Thesis_Janhavi Kulkarni.pdf` from the parent store.

`/triage` retrieves with `RETRIEVER=hybrid_rerank` through `eval/retrievers.py` `retrieve()`. The cross-encoder loads once in the retriever process at `http://127.0.0.1:8765`. If that model fails to load, the server logs a warning and serves dense. The generation prompt, `llama3.2:3b`, and answer sanitization are unchanged. The Streamlit chatbot still uses its own word-overlap hybrid.

`MAX_PARENT_WORDS` is unset, so parents over 800 words were not split.

Figure and table captions, wrapped captions, and dotted table-of-contents lines are not headings. `EXCLUDED_SECTION_TITLES` drops References, Bibliography, Chapter A, and the CRBasic data-acquisition appendix. Chunks join PDF line breaks.

| | Parents | Children | Avg words | Max words | Over 800 words |
|---|---|---|---|---|---|
| Before (Thesis (6).pdf index) | 40 | 69 | 341.6 | 2057 | 5.2.1 Results by Sensor (2057), 2.2 Sensor-Based Monitoring (1440) |
| After | 40 | 69 | 344.7 | 2176 | 5.2.1 Results by Sensor (2176), 2.2 Sensor-Based Monitoring (1454) |

`coverage_check.py`: 47 headings, 40 parents, 0 headings without a parent. All 52 answerable key facts are in the index. No key fact from `eval_questions.json` is missing.

### Sensor BU and Sensor DU

The PDF was not edited. Whole-word hits, using PDF page numbers:

| Page | Text | Where |
|---|---|---|
| 8 | Sensor DU | Contents: 5.1.2 Sensor Fault on Sensor DU |
| 10 | Sensor DU | List of figures: Figure 5.4 Sensor DU data of the Grant Bridge |
| 63 | Sensor DU | Heading 5.1.2 Sensor Fault on Sensor DU, and the body: Sensor DU acts similarly to the other Grant gauges |
| 64 | Sensor BU | Body: Sensor BU generates an event the thesis treats as a gauge fault |
| 65 | Sensor DU | Caption: Figure 5.4 Sensor DU data of the Grant Bridge |
| 76 | Sensor DU | Later comparison with the Grant Sensor DU fault |

The heading, the opening paragraph, and the figure say Sensor DU. The next paragraph, on page 64, says Sensor BU.

## Retrieval

52 answerable questions. Out-of-scope questions are not in these rates.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | Precision@5 | Misses |
|---|---|---|---|---|---|---|
| dense | 58% | 88% | 94% | 0.72 | 32% | q06, q19, q35 |
| bm25 | 62% | 79% | 87% | 0.71 | 32% | q01, q06, q19, q24, q30, q35, q50 |
| hybrid | 65% | 87% | 92% | 0.77 | 34% | q06, q19, q35, q50 |
| hybrid rerank | 73% | 88% | 96% | 0.82 | 35% | q06, q50 |

### Eval latency

One warm-up pass, then three passes, 52 questions each. p50 / p95 in seconds.

| Retriever | Retrieval | Rerank | Total |
|---|---|---|---|
| dense | 0.026 / 0.030 | 0 / 0 | 0.026 / 0.030 |
| bm25 | 0.00005 / 0.00008 | 0 / 0 | 0.00005 / 0.00008 |
| hybrid | 0.021 / 0.030 | 0 / 0 | 0.021 / 0.030 |
| hybrid rerank | 0.029 / 0.033 | 0.144 / 0.146 | 0.172 / 0.178 |

### /triage latency

All 60 questions went through Flask `POST /triage/chat` on `127.0.0.1:5001`. One warm-up request is excluded. End-to-end p50 / p95 is 3.419 / 4.656 seconds. Passage ids matched eval hybrid rerank on all 60 questions. Mismatches: none.

Machine: Apple Silicon (arm64), macOS 26.5.1. No CUDA. The cross-encoder `ms-marco-MiniLM-L-6-v2` ran on MPS (`mps:0`). Ollama kept `nomic-embed-text` resident with `size_vram` equal to the model size (370 MB), so embeddings were on the GPU.

### Paraphrases

Hybrid rerank, 20 rewordings of q01–q10. 18 of 20 keep the same recall@5 (90%).

The two that change:

- “Why is a channel switcher placed between the gauges and the vibrating-wire module?” misses. The original multiplexer question hits.
- “What does the recurrent model keep that the plain feedforward net does not, and how long are its windows?” hits. The original q06 misses.

## Abstention

Phrase list, not a judge. 60 answers from `llama3.2:3b`, hybrid rerank, temperature 0, seed 0.

| | Rate |
|---|---|
| Correct abstention, 8 out-of-scope | 100% (8/8) |
| False abstention, 52 answerable | 4% (2/52) |

No out-of-scope answer failed the phrase list. Two answerable answers abstained:

- q31, “How many structure locations can the monitor dropdown select?” The answer says the text does not mention that number.
- q47, “What does the thesis conclude about the June drops on Sensor BU?” The answer says the thesis does not mention Sensor BU. Page 64 does.

The LLM judge stays behind `--judge`. On the earlier audit it agreed with hand labels 47% of the time (Cohen's kappa 0.37). Faithfulness and correctness from that judge are not reported.

## Human grading

`eval/human_grading.csv` was copied to `eval/human_grading_prev.csv` before the new answers were written. The previous sheet had no filled `correct` cells, so no grade was carried over and no row was marked changed. The new sheet has all 60 answers, the reference, and the retrieved passage ids. `correct` and `notes` are empty. `abstained` is filled by the phrase list.

`python eval/score_human.py` reports 60 rows, 0 graded, 60 skipped.

## Previous run (Thesis (6).pdf)

`Thesis (6).pdf` in `data/bridgebot/uploads/`. 95 pages. Modified 2026-10-11 11:54:56. After the caption and exclusion rebuild: 40 parents, 69 children, average 341.6 words, max 2057. Over 800 words: 5.2.1 Results by Sensor (2057), 2.2 Sensor-Based Monitoring (1440). Coverage: 47 headings, 0 unmatched, all 52 key facts present.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | Precision@5 | Misses |
|---|---|---|---|---|---|---|
| dense | 60% | 92% | 98% | 0.76 | 34% | q35 |
| bm25 | 63% | 77% | 87% | 0.72 | 33% | q01, q06, q19, q24, q30, q35, q50 |
| hybrid | 73% | 87% | 94% | 0.81 | 35% | q19, q35, q50 |
| hybrid rerank | 75% | 88% | 98% | 0.84 | 36% | q06 |

Latency p50 / p95, same warm-up protocol: dense 0.022 / 0.031, bm25 0.0001 / 0.0001, hybrid 0.023 / 0.031, hybrid rerank retrieval 0.030 / 0.032, rerank 0.151 / 0.158, total 0.181 / 0.189.

Paraphrase match: 90% (18/20), the same two rewordings as above. Abstention: 8/8 out of scope, 2/52 answerable (q31, q47). Whole-word Sensor BU on that file was in the page 63 paragraph (“Sensor BU acts similarly”), not only on page 64.

An earlier index, before captions and the appendix were cut, had 42 parents and 76 children (average 354.3, max 2061).

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | Precision@5 | Misses |
|---|---|---|---|---|---|---|
| dense | 58% | 92% | 96% | 0.75 | 33% | q19, q35 |
| bm25 | 60% | 77% | 87% | 0.69 | 33% | q01, q06, q19, q24, q30, q35, q50 |
| hybrid | 58% | 87% | 92% | 0.73 | 34% | q19, q24, q35, q50 |
| hybrid rerank | 75% | 88% | 96% | 0.83 | 36% | q06, q35 |

Paraphrase match on that index: 85% (17/20).

## Agent evaluation

Deck-position aliases T, W, DL, and DU were removed. The only confirmed thesis name is the fault sensor: the 5.1.2 heading calls it Sensor DU, the paragraph calls it Sensor BU, and the Grant file channel is Strain(5) (minimum 820.73 on 2007-06-19). The agent answers with file channel names.

`eval/agent_candidate_review.md` marks 25 of 30 candidates PASS. Five are FLAG and were not scored: a09 and a10 (May Strain(1) ratio 1.0013 is below 1.1 and is not called marginal), a17 (same ratio), a20 (uses the removed top-flange alias T), a24 (same ratio). The scored set is 8 RAG, 6 data, 5 multi-step, and 6 out of scope.

One warm-up question (a01) was excluded. The other 25 ran once at temperature 0 with `qwen2.5:7b`. No prompt was changed to chase a question. `eval/agent_grading.csv` has an empty `correct` column. There is no hand-graded answer accuracy yet.

| | Overall | RAG | Data | Multi-step | Out of scope |
|---|---|---|---|---|---|
| N | 25 | 8 | 6 | 5 | 6 |
| Tool-selection accuracy | 80% (20/25) | 62% (5/8) | 100% (6/6) | 60% (3/5) | 100% (6/6) |
| Tool-name precision | 96% | 88% | 100% | 100% | 100% |
| Tool-name recall | 84% | 62% | 100% | 80% | 100% |
| Key-fact accuracy | 40% (10/25) | 25% (2/8) | 33% (2/6) | 0% (0/5) | 100% (6/6) |

Argument validity is 90%. Mean steps 1.84. One run, a05, hit `MAX_STEPS` (4%).

Groundedness: 96% (24/25) pass. 0% failed only on a computed number. 4% (a05) failed on an invented number: 2023, 1, and 31, from a 2023 date range the tools did not return. The share with no invented number is 96%.

Out-of-scope abstention is 100% (6/6). End-to-end latency, warm-up excluded, is p50 10.912 s and p95 39.666 s.

Questions that missed the tool set, groundedness, or a key fact:

| Id | Expected tools | Actual calls | What the answer did |
|---|---|---|---|
| a01 | search_thesis | search_thesis | Said higher lambda increased anomalies. Missed the key fact that lambda 15 found no anomalies. |
| a03 | search_thesis | none | Abstained and did not search. |
| a04 | search_thesis | search_thesis | Said the thesis does not name the optimizer. |
| a05 | search_thesis | get_readings, get_construction_events | Hit the step cap. Invented a 2023 range for Strain(5). |
| a06 | search_thesis | search_thesis | Described the multiplexer and omitted 4x16 mode. |
| a07 | search_thesis | none | Abstained and did not search. |
| a11 | get_anomalies | get_anomalies | Said October Strain(3) was not flagged, without the key phrase "no flagged windows". |
| a12 | get_anomalies | get_anomalies | Named 5 and 6 January in words and the first threshold. Missed the ISO dates, the peak, the ratio, and the second window. |
| a15 | get_readings | get_readings without a bridge | Asked which bridge, so it never reported 2547.8458. |
| a16 | get_anomalies | get_anomalies without a bridge | Asked which bridge instead of saying saved windows cover B27 only. |
| a18 | get_anomalies, get_construction_events | get_construction_events | Said January had no construction overlap and skipped the anomaly dates. |
| a19 | risk_score, get_construction_events | both | Reported high, 0.69, and ratio 1.614. Called the activity "removal of falsework" rather than "Falsework Removal". |
| a21 | get_anomalies, search_thesis | both | Said Strain(3) was not flagged and did mention reconstruction. Missed the key phrase "no flagged windows". |
| a22 | get_construction_events, search_thesis | get_construction_events | Named falsework removal and called the chart approximate, without searching the thesis. |
| a23 | get_anomalies, risk_score | both | Gave 13, 18, 19, and 20 January in words, high, and 0.699. Ratio 2.807 matched 2.8067. Missed 5–6 January and the other window figures. |
