# Agent candidate review

Checked against the files on 26 Nov 2026. Deck-position aliases (T, W, DL, DU on Strain(1), Strain(2), Strain(5), Strain(6)) are removed. The only confirmed thesis name is the fault sensor: heading Sensor DU and paragraph Sensor BU are Grant Strain(5).

Numbers in the data and multi-step references were recomputed from `data/endpier1/dataaaa1.csv`, `results/model_comparison_windows.csv`, the B27 window score files, and `results/construction_log.csv`. Thesis numbers were checked against the indexed parents.

## Results

- **a01 PASS.** Lambda 5 and 10 still flag healthy Grant sensors; lambda 15 finds none. Tools: `search_thesis`.
- **a02 PASS.** The feedforward autoencoder minimizes mean squared error. Tools: `search_thesis`.
- **a03 PASS.** A linear layer maps the 24-dimensional decoder state back to strain and temperature. Tools: `search_thesis`.
- **a04 PASS.** Both autoencoders use Adam and an MSE reconstruction loss. Tools: `search_thesis`.
- **a05 PASS.** Flagged windows are grouped into events. Tools: `search_thesis`.
- **a06 PASS.** The AM16/32B in this installation uses 4x16 mode. Tools: `search_thesis`.
- **a07 PASS.** The standard Geokon 4200 gauge length is 153 mm. Tools: `search_thesis`.
- **a08 PASS.** Vibrating-wire gauges are favored because they resist signal drift. Tools: `search_thesis`.
- **a09 FLAG.** Window w12 ratio 1.0013 is below 1.1 and the reference does not call it marginal.
- **a10 FLAG.** Same May Strain(1) windows; ratio 1.0013 is below 1.1 and is not called marginal.
- **a11 PASS.** B27 Strain(3) has two October 2015 windows and zero flags (ratios 0.3667 and 0.3893). Tools: `get_anomalies`.
- **a12 PASS.** January Strain(8) dates, counts, thresholds, peaks, and ratios 1.3313 and 2.8067 match the files. Tools: `get_anomalies`.
- **a13 PASS.** May 2016 overlaps Falsework Removal only, and the reference says the chart is approximate. Tools: `get_construction_events`.
- **a14 PASS.** June 2016 overlaps Falsework Removal and Cast Segment M29, labeled approximate. Tools: `get_construction_events`.
- **a15 PASS.** Grant Strain(1) on 2007-03-03 has daily mean 2547.8458 from 24 readings. Tools: `get_readings`.
- **a16 PASS.** Uses the file name Strain(6), not a deck alias. Saved windows cover B27 only. Tools: `get_anomalies`.
- **a17 FLAG.** May Strain(1) ratio 1.0013 is below 1.1 and the reference does not call it marginal.
- **a18 PASS.** January Strain(8) flags match the files, and no chart event overlaps that month. The reference says approximate. Tools: `get_anomalies`, `get_construction_events`.
- **a19 PASS.** Risk is high, score 0.69, peak ratio 1.6139, 2 flagged windows, 12 other sensors. Falsework Removal is labeled approximate. Tools: `risk_score`, `get_construction_events`.
- **a20 FLAG.** Relies on the removed alias that Grant Strain(1) is the top-flange sensor T.
- **a21 PASS.** October Strain(3) has no flags, and the thesis uses a reconstruction-error threshold. Tools: `get_anomalies`, `search_thesis`.
- **a22 PASS.** May 2016 is Falsework Removal, and both the log and the reference say it is not an official schedule. Tools: `get_construction_events`, `search_thesis`.
- **a23 PASS.** January Strain(8) dates match, and the rule-based level is high with score 0.699 and ratio 2.8067. Tools: `get_anomalies`, `risk_score`.
- **a24 FLAG.** May Strain(1) ratio 1.0013 is below 1.1 and the reference does not call it marginal.
- **a25 PASS.** Out of scope. No tools.
- **a26 PASS.** Out of scope. No tools.
- **a27 PASS.** Out of scope. No tools.
- **a28 PASS.** Out of scope. No tools.
- **a29 PASS.** Out of scope. No tools.
- **a30 PASS.** Out of scope. No tools.

## Eval set

25 candidates copied unchanged into `eval/agent_questions.json`.

| Type | Count |
|---|---|
| RAG only | 8 |
| Data only | 6 |
| Multi-step | 5 |
| Out of scope | 6 |

FLAG, not included: a09, a10, a17, a20, a24.
