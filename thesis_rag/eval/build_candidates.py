#!/usr/bin/env python3
"""Write eval/candidates.json from the indexed parents. Review before promoting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.retrievers import load_child_corpus
from rag import JsonParentStore

# (heading substring, category, question, key fact that must occur in that parent)
ANSWERABLE = [
    ("1.1 Background", "methodology", "Why does the thesis say visual bridge inspections are not enough?", "visual inspection"),
    ("1.2 Problem Statement", "methodology", "How does today's traffic on the Brent Spence Bridge compare with the traffic it was designed for?", "160,000"),
    ("2.1 Structural Health Monitoring", "methodology", "Which four pieces do the cited reviews say an integrated bridge monitor needs?", "early warning"),
    ("2.2 Sensor-Based", "methodology", "Why did conventional strain gauges lose accuracy in long field deployments, according to the literature review?", "environmental"),
    ("2.3 Wireless", "methodology", "What alternative to wired monitoring does the review describe for spreading sensors across a bridge?", "WSN"),
    ("2.4 Machine Learning", "methodology", "Why does the literature review say a finite-element update is a poor fit for live monitoring?", "real-time"),
    ("3.1 Local Data Acquisition", "hardware", "Which four pieces make up the cabinet that logs the bridge?", "CR1000Xe"),
    ("3.1.1 CR1000XE", "hardware", "What Campbell logger stores the field measurements, and on what memory?", "CR1000Xe"),
    ("3.1.2 AVW200", "hardware", "What does the AVW200 do to a vibrating wire before it reports a frequency?", "AVW200"),
    ("3.1.3 AM16/32B", "hardware", "What switching mode does this project use on the multiplexer?", "4x16"),
    ("3.1.4 Geokon 4200", "hardware", "How long is the standard Geokon 4200 gauge?", "153 mm"),
    ("3.2.1 Datalogger-AVW200", "hardware", "How does the logger talk to the vibrating-wire interface?", "RS-232"),
    ("3.2.2 Loggernet", "hardware", "What program runs on the logger to scan the gauges?", "CRBasic"),
    ("3.2.3 Battery", "hardware", "Which battery pack was used in the field endurance test, and how fast was the scan?", "PS150"),
    ("3.3.1 Setup Issues", "hardware", "What went wrong when the AVW200 and the logger were first wired together?", "AVW200"),
    ("3.3.2 Data Storage", "hardware", "How are the logger files collected from the field cabinet?", "Loggernet"),
    ("4.1 Graphical User Interface", "dashboard", "What sits in front of the React app on the university server?", "nginx"),
    ("4.1.1 Frontend Architecture", "dashboard", "Which front-end library draws the monitoring pages?", "React"),
    ("4.1.2 Display and Visualization", "dashboard", "How many structure locations can the monitor dropdown select?", "eight"),
    ("4.1.3 User Interaction", "dashboard", "Which public pages does the site expose besides the monitor?", "Contact"),
    ("4.2.1 Data Processing APIs", "dashboard", "What does the plot endpoint return when a gauge reading failed?", "/api/plot-data"),
    ("4.2.2 Data Ingestion Pipeline", "dashboard", "Where do the CSV files go before the website can plot them?", "MySQL"),
    ("4.2.3 Database Schema", "dashboard", "How is strain storage split across the piers?", "pier"),
    ("4.3.1 Overview and Model Selection", "methodology", "Why were autoencoders chosen instead of a classifier that needs labeled damage?", "unsupervised"),
    ("4.3.2 Feedforward Autoencoder", "methodology", "What loss does the feedforward autoencoder minimize?", "MSE"),
    ("4.3.3 LSTM Autoencoder", "methodology", "Which gate lets the LSTM discard part of its previous cell state?", "forget gate"),
    ("4.3.4 Reason for choosing", "methodology", "Which threshold multiplier left the healthy Grant gauges unmarked?", "no anomalies were found"),
    ("4.3.5 LSTM Architecture", "methodology", "How is the LSTM encoder stacked relative to the feedforward net?", "LSTM"),
    ("4.3.6 Decoder Design", "methodology", "How does the LSTM decoder turn its hidden state back into strain and temperature?", "linear layer"),
    ("4.3.7 Model Training", "methodology", "Which optimizer fits both autoencoders?", "Adam"),
    ("4.3.8 Event Persistence", "methodology", "Why is a single odd reading not treated as a damage event?", "persistence"),
    ("4.3.9 Effect of Sequence Length", "results", "Which window lengths were tried on the Ironton sensor?", "6, 12, 25, and 35"),
    ("5.1 U.S. Grant Bridge", "results", "What months does the U.S. Grant Bridge record cover?", "March"),
    ("5.1.1 Reconstruction Results", "results", "Which Grant gauge shows sudden dips of 100 to 250 units?", "Sensor W"),
    ("5.1.2 Sensor Fault", "results", "What does the thesis conclude about the June drops on Sensor BU?", "Sensor BU"),
    ("5.2 Ironton-Russell Bridge", "results", "Which bridge's construction log is used as the real-event check?", "Ironton"),
    ("5.2.1 Results by Sensor", "results", "What does the thesis show for segment B27 during the construction window?", "B27"),
    ("6.1 Conclusions", "results", "Which two bridges were used to test the LSTM autoencoder?", "Grant"),
    ("6.2 Future Work", "methodology", "What synthetic test does the thesis say should be run on the clean Grant record?", "temperature-adjusted"),
    ("5 Results and Outputs", "results", "Which two bridges does the results chapter score with the final LSTM?", "Ironton-Russell"),
]

OUT_OF_SCOPE = [
    ("What is the OPRBI sensor, and where is it mounted on this bridge?", "OPRBI does not appear in the thesis."),
    ("How many lanes does the Akashi Kaikyo Bridge carry?", "That bridge is not in the thesis."),
    ("What caisson depth was used for the Brooklyn Bridge towers?", "The Brooklyn Bridge is not discussed."),
    ("What yield strength of steel was specified for the Millau Viaduct deck?", "The Millau Viaduct is not in the thesis."),
    ("What are the axle-load factors in Eurocode traffic model LM1?", "Eurocode load models are not in the thesis."),
    ("How many attention heads did Vaswani use in the Transformer, and where is that model applied here?", "The thesis does not use a Transformer."),
    ("What is the current street price of a Campbell CR1000XE?", "No price is given."),
    ("When was the Golden Gate Bridge main cable last replaced?", "The Golden Gate Bridge is not in the thesis."),
]


def label(rec: dict) -> str:
    return " ".join(p for p in (rec.get("chapter"), rec.get("section"), rec.get("subsection")) if p)


def main() -> None:
    parents = JsonParentStore().records()
    children = load_child_corpus().children
    used = set()
    rows = []
    for substr, category, question, fact in ANSWERABLE:
        matches = []
        for rec in parents:
            pid = rec["parent_id"]
            if pid in used:
                continue
            if substr.lower() in label(rec).lower():
                matches.append(rec)
        if not matches:
            raise SystemExit(f"no parent for {substr!r}")
        # Prefer the most specific heading (longest label).
        rec = min(matches, key=lambda r: len(label(r)))
        text = (rec.get("text") or "")
        if fact.lower() not in text.lower() and fact.lower() not in label(rec).lower():
            raise SystemExit(f"fact {fact!r} not in {label(rec)}")
        child = next(c["child_id"] for c in children if c["parent_id"] == rec["parent_id"])
        used.add(rec["parent_id"])
        rows.append(
            {
                "id": f"c{len(rows)+1:02d}",
                "question": question,
                "key_facts": [fact],
                "category": category,
                "answerable": True,
                "source_chunk_id": child,
                "parent_id": rec["parent_id"],
                "source_heading": label(rec),
            }
        )
    if len(rows) != 40:
        raise SystemExit(f"expected 40 answerable candidates, got {len(rows)}")
    for question, why in OUT_OF_SCOPE:
        rows.append(
            {
                "id": f"c{len(rows)+1:02d}",
                "question": question,
                "key_facts": [],
                "category": "out_of_scope",
                "answerable": False,
                "source_chunk_id": None,
                "parent_id": None,
                "note": why,
            }
        )
    path = Path(__file__).resolve().parent / "candidates.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} candidates → {path}")


if __name__ == "__main__":
    main()
