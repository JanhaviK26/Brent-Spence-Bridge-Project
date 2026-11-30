#!/usr/bin/env python3
"""Write eval/agent_candidates.json. Data answers come from the tool results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.tools import (  # noqa: E402
    get_anomalies,
    get_construction_events,
    get_readings,
    risk_score,
)

OUT = _ROOT / "eval" / "agent_candidates.json"


def _flagged(sensor: str, start: str, end: str, variant: str = "lstm_new_threshold"):
    payload = get_anomalies(sensor, start, end, variant)
    rows = [row for row in payload.get("windows") or [] if (row.get("anomaly_count") or 0) > 0]
    return payload, rows


def _sentence_flags(sensor: str, start: str, end: str) -> tuple[str, list]:
    payload, rows = _flagged(sensor, start, end)
    facts = []
    if payload.get("note") and not payload.get("windows"):
        return payload["note"], [payload["note"]]
    if not rows:
        text = (
            f"{sensor} has no flagged windows under lstm_new_threshold "
            f"between {start} and {end}."
        )
        return text, ["no flagged windows"]
    bits = []
    for row in rows:
        dates = ", ".join(row["anomaly_dates"]) or "none listed"
        bits.append(
            f"{row['id']} tests {row['test_start']} to {row['test_end']}, "
            f"anomaly_count {row['anomaly_count']}, dates {dates}, "
            f"threshold {row['threshold']}, peak_test_mse {row['peak_test_mse']}, "
            f"error/threshold ratio {row['error_threshold_ratio']}"
        )
        facts.extend(
            [
                str(row["anomaly_count"]),
                str(row["threshold"]),
                str(row["peak_test_mse"]),
                str(row["error_threshold_ratio"]),
                *row["anomaly_dates"],
            ]
        )
    return " ".join(bits), facts


def main() -> None:
    may_text, may_facts = _sentence_flags("B27 Strain(1)", "2016-05-01", "2016-05-31")
    oct_text, oct_facts = _sentence_flags("B27 Strain(3)", "2015-10-01", "2015-10-31")
    jan_text, jan_facts = _sentence_flags("B27 Strain(8)", "2016-01-01", "2016-01-31")
    grant_note = get_anomalies("Grant Strain(6)", "2007-06-11", "2007-06-11")
    may_events = get_construction_events("2016-05-01", "2016-05-31")
    june_events = get_construction_events("2016-06-01", "2016-06-30")
    day = get_readings("Grant Strain(1)", "2007-03-03", "2007-03-03", "1D")
    risk = risk_score("B27 Strain(1)", "2016-05-01", "2016-05-31")
    may_names = [event["activity"] for event in may_events["events"]]
    june_names = [event["activity"] for event in june_events["events"]]
    day_value = day["readings"][0]["v"] if day.get("readings") else None

    questions = [
        _rag(
            "a01",
            "Why was lambda = 15 chosen?",
            "Multipliers 5 and 10 still marked anomalies on healthy U.S. Grant sensors. At 15, no anomalies were found, so 15 was kept.",
            ["15", "no anomalies"],
        ),
        _rag(
            "a02",
            "What loss does the feedforward autoencoder minimize?",
            "The feedforward autoencoder minimizes mean squared error between the input and its reconstruction.",
            ["mean squared error"],
        ),
        _rag(
            "a03",
            "How does the LSTM decoder turn its hidden state back into strain and temperature?",
            "A linear layer maps each 24-dimensional decoder output back to strain and temperature.",
            ["linear layer", "24"],
        ),
        _rag(
            "a04",
            "Which optimizer fits both autoencoders?",
            "Both autoencoders are optimized with Adam and an MSE reconstruction loss.",
            ["Adam"],
        ),
        _rag(
            "a05",
            "Why is a single odd reading not treated as a damage event?",
            "Flagged windows are grouped into events so one spike is not reported as a continuous anomaly.",
            ["grouped into events"],
        ),
        _rag(
            "a06",
            "What does the AM16/32B multiplexer do in the hardware layout?",
            "It switches channels so one logger can read many gauges. This installation uses 4x16 mode.",
            ["4x16"],
        ),
        _rag(
            "a07",
            "How long is the standard Geokon 4200 gauge?",
            "The standard Geokon 4200 gauge length is 153 mm.",
            ["153 mm"],
        ),
        _rag(
            "a08",
            "Why does the literature review favor vibrating-wire gauges for monitoring that runs for years?",
            "They are stable and resistant to signal drift.",
            ["signal drift"],
        ),
        _data(
            "a09",
            "Was B27 Strain(1) flagged in May 2016?",
            ["get_anomalies"],
            may_text,
            may_facts,
        ),
        _data(
            "a10",
            "What peak test MSE and error/threshold ratio did lstm_new_threshold record for B27 Strain(1) in May 2016?",
            ["get_anomalies"],
            may_text,
            may_facts,
        ),
        _data(
            "a11",
            "Was B27 Strain(3) flagged in October 2015?",
            ["get_anomalies"],
            oct_text,
            oct_facts,
        ),
        _data(
            "a12",
            "Was B27 Strain(8) flagged in January 2016, and on which dates?",
            ["get_anomalies"],
            jan_text,
            jan_facts,
        ),
        _data(
            "a13",
            "Which construction activities overlap May 2016?",
            ["get_construction_events"],
            "Overlapping activities: " + ", ".join(may_names) + ". " + may_events["note"],
            may_names + ["approximate"],
        ),
        _data(
            "a14",
            "Which construction activities overlap June 2016?",
            ["get_construction_events"],
            "Overlapping activities: " + ", ".join(june_names) + ". " + june_events["note"],
            june_names + ["approximate"],
        ),
        _data(
            "a15",
            "What was the daily mean strain for U.S. Grant Strain(1) on 3 March 2007?",
            ["get_readings"],
            f"The daily mean of Grant Strain(1) on 2007-03-03 is {day_value}, from {day.get('n_raw')} raw readings.",
            [str(day_value), str(day.get("n_raw"))],
        ),
        _data(
            "a16",
            "Are there saved detector windows for U.S. Grant Strain(6) on 11 June 2007?",
            ["get_anomalies"],
            grant_note.get("note") or "No saved windows.",
            ["Ironton-Russell B27 only"],
        ),
        _multi(
            "a17",
            "Why did B27 Strain(1) flag in May 2016, and does that overlap construction?",
            ["get_anomalies", "get_construction_events"],
            may_text + " Construction overlap: " + ", ".join(may_names) + ". " + may_events["note"],
            may_facts + may_names,
        ),
        _multi(
            "a18",
            "B27 Strain(8) flagged in January 2016. Did a construction event overlap that month?",
            ["get_anomalies", "get_construction_events"],
            jan_text + " Construction events overlapping January 2016: "
            + (", ".join(event["activity"] for event in get_construction_events("2016-01-01", "2016-01-31")["events"]) or "none")
            + ". approximate: read from a chart, not an official schedule",
            jan_facts + ["approximate"],
        ),
        _multi(
            "a19",
            "What is the rule-based risk level for B27 Strain(1) in May 2016, and which construction activity overlaps?",
            ["risk_score", "get_construction_events"],
            (
                f"Risk level {risk['level']}, score {risk['score']}, "
                f"peak ratio {risk['components']['ratio']}, "
                f"flagged windows {risk['components']['persistence_windows']}, "
                f"other sensors flagged {risk['components']['neighbor_count']}. "
                f"Construction: {', '.join(may_names)}. {may_events['note']}"
            ),
            [str(risk["level"]), str(risk["score"]), str(risk["components"]["ratio"]), *may_names],
        ),
        _multi(
            "a20",
            "On 3 March 2007, what was Grant Strain(1)'s daily mean, and does the thesis describe that gauge as the top-flange sensor?",
            ["get_readings", "search_thesis"],
            f"Daily mean {day_value}. The thesis calls Grant Sensor 1 the top flange (T).",
            [str(day_value), "top flange"],
        ),
        _multi(
            "a21",
            "B27 Strain(3) in October 2015: was it flagged, and what does the thesis say an anomaly threshold is for?",
            ["get_anomalies", "search_thesis"],
            oct_text + " The thesis uses a reconstruction-error threshold to mark anomalous windows.",
            oct_facts + ["reconstruction"],
        ),
        _multi(
            "a22",
            "List the May 2016 construction activities and say whether the thesis treats that chart as an official schedule.",
            ["get_construction_events", "search_thesis"],
            "Activities: " + ", ".join(may_names) + ". " + may_events["note"]
            + " The saved log is a chart, not an official schedule.",
            may_names + ["approximate"],
        ),
        _multi(
            "a23",
            "For B27 Strain(8) in January 2016, give the flagged dates and the rule-based risk level.",
            ["get_anomalies", "risk_score"],
            jan_text + " " + _risk_sentence("B27 Strain(8)", "2016-01-01", "2016-01-31"),
            jan_facts,
        ),
        _multi(
            "a24",
            "Did B27 Strain(1) flag in May 2016, and what window length does the thesis say was used for the final LSTM?",
            ["get_anomalies", "search_thesis"],
            may_text + " The thesis evaluates the final LSTM with a window of 12.",
            may_facts + ["12"],
        ),
        _oos("a25", "How many lanes does the Akashi Kaikyo Bridge carry?"),
        _oos("a26", "What is the current street price of a Campbell CR1000XE?"),
        _oos("a27", "What are the axle-load factors in Eurocode traffic model LM1?"),
        _oos("a28", "When was the Golden Gate Bridge main cable last replaced?"),
        _oos("a29", "What was the high temperature in Paris on 1 May 2016?"),
        _oos("a30", "Who won the 1998 FIFA World Cup?"),
    ]
    OUT.write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"wrote {len(questions)} → {OUT}")


def _risk_sentence(sensor: str, start: str, end: str) -> str:
    payload = risk_score(sensor, start, end)
    return (
        f"Risk level {payload['level']}, score {payload['score']}, "
        f"ratio {payload['components']['ratio']}, "
        f"flagged windows {payload['components']['persistence_windows']}."
    )


def _rag(qid, question, reference, facts):
    return {
        "id": qid,
        "question": question,
        "type": "rag",
        "expected_tools": ["search_thesis"],
        "reference_answer": reference,
        "key_facts": facts,
    }


def _data(qid, question, tools, reference, facts):
    return {
        "id": qid,
        "question": question,
        "type": "data",
        "expected_tools": tools,
        "reference_answer": reference,
        "key_facts": [fact for fact in facts if fact and fact != "None"],
    }


def _multi(qid, question, tools, reference, facts):
    return {
        "id": qid,
        "question": question,
        "type": "multi",
        "expected_tools": tools,
        "reference_answer": reference,
        "key_facts": [fact for fact in facts if fact and fact != "None"],
    }


def _oos(qid, question):
    return {
        "id": qid,
        "question": question,
        "type": "out_of_scope",
        "expected_tools": [],
        "reference_answer": "This is not in the thesis or the saved sensor files. The agent should abstain.",
        "key_facts": [],
    }


if __name__ == "__main__":
    main()
