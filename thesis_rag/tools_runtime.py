"""Tools the agent can call. Each one reads data that already exists on disk.

anomaly_detector  — saved per-sensor detector table
thesis_rag        — hybrid BM25 + dense retrieval over the thesis parents
risk_scorer       — XGBoost leave-one-sensor-out risk level
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

ANOMALY = "anomaly_detector"
RAG = "thesis_rag"
RISK = "risk_scorer"

# A channel is called anomalous when the saved detector rate clears this cutoff
# or the raw anomaly count is at least this many scored windows.
ANOMALY_RATE_CUTOFF = 0.02
ANOMALY_COUNT_CUTOFF = 30
PREFERRED_VARIANT = "lstm_new_threshold"

_SENSOR = re.compile(
    r"(?:strain|sensor|gauge|channel)\s*\(?\s*(\d{1,2})\s*\)?",
    re.IGNORECASE,
)


def parse_sensor(question: str) -> Optional[str]:
    match = _SENSOR.search(question or "")
    if not match:
        return None
    return f"Strain({int(match.group(1))})"


def anomaly_detector(question: str) -> Dict[str, Any]:
    from risk_model import PREFERRED_VARIANT as variant
    from risk_model import _f, load_rows

    sensor = parse_sensor(question)
    rows = load_rows()
    if not sensor:
        return {
            "tool": ANOMALY,
            "error": "Name a channel, for example Strain(5).",
            "anomalous": None,
        }
    sensor_rows = [row for row in rows if row.get("sensor") == sensor]
    if not sensor_rows:
        return {
            "tool": ANOMALY,
            "sensor": sensor,
            "anomalous": None,
            "error": f"No saved detector row for {sensor}.",
            "known_sensors": sorted({row.get("sensor") or "" for row in rows}),
        }
    chosen = next((row for row in sensor_rows if row.get("variant") == variant), sensor_rows[0])
    rate = _f(chosen, "anomaly_rate")
    count = int(_f(chosen, "anomaly_count"))
    scored = int(_f(chosen, "scored_windows"))
    anomalous = rate >= ANOMALY_RATE_CUTOFF or count >= ANOMALY_COUNT_CUTOFF
    return {
        "tool": ANOMALY,
        "sensor": sensor,
        "variant": chosen.get("variant"),
        "anomaly_rate": rate,
        "anomaly_count": count,
        "scored_windows": scored,
        "explained_rate": _f(chosen, "explained_rate"),
        "unexplained_rate": _f(chosen, "unexplained_rate"),
        "anomalous": anomalous,
        "cutoff": {"anomaly_rate": ANOMALY_RATE_CUTOFF, "anomaly_count": ANOMALY_COUNT_CUTOFF},
        "source": "results/model_comparison_by_variant.csv",
    }


def thesis_rag(question: str) -> Dict[str, Any]:
    """Same retrieve() the eval uses. The cross-encoder stays in the retriever server."""
    from retriever_client import fetch_passages

    try:
        packed = fetch_passages(question, k=5)
    except Exception as exc:
        return {"tool": RAG, "error": str(exc), "passages": [], "retrieval": "dense"}
    passages = []
    for passage in (packed.get("passages") or [])[:5]:
        passages.append(
            {
                "label": passage.get("label") or "",
                "parent_id": passage.get("parent_id"),
                "child_id": passage.get("child_id"),
                "text": (passage.get("text") or "")[:1200],
                "rank": passage.get("rank"),
            }
        )
    return {
        "tool": RAG,
        "retrieval": packed.get("mode") or "hybrid_rerank",
        "n_passages": len(passages),
        "passages": passages,
    }


def risk_scorer(question: str) -> Dict[str, Any]:
    from risk_model import score_all, score_sensor

    sensor = parse_sensor(question)
    if not sensor:
        board = score_all()
        top = [
            {"sensor": row.get("sensor"), "risk_level": row.get("risk_level")}
            for row in board[:5]
            if not row.get("error")
        ]
        return {
            "tool": RISK,
            "sensor": None,
            "note": "No channel named. Highest leave-one-sensor-out scores on lstm_new_threshold.",
            "ranking": top,
            "risk_level": (top[0]["risk_level"] if top else None),
            "model": "xgboost",
        }
    scored = score_sensor(sensor)
    scored["tool"] = RISK
    return scored


TOOLS = {
    ANOMALY: anomaly_detector,
    RAG: thesis_rag,
    RISK: risk_scorer,
}


def route_tools(question: str) -> List[str]:
    """Which tools a question needs, in plan order. Empty intent falls through to RAG."""
    q = (question or "").lower()
    chosen: List[str] = []
    if re.search(r"\banomal|\boutlier|\bflagged|\bflags\b|\bunusual|\bfault\b", q):
        chosen.append(ANOMALY)
    if re.search(r"\brisk\b|\bdanger|\bhazard|\bhow safe\b", q):
        chosen.append(RISK)
    if re.search(
        r"\bdoc\b|\bdocument|\bmaintenance|\bmanual|\bthesis|\bwhat does\b|"
        r"\baccording to\b|\bnotes\b|\bpaper\b|\bmultiplexer\b|\bhardware\b",
        q,
    ):
        chosen.append(RAG)
    if not chosen:
        chosen.append(RAG)
    return chosen
