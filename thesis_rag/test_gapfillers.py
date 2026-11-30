"""Offline checks for hybrid retrieval, routing, the risk model, and the agent loop."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

os.environ.setdefault("THESIS_USE_DENSE", "0")

from agent_graph import run_agent
from eval_agent import AGENT_CASES, keyword_support
from retrieval import ChildHit, ParentContext, hybrid_retrieve
from risk_model import LEVELS, score_sensor
from tools_runtime import ANOMALY, RAG, RISK, route_tools


class _Store:
    def __init__(self, rows):
        self._rows = {row["parent_id"]: row for row in rows}

    def get(self, parent_id):
        return self._rows.get(parent_id)

    def records(self):
        return list(self._rows.values())


class _DenseOnly:
    def search(self, query, top_k):
        return [
            ChildHit(
                child_id="c1",
                text="unrelated",
                score=0.99,
                parent_id="noise",
                metadata={},
            )
        ]


def test_hybrid_rerank_promotes_lexical_parent():
    rows = [
        {
            "parent_id": "noise",
            "text": "background motivation inventory of bridges and inspections",
            "chapter": "1",
            "section": "intro",
            "subsection": "",
            "source_file": "t",
        },
        {
            "parent_id": "mux",
            "text": "The AM16/32B multiplexer uses mechanical relays to connect each sensor channel.",
            "chapter": "3",
            "section": "3.1.3 AM16/32B Multiplexer",
            "subsection": "",
            "source_file": "t",
        },
    ]
    parents = hybrid_retrieve(
        "What does the maintenance doc say about the multiplexer relays?",
        _DenseOnly(),
        _Store(rows),
        use_bm25=True,
        rerank=True,
    )
    assert parents, "hybrid retrieval returned nothing"
    assert parents[0].parent_id == "mux"
    assert parents[0].bm25_score > 0
    assert parents[0].rerank_score >= parents[-1].rerank_score


def test_router_matches_harness_cases():
    for case in AGENT_CASES:
        assert route_tools(case["question"]) == case["tools"], case["question"]


def test_agent_anomaly_and_risk_loop():
    anomaly = run_agent("Is Strain(5) anomalous?", use_llm=False)
    assert anomaly["tools"] == [ANOMALY]
    assert "plan:anomaly_detector" in anomaly["trace"]
    assert "act:anomaly_detector" in anomaly["trace"]
    assert "observe:anomaly_detector" in anomaly["trace"]
    assert "Strain(5)" in anomaly["answer"]
    assert anomaly["observations"][0]["anomalous"] in (True, False)

    risk = run_agent("What's the risk level for Strain(8)?", use_llm=False)
    assert risk["tools"] == [RISK]
    assert risk["observations"][0]["risk_level"] in LEVELS
    assert "Strain(8)" in risk["answer"]

    both = run_agent("Is Strain(5) anomalous and what is the risk level?", use_llm=False)
    assert both["tools"] == [ANOMALY, RISK]
    assert both["trace"].count("observe:anomaly_detector") == 1
    assert both["trace"].count("observe:risk_scorer") == 1


def test_risk_model_holds_out_the_sensor():
    scored = score_sensor("Strain(5)")
    assert scored["risk_level"] in LEVELS
    assert scored["scoring"] == "leave_one_sensor_out"
    assert scored["model"] == "xgboost"
    assert set(scored["probabilities"]) == set(LEVELS)
    assert scored["sensor"] == "Strain(5)"


def test_maintenance_doc_retrieval_is_bm25():
    result = run_agent("What does the maintenance doc say about the multiplexer?", use_llm=False)
    assert result["tools"] == [RAG]
    passages = result["observations"][0]["passages"]
    blob = " ".join(p["text"] for p in passages).lower()
    assert "multiplexer" in blob
    support = keyword_support(
        {"expected_answer_keywords": ["multiplexer", "AM16"]},
        [
            ParentContext(
                parent_id=p["parent_id"],
                text=p["text"],
                chapter="",
                section=p["label"],
                subsection="",
                source_file="",
            )
            for p in passages
        ],
    )
    assert support == 1.0


def _main() -> None:
    tests = [
        test_hybrid_rerank_promotes_lexical_parent,
        test_router_matches_harness_cases,
        test_agent_anomaly_and_risk_loop,
        test_risk_model_holds_out_the_sensor,
        test_maintenance_doc_retrieval_is_bm25,
    ]
    for fn in tests:
        fn()
        print("ok", fn.__name__)


if __name__ == "__main__":
    _main()
