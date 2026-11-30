#!/usr/bin/env python3
"""Retrieval groundedness and agent-routing accuracy.

Retrieval: for each thesis question, dense-only vs hybrid (BM25 + dense + rerank).
Groundedness is the fraction of expected keywords that appear in the retrieved
parent text (the answer is only allowed to use that text).

Agent: a fixed set of phrasings with the tool set the router must call.
Risk: leave-one-sensor-out accuracy of the XGBoost scorer against the rubric.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from agent_graph import run_agent
from eval import load_questions
from rag import JsonParentStore, retrieve
from retrieval import hybrid_retrieve
from risk_model import loso_accuracy
from tools_runtime import route_tools

AGENT_CASES = [
    {"question": "Is sensor X anomalous?", "tools": ["anomaly_detector"]},
    {"question": "What does the maintenance doc say about this?", "tools": ["thesis_rag"]},
    {"question": "What's the risk level?", "tools": ["risk_scorer"]},
    {"question": "Is sensor Strain(5) anomalous?", "tools": ["anomaly_detector"]},
    {"question": "Did Strain(3) flag anything unusual?", "tools": ["anomaly_detector"]},
    {"question": "What does the maintenance doc say about the multiplexer?", "tools": ["thesis_rag"]},
    {"question": "What does the thesis say about the Geokon strain gauge?", "tools": ["thesis_rag"]},
    {"question": "What's the risk level for Strain(8)?", "tools": ["risk_scorer"]},
    {"question": "How dangerous is Strain(2) right now?", "tools": ["risk_scorer"]},
    {
        "question": "Is Strain(5) anomalous and what is the risk level?",
        "tools": ["anomaly_detector", "risk_scorer"],
    },
    {
        "question": "What does the thesis say about anomaly detection thresholds?",
        "tools": ["anomaly_detector", "thesis_rag"],
    },
]


def _blob(parents) -> str:
    return " ".join(
        " ".join([p.chapter, p.section, p.subsection, p.text]) for p in parents
    ).lower()


def keyword_support(item: dict, parents) -> float:
    keywords = [k.lower() for k in item.get("expected_answer_keywords") or []]
    if not keywords:
        return 0.0
    blob = _blob(parents)
    return sum(1 for key in keywords if key in blob) / len(keywords)


def section_hit(item: dict, parents) -> bool:
    needle = (item.get("expected_section") or "").lower()
    return bool(needle) and needle in _blob(parents)


def _dense_only(question: str, store, searcher):
    return hybrid_retrieve(question, searcher, store, use_bm25=False, rerank=False)


def retrieval_report(generate: bool = False) -> Dict[str, Any]:
    from rag import ChromaChildSearcher, ollama_up
    from config import COLLECTION_NAME, parent_store_path_for

    questions = load_questions()
    if questions and "expected_section" not in questions[0]:
        raise SystemExit(
            "Section recall moved to content recall. Run: python eval/run_eval.py --retriever dense"
        )
    store = JsonParentStore(parent_store_path_for(COLLECTION_NAME))
    searcher = None
    dense_error = None
    if not ollama_up():
        dense_error = "Ollama is not running; dense leg skipped"
    else:
        try:
            searcher = ChromaChildSearcher(COLLECTION_NAME)
        except Exception as exc:
            dense_error = str(exc)

    rows = []
    for item in questions:
        hybrid = retrieve(item["question"], use_bm25=True, rerank=True)
        dense = []
        if searcher is not None:
            try:
                dense = _dense_only(item["question"], store, searcher)
            except Exception as exc:
                dense_error = str(exc)
        row = {
            "question": item["question"],
            "hybrid_recall": section_hit(item, hybrid),
            "dense_recall": section_hit(item, dense) if dense or searcher is not None else None,
            "hybrid_groundedness": keyword_support(item, hybrid),
            "dense_groundedness": keyword_support(item, dense) if searcher is not None else None,
            "hybrid_labels": [p.label() for p in hybrid],
        }
        if generate:
            from rag import answer

            text = (answer(item["question"]).get("answer") or "").lower()
            keys = [k.lower() for k in item.get("expected_answer_keywords") or []]
            row["answer_keyword_rate"] = (
                sum(1 for key in keys if key in text) / len(keys) if keys else 0.0
            )
        rows.append(row)

    n = len(rows) or 1
    def avg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else None

    return {
        "n": len(rows),
        "hybrid_recall@5": sum(1 for r in rows if r["hybrid_recall"]) / n,
        "dense_recall@5": avg("dense_recall"),
        "hybrid_groundedness": avg("hybrid_groundedness"),
        "dense_groundedness": avg("dense_groundedness"),
        "dense_error": dense_error,
        "rows": rows,
    }


def agent_report() -> Dict[str, Any]:
    rows = []
    for case in AGENT_CASES:
        got = route_tools(case["question"])
        result = run_agent(case["question"], use_llm=False)
        ok = got == case["tools"] and result["tools"] == case["tools"]
        rows.append(
            {
                "question": case["question"],
                "expected": case["tools"],
                "routed": got,
                "ran": result["tools"],
                "trace": result["trace"],
                "ok": ok,
            }
        )
    n = len(rows) or 1
    return {"accuracy": sum(1 for r in rows if r["ok"]) / n, "n": len(rows), "rows": rows}


def print_retrieval(report: Dict[str, Any]) -> None:
    print("Retrieval (section recall and keyword support in retrieved parents)")
    print(
        f"  hybrid recall@5 {report['hybrid_recall@5']:.0%}   "
        f"groundedness {report['hybrid_groundedness']:.0%}"
    )
    if report.get("dense_recall@5") is not None:
        print(
            f"  dense  recall@5 {report['dense_recall@5']:.0%}   "
            f"groundedness {report['dense_groundedness']:.0%}"
        )
    else:
        print(f"  dense skipped ({report.get('dense_error')})")
    for row in report["rows"]:
        mark = "Y" if row["hybrid_recall"] else "N"
        print(f"  [{mark}] {row['hybrid_groundedness']:.0%}  {row['question'][:68]}")


def print_agent(report: Dict[str, Any]) -> None:
    print(f"\nAgent routing accuracy {report['accuracy']:.0%}  (n={report['n']})")
    for row in report["rows"]:
        mark = "Y" if row["ok"] else "N"
        print(f"  [{mark}] {row['question'][:68]}")
        if not row["ok"]:
            print(f"      expected {row['expected']} ran {row['ran']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="Also score LLM answers (slow).")
    parser.add_argument("--agent-only", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    if not args.agent_only:
        print_retrieval(retrieval_report(generate=args.generate))
    if not args.retrieval_only:
        print_agent(agent_report())
        risk = loso_accuracy()
        print(
            f"\nRisk model leave-one-sensor-out accuracy {risk['accuracy']:.0%}  "
            f"(n={risk['n']} rows, rubric labels, unexplained rate held out of features)"
        )


if __name__ == "__main__":
    main()
