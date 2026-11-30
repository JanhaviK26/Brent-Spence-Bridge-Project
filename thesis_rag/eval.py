#!/usr/bin/env python3
"""Recall@5 (expected section in retrieved parents) and keyword hit rate.

Can re-ingest at chunk sizes 150/300/500 with contextual prefix on/off and
print a comparison table. Default: evaluate the index that already exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from config import COLLECTION_NAME, collection_name_for
from ingest import run_ingest
from rag import answer, retrieve

QUESTIONS_PATH = _PKG / "eval_questions.json"


def load_questions(path: Path = QUESTIONS_PATH) -> List[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _haystack(parents) -> str:
    parts = []
    for p in parents:
        parts.append(" ".join([p.chapter, p.section, p.subsection, p.text]))
    return " ".join(parts).lower()


def score_question(item: dict, collection_name: str, generate: bool) -> Dict[str, Any]:
    q = item["question"]
    needle = (item.get("expected_section") or "").lower()
    keywords = [k.lower() for k in item.get("expected_answer_keywords") or []]
    parents = retrieve(q, collection_name=collection_name)
    recall = bool(needle) and needle in _haystack(parents)
    answer_text = ""
    keyword_hits = 0
    if generate:
        payload = answer(q, collection_name=collection_name)
        answer_text = payload.get("answer") or ""
        low = answer_text.lower()
        keyword_hits = sum(1 for k in keywords if k in low)
    else:
        # Retrieval-only: keywords scored against parent text (cheap RAM pass).
        low = _haystack(parents)
        keyword_hits = sum(1 for k in keywords if k in low)
        answer_text = "(generation skipped)"
    denom = max(1, len(keywords))
    return {
        "question": q,
        "recall@5": recall,
        "keyword_hit_rate": keyword_hits / denom,
        "n_parents": len(parents),
        "labels": [p.label() for p in parents],
        "answer_preview": answer_text[:240],
    }


def run_suite(
    collection_name: str,
    generate: bool,
) -> Dict[str, Any]:
    rows = [score_question(item, collection_name, generate) for item in load_questions()]
    n = len(rows) or 1
    return {
        "collection": collection_name,
        "recall@5": sum(1 for r in rows if r["recall@5"]) / n,
        "keyword_hit_rate": sum(r["keyword_hit_rate"] for r in rows) / n,
        "rows": rows,
    }


def print_table(suites: List[Dict[str, Any]]) -> None:
    print(f"{'collection':<28} {'recall@5':>10} {'keyword':>10}")
    print("-" * 50)
    for s in suites:
        print(f"{s['collection']:<28} {s['recall@5']:>10.2%} {s['keyword_hit_rate']:>10.2%}")


def main() -> None:
    questions = load_questions()
    if questions and "key_facts" in questions[0]:
        print("eval_questions.json is content-based (key_facts), not section recall.")
        print("  python coverage_check.py")
        print("  python eval/run_eval.py --retriever dense")
        print("  python eval/run_eval.py --retriever all --paraphrases")
        print("  python eval/run_eval.py --retriever hybrid --generate")
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Ingest 150/300/500 × contextual on/off, then score each index.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Call the LLM for keyword scoring (slower, more RAM).",
    )
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--chunk-sizes", default="150,300,500")
    args = parser.parse_args()

    suites: List[Dict[str, Any]] = []
    if args.compare:
        sizes = [int(x) for x in args.chunk_sizes.split(",") if x.strip()]
        for size in sizes:
            for contextual in (False, True):
                name = collection_name_for(size, contextual)
                if not args.skip_ingest:
                    print(f"\n=== ingest chunk={size} contextual={contextual} → {name} ===")
                    run_ingest(chunk_size=size, overlap=None, contextual=contextual, collection_name=name)
                print(f"=== eval {name} ===")
                suites.append(run_suite(name, generate=args.generate))
        print("\nComparison")
        print_table(suites)
    else:
        suites.append(run_suite(args.collection, generate=args.generate))
        print_table(suites)
        print()
        for row in suites[0]["rows"]:
            mark = "Y" if row["recall@5"] else "N"
            print(f"  [{mark}] {row['question'][:70]}")
            print(f"      keywords={row['keyword_hit_rate']:.0%} parents={row['labels']}")


if __name__ == "__main__":
    main()
