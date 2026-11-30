#!/usr/bin/env python3
"""Protocol runner: gold eval with Recall@5, MRR, answer grades, no-RAG control."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from config import COLLECTION_NAME, collection_name_for
from eval import load_questions
from rag import answer, retrieve, sanitize_answer

_REFUSE = re.compile(
    r"\b(i don't know|i do not know|not (in|mentioned|specified|stated)|"
    r"no matching|cannot (find|answer)|isn't in the context|is not in the context)\b",
    re.I,
)


def _norm(text: str) -> str:
    return re.sub(r"[,:]", "", (text or "").lower())


def _haystack(parents) -> str:
    parts = []
    for p in parents:
        parts.append(" ".join([p.chapter, p.section, p.subsection, p.text]))
    return _norm(" ".join(parts))


def _needles(item: dict) -> List[str]:
    raw = item.get("expected_section") or ""
    if isinstance(raw, list):
        return [_norm(x) for x in raw if x]
    return [_norm(raw)] if raw else []


def _rank_of_hit(item: dict, parents) -> Optional[int]:
    needles = _needles(item)
    if not needles:
        return None
    for i, p in enumerate(parents, 1):
        blob = _norm(" ".join([p.chapter, p.section, p.subsection, p.text]))
        if any(n and n in blob for n in needles):
            return i
    return None


def _keyword_hits(keywords: List[str], text: str) -> int:
    blob = _norm(text)
    n = 0
    for k in keywords:
        kn = _norm(k)
        if kn and kn in blob:
            n += 1
    return n


def grade_answer(item: dict, answer_text: str, parents, refused: bool) -> str:
    qtype = item.get("type") or ""
    if qtype == "unanswerable":
        return "refused" if refused else "incorrect"
    if refused:
        return "refused"
    keys = item.get("expected_answer_keywords") or []
    hits = _keyword_hits(keys, answer_text)
    supported = _keyword_hits(keys, _haystack(parents))
    if keys and hits >= max(1, int(round(0.5 * len(keys)))):
        return "correct"
    if supported >= 1 and hits == 0:
        return "faithful"  # retrieved support exists but answer missed the fact
    if hits == 0:
        return "incorrect"
    return "faithful"


def eval_item(
    item: dict,
    collection_name: str,
    *,
    generate: bool,
    use_rag: bool,
    use_bm25: bool,
    rerank: bool,
) -> Dict[str, Any]:
    q = item["question"]
    parents = []
    if use_rag:
        parents = retrieve(
            q,
            collection_name=collection_name,
            use_bm25=use_bm25,
            rerank=rerank,
        )
    rank = _rank_of_hit(item, parents) if use_rag else None
    unans = (item.get("type") == "unanswerable")
    recall = True if unans else (rank is not None)
    mrr = 0.0 if unans else (1.0 / rank if rank else 0.0)
    answer_text = ""
    grade = ""
    refused = False
    if generate:
        payload = answer(
            q,
            collection_name=collection_name,
            use_bm25=use_bm25,
            rerank=rerank,
            use_rag=use_rag,
        )
        answer_text = sanitize_answer(payload.get("answer") or "")
        if answer_text.lower().startswith("assistant:"):
            answer_text = answer_text.split(":", 1)[1].strip()
        refused = bool(_REFUSE.search(answer_text))
        grade = grade_answer(item, answer_text, payload.get("parents") or parents, refused)
    return {
        "id": item.get("id"),
        "type": item.get("type"),
        "question": q,
        "expected_section": item.get("expected_section"),
        "recall@5": recall,
        "rank": rank,
        "mrr": mrr,
        "labels": [p.label() for p in parents],
        "grade": grade,
        "refused": refused,
        "answer": answer_text[:500],
    }


def summarize(rows: List[dict]) -> Dict[str, Any]:
    n = len(rows) or 1
    answerable = [r for r in rows if r.get("type") != "unanswerable"]
    unans = [r for r in rows if r.get("type") == "unanswerable"]
    na = len(answerable) or 1
    grades = {}
    for r in rows:
        g = r.get("grade") or ""
        if g:
            grades[g] = grades.get(g, 0) + 1
    by_type: Dict[str, List[dict]] = {}
    for r in rows:
        by_type.setdefault(r.get("type") or "?", []).append(r)
    type_recall = {
        t: sum(1 for r in rs if r["recall@5"]) / (len(rs) or 1) for t, rs in by_type.items()
    }
    return {
        "n": len(rows),
        "recall@5": sum(1 for r in answerable if r["recall@5"]) / na,
        "mrr": sum(r["mrr"] for r in answerable) / na,
        "unanswerable_refusal_rate": (
            sum(1 for r in unans if r.get("grade") == "refused") / (len(unans) or 1)
        ),
        "grades": grades,
        "recall_by_type": type_recall,
    }


def run_named(
    name: str,
    path: Path,
    collection: str,
    *,
    generate: bool,
    use_rag: bool,
    use_bm25: bool,
    rerank: bool,
) -> Dict[str, Any]:
    rows = [
        eval_item(
            item,
            collection,
            generate=generate,
            use_rag=use_rag,
            use_bm25=use_bm25,
            rerank=rerank,
        )
        for item in load_questions(path)
    ]
    payload = {
        "run": name,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "collection": collection,
        "use_rag": use_rag,
        "use_bm25": use_bm25,
        "rerank": rerank,
        "generate": generate,
        "summary": summarize(rows),
        "rows": rows,
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--questions", default=str(_PKG / "eval_questions.json"))
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument("--bm25", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    payload = run_named(
        args.name,
        Path(args.questions),
        args.collection,
        generate=args.generate,
        use_rag=not args.no_rag,
        use_bm25=args.bm25,
        rerank=args.rerank,
    )
    out = _PKG / "storage" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{args.name}.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    s = payload["summary"]
    print(
        f"{args.name}  recall@5={s['recall@5']:.2%}  MRR={s['mrr']:.3f}  "
        f"unans_refuse={s['unanswerable_refusal_rate']:.2%}  grades={s['grades']}"
    )
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
