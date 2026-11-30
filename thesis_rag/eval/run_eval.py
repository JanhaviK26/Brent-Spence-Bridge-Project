#!/usr/bin/env python3
"""Content-based eval for the thesis chatbot.

Does not change how the Streamlit app retrieves or answers. Retrieval modes
here are separate from thesis_rag/retrieval.py.

Examples:
  python eval/run_eval.py --retriever dense
  python eval/run_eval.py --retriever all --paraphrases
  python eval/run_eval.py --retriever hybrid_rerank --generate
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import LLM_MODEL, LLM_NUM_CTX, OLLAMA_BASE_URL, SYSTEM_PROMPT, estimated_tokens
from eval.judge import (
    abstains,
    judge_contains,
    judge_correctness,
    judge_faithfulness,
    judge_relevance,
    model_ready,
)
from eval.metrics import mean, percentile, retrieval_scores, scorable_facts
from eval.retrievers import MODES, CrossEncoderReranker, load_child_corpus, retrieve
from rag import JsonParentStore, format_context, sanitize_answer
from retrieval import ParentContext

QUESTIONS_PATH = _ROOT / "eval_questions.json"
PARAPHRASE_PATH = _ROOT / "eval" / "paraphrases.json"
RESULTS_DIR = _ROOT / "eval" / "results"
AUDIT_PATH = _ROOT / "eval" / "judge_audit.csv"


def load_questions(path: Path = QUESTIONS_PATH) -> List[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_parent(passage: Dict[str, Any]) -> ParentContext:
    return ParentContext(
        parent_id=passage.get("parent_id") or "",
        text=passage.get("text") or "",
        chapter="",
        section=passage.get("label") or "",
        subsection="",
        source_file="",
    )


def generate_answer(question: str, passages: List[Dict[str, Any]], seed: int = 0) -> Dict[str, Any]:
    import urllib.request

    context = format_context([_as_parent(p) for p in passages])
    user = (
        f"{SYSTEM_PROMPT}\n\nNotes:\n{context or '(no matching notes)'}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    body = json.dumps(
        {
            "model": LLM_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0, "seed": seed, "num_ctx": LLM_NUM_CTX},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    text = sanitize_answer(((payload.get("message") or {}).get("content") or ""))
    return {
        "answer": text,
        "generation_s": elapsed,
        "context_tokens": estimated_tokens(context),
    }


def score_question(
    item: dict,
    mode: str,
    corpus,
    store,
    k: int,
    rrf_k: int,
    reranker,
    do_generate: bool,
    judge_model: Optional[str],
    seed: int,
) -> Dict[str, Any]:
    facts = item.get("key_facts") or []
    answerable = bool(item.get("answerable", True))
    if answerable and not scorable_facts(facts):
        return {
            "id": item.get("id"),
            "question": item.get("question"),
            "answerable": True,
            "scored": False,
            "reason": "key_facts are TODO",
        }
    packed = retrieve(
        item["question"],
        mode,
        k=k,
        corpus=corpus,
        store=store,
        rrf_k=rrf_k,
        reranker=reranker,
    )
    passages = packed["passages"]
    scores = retrieval_scores(facts, passages) if scorable_facts(facts) else None
    hit = bool(scores["recall@5"]) if scores else False
    hit_source = "exact"
    llm_contains = None
    if scores and not hit and judge_model:
        llm_contains = judge_contains(judge_model, item["question"], passages, seed)
        if llm_contains is True:
            hit = True
            hit_source = "llm_judge"
    if scores is not None:
        scores["llm_contains_enough"] = llm_contains
        scores["recall_source"] = hit_source

    row: Dict[str, Any] = {
        "id": item.get("id"),
        "question": item.get("question"),
        "category": item.get("category"),
        "answerable": answerable,
        "reference_answer": item.get("reference_answer") or "",
        "scored": bool(answerable and scores),
        "retrieved": [
            {
                "rank": p["rank"],
                "parent_id": p["parent_id"],
                "child_id": p["child_id"],
                "label": p["label"],
                "preview": (p.get("text") or "")[:200],
            }
            for p in passages
        ],
        "hit": hit if scores else None,
        "hit_exact": bool(scores.get("recall@5")) if scores else None,
        "first_hit_rank": scores.get("first_hit_rank") if scores else None,
        "metrics": scores,
        "retrieval_s": packed["retrieval_s"],
        "rerank_s": packed["rerank_s"],
    }
    if do_generate:
        gen = generate_answer(item["question"], passages, seed=seed)
        row["answer"] = gen["answer"]
        row["generation_s"] = gen["generation_s"]
        row["context_tokens"] = gen["context_tokens"]
        row["abstained"] = abstains(gen["answer"])
        if judge_model and answerable and item.get("reference_answer"):
            row["correctness"] = judge_correctness(
                judge_model, item["question"], item.get("reference_answer") or "", gen["answer"], seed
            )
            row["faithfulness"] = judge_faithfulness(
                judge_model, item["question"], passages, gen["answer"], seed
            )
            row["relevance"] = judge_relevance(judge_model, item["question"], gen["answer"], seed)
        elif judge_model and not item.get("answerable", True):
            row["correctness"] = None
    return row


def paraphrase_report(questions, paraphrases, mode, corpus, store, k, rrf_k, reranker) -> Dict[str, Any]:
    by_id = {q["id"]: q for q in questions}
    checked = 0
    matched = 0
    details = []
    for qid, variants in paraphrases.items():
        item = by_id.get(qid)
        if not item or not scorable_facts(item.get("key_facts") or []):
            continue
        original = retrieve(item["question"], mode, k=k, corpus=corpus, store=store, rrf_k=rrf_k, reranker=reranker)
        original_hit = retrieval_scores(item["key_facts"], original["passages"]).get("recall@5")
        for text in variants:
            alt = retrieve(text, mode, k=k, corpus=corpus, store=store, rrf_k=rrf_k, reranker=reranker)
            alt_hit = retrieval_scores(item["key_facts"], alt["passages"]).get("recall@5")
            same = bool(original_hit) == bool(alt_hit)
            checked += 1
            matched += int(same)
            details.append(
                {
                    "id": qid,
                    "paraphrase": text,
                    "original_hit": original_hit,
                    "variant_hit": alt_hit,
                    "match": same,
                }
            )
    return {
        "n_variants": checked,
        "match_rate": (matched / checked) if checked else None,
        "details": details,
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [r for r in rows if r.get("scored")]
    def col(key, sub=None):
        vals = []
        for row in scored:
            if sub:
                vals.append((row.get(sub) or {}).get(key))
            else:
                vals.append(row.get(key))
        return mean([v for v in vals if isinstance(v, (int, float))])

    summary = {
        "n": len(scored),
        "recall@1": mean([1.0 if (r.get("metrics") or {}).get("recall@1") else 0.0 for r in scored]),
        "recall@3": mean([1.0 if (r.get("metrics") or {}).get("recall@3") else 0.0 for r in scored]),
        "recall@5": mean([1.0 if (r.get("metrics") or {}).get("recall@5") else 0.0 for r in scored]),
        "mrr": col("mrr", "metrics"),
        "context_precision@5": col("context_precision@5", "metrics"),
        "retrieval_s_p50": percentile([r.get("retrieval_s") for r in scored], 50),
        "retrieval_s_p95": percentile([r.get("retrieval_s") for r in scored], 95),
        "rerank_s_p50": percentile([r.get("rerank_s") or 0.0 for r in scored], 50),
        "rerank_s_p95": percentile([r.get("rerank_s") or 0.0 for r in scored], 95),
    }
    generated = [r for r in rows if "answer" in r]
    if generated:
        summary["generation_s_p50"] = percentile([r.get("generation_s") for r in generated], 50)
        summary["generation_s_p95"] = percentile([r.get("generation_s") for r in generated], 95)
        summary["context_tokens_mean"] = mean([r.get("context_tokens") for r in generated])
        judged = [r for r in generated if r.get("correctness")]
        if judged:
            summary["correctness"] = mean([(r.get("correctness") or {}).get("score") for r in judged])
            faith = [r.get("faithfulness") or {} for r in generated if r.get("faithfulness")]
            summary["faithfulness"] = mean([f.get("supported_fraction") for f in faith])
            summary["fully_grounded_rate"] = (
                mean([1.0 if f.get("fully_grounded") else 0.0 for f in faith]) if faith else None
            )
            summary["relevance_mean"] = mean([r.get("relevance") for r in generated if r.get("relevance") is not None])
        oos = [r for r in generated if r.get("answerable") is False]
        ans = [r for r in generated if r.get("answerable") is not False]
        summary["correct_abstention_rate"] = (
            mean([1.0 if r.get("abstained") else 0.0 for r in oos]) if oos else None
        )
        summary["false_abstention_rate"] = (
            mean([1.0 if r.get("abstained") else 0.0 for r in ans]) if ans else None
        )
        summary["n_out_of_scope"] = len(oos)
        summary["misclassified_abstention"] = misclassified_abstentions(generated)
    return summary


def misclassified_abstentions(rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Out-of-scope answers that did not abstain, and answerable answers that did."""
    found = []
    for row in rows:
        if "answer" not in row:
            continue
        abstained = bool(row.get("abstained"))
        if row.get("answerable") is False and not abstained:
            kind = "missed abstention"
        elif row.get("answerable") is not False and abstained:
            kind = "false abstention"
        else:
            continue
        found.append(
            {
                "id": row.get("id") or "",
                "kind": kind,
                "answer": row.get("answer") or "",
            }
        )
    return found


def print_abstention(summary: Dict[str, Any]) -> None:
    if "correct_abstention_rate" not in summary:
        return
    correct = summary.get("correct_abstention_rate")
    false = summary.get("false_abstention_rate")
    correct_s = "n/a" if correct is None else f"{correct:.0%}"
    false_s = "n/a" if false is None else f"{false:.0%}"
    print(
        f"  abstention  correct {correct_s} on {summary.get('n_out_of_scope', 0)} out-of-scope"
        f"  false {false_s} on answerable"
    )
    for item in summary.get("misclassified_abstention") or []:
        print(f"  {item['kind']}  {item['id']}")
        print(f"    {item['answer'][:500]}")


def _timed_questions(questions: List[dict]) -> List[dict]:
    return [
        item
        for item in questions
        if item.get("answerable", True) and scorable_facts(item.get("key_facts") or [])
    ]


def measure_latency(mode, questions, corpus, store, k, rrf_k, reranker) -> Dict[str, Any]:
    """One warm-up pass, then three timed passes. Times are per question."""
    items = _timed_questions(questions)

    def once():
        retrieval, rerank, total = [], [], []
        for item in items:
            packed = retrieve(
                item["question"],
                mode,
                k=k,
                corpus=corpus,
                store=store,
                rrf_k=rrf_k,
                reranker=reranker,
            )
            retrieval.append(packed["retrieval_s"])
            rerank.append(packed["rerank_s"])
            total.append(packed["retrieval_s"] + packed["rerank_s"])
        return retrieval, rerank, total

    once()
    retrieval, rerank, total = [], [], []
    for _ in range(3):
        a, b, c = once()
        retrieval.extend(a)
        rerank.extend(b)
        total.extend(c)
    return {
        "warmup_passes": 1,
        "passes": 3,
        "n_questions": len(items),
        "retrieval_s_p50": percentile(retrieval, 50),
        "retrieval_s_p95": percentile(retrieval, 95),
        "rerank_s_p50": percentile(rerank, 50),
        "rerank_s_p95": percentile(rerank, 95),
        "total_s_p50": percentile(total, 50),
        "total_s_p95": percentile(total, 95),
    }


def hardware_note(reranker=None) -> Dict[str, Any]:
    import platform

    note: Dict[str, Any] = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "system": platform.platform(),
    }
    try:
        import torch

        note["torch"] = torch.__version__
        note["cuda"] = bool(torch.cuda.is_available())
        note["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception as exc:
        note["torch_error"] = str(exc)
    if reranker is not None:
        try:
            model = reranker._load()
            device = next(model.model.parameters()).device
            note["cross_encoder_device"] = str(device)
        except Exception as exc:
            note["cross_encoder_device"] = f"unavailable ({exc})"
    try:
        import urllib.request

        with urllib.request.urlopen(OLLAMA_BASE_URL.rstrip("/") + "/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
        note["ollama_ps"] = [
            {"name": m.get("name"), "size": m.get("size"), "processor": (m.get("details") or {})}
            for m in payload.get("models") or []
        ]
    except Exception:
        note["ollama_ps"] = []
    return note


def write_grading_sheet(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "question",
        "category",
        "answerable",
        "reference_answer",
        "generated_answer",
        "retrieved_passages",
        "correct",
        "abstained",
        "notes",
    ]
    previous: Dict[str, Dict[str, str]] = {}
    if path.is_file():
        backup = path.with_name("human_grading_prev.csv")
        shutil.copyfile(path, backup)
        with path.open(newline="", encoding="utf-8") as handle:
            for rec in csv.DictReader(handle):
                if rec.get("id"):
                    previous[rec["id"]] = rec
        print(f"Previous grades → {backup.name}")
    kept = 0
    changed = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(fieldnames=fieldnames, f=handle)
        writer.writeheader()
        for row in rows:
            if "answer" not in row:
                continue
            passages = []
            for passage in row.get("retrieved") or []:
                preview = (passage.get("preview") or "").replace("\n", " ")
                passages.append(
                    f"[{passage.get('rank')}] {passage.get('parent_id')} {passage.get('child_id')} | {preview}"
                )
            new_answer = row.get("answer") or ""
            prior = previous.get(row.get("id") or "") or {}
            old_correct = (prior.get("correct") or "").strip()
            old_answer = prior.get("generated_answer") or ""
            correct = ""
            notes = ""
            if old_correct and old_answer == new_answer:
                correct = old_correct
                notes = prior.get("notes") or ""
                kept += 1
            elif old_correct:
                notes = "changed"
                changed += 1
            writer.writerow(
                {
                    "id": row.get("id"),
                    "question": row.get("question"),
                    "category": row.get("category"),
                    "answerable": "true" if row.get("answerable") else "false",
                    "reference_answer": row.get("reference_answer") or "",
                    "generated_answer": new_answer,
                    "retrieved_passages": " || ".join(passages),
                    "correct": correct,
                    "abstained": "yes" if row.get("abstained") else "no",
                    "notes": notes,
                }
            )
    print(f"Grading sheet → {path}  kept {kept} grades  changed {changed}")


def write_audit(rows: List[Dict[str, Any]], seed: int, path: Path = AUDIT_PATH) -> None:
    samples = []
    for row in rows:
        if row.get("correctness"):
            samples.append(
                {
                    "question_id": row.get("id"),
                    "metric": "correctness",
                    "judge_label": row["correctness"].get("label"),
                    "human_label": "",
                }
            )
        faith = row.get("faithfulness") or {}
        for claim in (faith.get("claims") or [])[:1]:
            samples.append(
                {
                    "question_id": row.get("id"),
                    "metric": "faithfulness",
                    "judge_label": "supported" if claim.get("supported") else "unsupported",
                    "human_label": "",
                }
            )
        if row.get("relevance") is not None:
            samples.append(
                {
                    "question_id": row.get("id"),
                    "metric": "relevance",
                    "judge_label": str(row.get("relevance")),
                    "human_label": "",
                }
            )
    if not samples:
        return
    rng = random.Random(seed)
    picked = samples if len(samples) <= 15 else rng.sample(samples, 15)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["question_id", "metric", "judge_label", "human_label"]
        )
        writer.writeheader()
        writer.writerows(picked)


def run_one(mode: str, args, questions, paraphrases, corpus, store) -> Path:
    reranker = CrossEncoderReranker(args.rerank_model) if mode == "hybrid_rerank" else None
    use_judge = bool(args.judge) and (args.generate or args.llm_hit_fallback)
    judge_model = args.judge_model if use_judge else None
    if judge_model and not model_ready(judge_model):
        print(
            f"Judge model '{judge_model}' is not in Ollama. "
            f"Retrieval will still run. Pull it with: ollama pull {judge_model}"
        )
        judge_model = None
    rows = []
    for item in questions:
        print(f"  {item.get('id')} {mode}", flush=True)
        rows.append(
            score_question(
                item,
                mode,
                corpus,
                store,
                k=args.k,
                rrf_k=args.rrf_k,
                reranker=reranker,
                do_generate=args.generate,
                judge_model=judge_model,
                seed=args.seed,
            )
        )
    para = None
    if args.paraphrases:
        para = paraphrase_report(questions, paraphrases, mode, corpus, store, args.k, args.rrf_k, reranker)
    latency = None
    if args.latency:
        print(f"  latency {mode}: warm-up + 3 passes", flush=True)
        latency = measure_latency(mode, questions, corpus, store, args.k, args.rrf_k, reranker)
    summary = summarize(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "created_at": stamp,
        "retriever": mode,
        "k": args.k,
        "rrf_k": args.rrf_k,
        "rerank_model": args.rerank_model if mode == "hybrid_rerank" else None,
        "generator": LLM_MODEL if args.generate else None,
        "judge": args.judge_model if judge_model else None,
        "summary": summary,
        "latency": latency,
        "hardware": hardware_note(reranker) if args.latency else None,
        "paraphrase_robustness": para,
        "questions": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{stamp}_{mode}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.generate and judge_model:
        write_audit(rows, args.seed)
    if args.grading_sheet:
        write_grading_sheet(rows, _ROOT / "eval" / "human_grading.csv")
    misses = [r["id"] for r in rows if r.get("scored") and not (r.get("metrics") or {}).get("recall@5")]
    print(
        f"{mode}  n={summary['n']}  recall@1 {summary['recall@1']:.0%}  "
        f"recall@3 {summary['recall@3']:.0%}  recall@5 {summary['recall@5']:.0%}  "
        f"mrr {summary['mrr']:.2f}  precision@5 {summary['context_precision@5']:.0%}  "
        f"misses {', '.join(misses) or '-'}  → {path.name}"
    )
    if latency:
        print(
            f"  latency p50/p95  retrieval {latency['retrieval_s_p50']:.3f}/{latency['retrieval_s_p95']:.3f}s"
            f"  rerank {latency['rerank_s_p50']:.3f}/{latency['rerank_s_p95']:.3f}s"
            f"  total {latency['total_s_p50']:.3f}/{latency['total_s_p95']:.3f}s"
        )
    if args.generate:
        print_abstention(summary)
    return path


def run_production(questions: List[dict], k: int, rerank_model: str) -> None:
    """Send every question through Flask /chatbot/chat and compare passage ids."""
    import os
    import urllib.error
    import urllib.request

    from eval.metrics import percentile

    base = os.environ.get("TRIAGE_URL", "http://127.0.0.1:5001").rstrip("/")
    reranker = CrossEncoderReranker(rerank_model)
    reranker._load()

    def post(question: str) -> Dict[str, Any]:
        body = json.dumps({"message": question}).encode("utf-8")
        req = urllib.request.Request(
            base + "/chatbot/chat",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")

    try:
        post(questions[0]["question"])
    except Exception as exc:
        print(f"production check could not reach {base}/chatbot/chat ({exc})")
        return
    times: List[float] = []
    mismatches = []
    for item in questions:
        print(f"  {item.get('id')} production", flush=True)
        started = time.perf_counter()
        try:
            remote = post(item["question"])
        except (urllib.error.URLError, TimeoutError) as exc:
            times.append(time.perf_counter() - started)
            mismatches.append({"id": item.get("id"), "error": str(exc)})
            continue
        times.append(time.perf_counter() - started)
        local = retrieve(item["question"], "hybrid_rerank", k=k, reranker=reranker)
        local_ids = [(p.get("parent_id"), p.get("child_id")) for p in local.get("passages") or []]
        remote_ids = [
            (p.get("parent_id"), p.get("child_id")) for p in remote.get("passage_ids") or []
        ]
        if local_ids != remote_ids:
            mismatches.append(
                {
                    "id": item.get("id"),
                    "eval": local_ids,
                    "triage": remote_ids,
                }
            )
    payload = {
        "endpoint": base + "/chatbot/chat",
        "n": len(questions),
        "warmup_excluded": 1,
        "mismatches": mismatches,
        "n_mismatch": len(mismatches),
        "latency_s_p50": percentile(times, 50) if times else None,
        "latency_s_p95": percentile(times, 95) if times else None,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{stamp}_production.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"production  n={len(questions)}  mismatches {len(mismatches)}  "
        f"e2e p50/p95 {payload['latency_s_p50']:.3f}/{payload['latency_s_p95']:.3f}s  → {path.name}"
    )
    for item in mismatches:
        print(f"  mismatch {item.get('id')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Content-based thesis RAG evaluation")
    parser.add_argument("--retriever", default="dense", choices=[*MODES, "all"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--judge-model", default="qwen2.5:7b")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Call llama3.2 at temperature 0. Does not call the judge.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also score with the local judge. Off by default after the audit disagreed.",
    )
    parser.add_argument(
        "--llm-hit-fallback",
        action="store_true",
        help="With --judge, ask the judge when exact key facts miss.",
    )
    parser.add_argument("--paraphrases", action="store_true")
    parser.add_argument(
        "--latency",
        action="store_true",
        help="Time retrieval over 3 passes after one warm-up, on answerable questions.",
    )
    parser.add_argument(
        "--grading-sheet",
        action="store_true",
        help="Write eval/human_grading.csv. Requires --generate.",
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--production",
        action="store_true",
        help="Send every question to the local Flask /chatbot/chat and compare passage ids.",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.production:
        run_production(questions, args.k, args.rerank_model)
        return
    paraphrases = json.loads(PARAPHRASE_PATH.read_text(encoding="utf-8"))
    corpus = load_child_corpus()
    store = JsonParentStore()
    modes = list(MODES) if args.retriever == "all" else [args.retriever]
    for mode in modes:
        run_one(mode, args, questions, paraphrases, corpus, store)


if __name__ == "__main__":
    main()
