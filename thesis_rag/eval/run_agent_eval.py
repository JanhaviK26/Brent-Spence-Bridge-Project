#!/usr/bin/env python3
"""Evaluate the ReAct agent. No LLM judge.

Reads eval/agent_questions.json (approved questions). Candidates live in
eval/agent_candidates.json until you copy the ones you accept.

  python eval/run_agent_eval.py
  python eval/run_agent_eval.py --latency
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.data import VARIANTS, parse_day, resolve_sensor  # noqa: E402
from config import AGENT_MAX_STEPS  # noqa: E402
from eval.judge import abstains  # noqa: E402
from eval.metrics import flatten, percentile, scorable_facts  # noqa: E402

QUESTIONS_PATH = _ROOT / "eval" / "agent_questions.json"
CANDIDATES_PATH = _ROOT / "eval" / "agent_candidates.json"
GRADING_PATH = _ROOT / "eval" / "agent_grading.csv"
RESULTS_DIR = _ROOT / "eval" / "results"
# A trailing period is a sentence, not part of the number. "9.5." must still count.
_NUMBER = re.compile(r"(?<![\w.])(-?\d+\.\d+|-?\d+)(?![\w\d])")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def arguments_valid(name: str, arguments: Dict[str, Any]) -> bool:
    arguments = arguments or {}
    if not isinstance(arguments, dict) or "_raw" in arguments:
        return False
    try:
        if name == "list_sensors":
            return True
        if name == "search_thesis":
            query = (arguments.get("query") or "").strip()
            k = arguments.get("k", 5)
            return bool(query) and 1 <= int(k) <= 8
        if name == "get_construction_events":
            parse_day(arguments["start"])
            parse_day(arguments["end"])
            return True
        if name in {"get_readings", "get_anomalies", "risk_score"}:
            resolve_sensor(arguments["sensor_id"], arguments.get("bridge"))
            parse_day(arguments["start"])
            parse_day(arguments["end"])
            if name == "get_readings" and arguments.get("resample", "1H") not in {"1H", "6H", "1D"}:
                return False
            variant = arguments.get("variant", "lstm_new_threshold")
            if name != "get_readings" and variant not in VARIANTS:
                return False
            return True
    except (KeyError, TypeError, ValueError):
        return False
    return False


def tool_names(trace: List[Dict[str, Any]]) -> List[str]:
    return [row["tool"] for row in trace if row.get("kind") == "tool" and row.get("tool")]


def selection_scores(expected: Iterable[str], called: Iterable[str]) -> Dict[str, float]:
    expected_set = set(expected)
    called_set = set(called)
    if not expected_set and not called_set:
        precision = recall = 1.0
    elif not called_set:
        precision, recall = 1.0, 0.0
    elif not expected_set:
        precision, recall = 0.0, 1.0
    else:
        hit = expected_set & called_set
        precision = len(hit) / len(called_set)
        recall = len(hit) / len(expected_set)
    return {
        "exact": float(expected_set == called_set),
        "precision": precision,
        "recall": recall,
    }


def _numbers(text: str) -> List[float]:
    return [value for _token, value, _start in _number_tokens(text)]


def _number_tokens(text: str) -> List[tuple]:
    found = []
    for match in _NUMBER.finditer(text or ""):
        token = match.group(1)
        try:
            found.append((token, float(token), match.start()))
        except ValueError:
            continue
    return found


def _close(number: float, other: float) -> bool:
    return abs(number - other) <= max(1e-3, abs(number) * 1e-4)


def _same_written(total: float, value: float) -> bool:
    return abs(total - value) <= max(1e-8, abs(value) * 1e-8)


def _written_round(total: float, token: str, value: float) -> bool:
    """True when the answer wrote total rounded to the decimals it actually shows."""
    places = len(token.split(".", 1)[1]) if "." in token else 0
    return _same_written(round(total, places), value)


def _source_numbers(question: str, trace: List[Dict[str, Any]]) -> tuple:
    """Numbers in the question and tool results.

    Date parts and calendar years support a repeated number, and they are not
    addends. A day plus a year would otherwise look like a sum.
    """
    blob = json.dumps(
        [row.get("result") for row in trace if row.get("kind") == "tool"],
        default=str,
    )
    direct: List[float] = []
    computable: List[float] = []
    for text in (question or "", blob):
        spans = [match.span() for match in _DATE.finditer(text)]
        for token, value, start in _number_tokens(text):
            direct.append(value)
            inside_date = any(begin <= start < end for begin, end in spans)
            year = token.isdigit() and 1900 <= int(token) <= 2100
            if not inside_date and not year:
                computable.append(value)
    return direct, computable


def _pair_total(value: float, token: str, sources: Sequence[float], op: str) -> bool:
    for left, right in combinations(sources, 2):
        total = (left + right) if op == "sum" else abs(left - right)
        if _close(value, total) or _written_round(total, token, value):
            return True
    return False


def _count_total(value: float, token: str, sources: Sequence[float]) -> bool:
    counts = [item for item in sources if abs(item) <= 100 and abs(item - round(item)) <= 1e-6]
    counts = counts[:30]
    for width in (3, 4):
        if len(counts) < width:
            continue
        for combo in combinations(counts, width):
            total = sum(combo)
            if _close(value, total) or _written_round(total, token, value):
                return True
    return False


def _computed_reason(token: str, value: float, sources: Sequence[float]) -> Optional[str]:
    if any(_written_round(source, token, value) and not _close(value, source) for source in sources):
        return "rounding"
    if _pair_total(value, token, sources, "sum") or _count_total(value, token, sources):
        return "sum"
    if _pair_total(value, token, sources, "difference"):
        return "difference"
    return None


def classify_grounding(question: str, answer: str, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A number is grounded when it appears in a tool result or the question.

    Other numbers fail the check. A failure is `computed` when every such
    number is a sum, a difference, or rounding of tool and question values,
    and `nowhere` when any number appears in neither place and is not that
    kind of calculation.
    """
    direct, computable = _source_numbers(question, trace)
    unsupported = []
    for token, value, _start in _number_tokens(answer):
        if any(_close(value, source) for source in direct):
            continue
        reason = _computed_reason(token, value, computable)
        unsupported.append({"value": value, "reason": reason or "nowhere"})
    if not unsupported:
        fail = None
    elif any(item["reason"] == "nowhere" for item in unsupported):
        fail = "nowhere"
    else:
        fail = "computed"
    return {"grounded": not unsupported, "fail": fail, "numbers": unsupported}


def grounded(answer: str, trace: List[Dict[str, Any]], question: str = "") -> bool:
    return classify_grounding(question, answer, trace)["grounded"]


def _fact_in_answer(fact: str, answer: str) -> bool:
    if fact.lower() in flatten(answer):
        return True
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", fact.strip()):
        return False
    number = float(fact)
    return any(_close(number, other) for other in _numbers(answer))


def answer_accurate(item: Dict[str, Any], answer: str) -> bool:
    """Key facts are in the answer. Out-of-scope questions must abstain.

    No model judge. A rounded number matches within the groundedness tolerance.
    """
    if item.get("type") == "out_of_scope":
        return abstains(answer)
    facts = scorable_facts(item.get("key_facts") or [])
    return bool(facts) and all(_fact_in_answer(fact, answer) for fact in facts)


def score_run(item: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    trace = result.get("trace") or []
    called = tool_names(trace)
    calls = [row for row in trace if row.get("kind") == "tool"]
    valid = [arguments_valid(row.get("tool") or "", row.get("arguments") or {}) for row in calls]
    selection = selection_scores(item.get("expected_tools") or [], called)
    answer = result.get("answer") or ""
    out_of_scope = item.get("type") == "out_of_scope"
    grounding = classify_grounding(item.get("question") or "", answer, trace)
    return {
        "id": item.get("id"),
        "type": item.get("type"),
        "exact_tools": selection["exact"],
        "tool_precision": selection["precision"],
        "tool_recall": selection["recall"],
        "argument_validity": (sum(valid) / len(valid)) if valid else 1.0,
        "n_tool_calls": len(calls),
        "steps": result.get("steps") or 0,
        "hit_max_steps": bool(result.get("hit_max_steps")),
        "grounded": grounding["grounded"],
        "grounded_fail": grounding["fail"],
        "ungrounded_numbers": grounding["numbers"],
        "answer_accurate": answer_accurate(item, answer),
        "abstained": abstains(answer) if out_of_scope or answer else abstains(answer),
        "latency_s": result.get("latency_s"),
        "step_latency_s": [row.get("latency_s") for row in trace if isinstance(row.get("latency_s"), (int, float))],
    }


def write_grading(rows: List[Dict[str, Any]]) -> None:
    GRADING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GRADING_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "question", "type", "reference_answer", "answer", "tool_trace", "correct"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "type": row["type"],
                    "reference_answer": row["reference_answer"],
                    "answer": row["answer"],
                    "tool_trace": json.dumps(row["trace"], default=str),
                    "correct": "",
                }
            )


def summarize(scored: List[Dict[str, Any]], questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    def mean(key):
        values = [row[key] for row in scored if isinstance(row.get(key), (int, float))]
        return sum(values) / len(values) if values else None

    oos = [row for row, item in zip(scored, questions) if item.get("type") == "out_of_scope"]
    step_times = [value for row in scored for value in row.get("step_latency_s") or []]
    totals = [row["latency_s"] for row in scored if isinstance(row.get("latency_s"), (int, float))]
    return {
        "n": len(scored),
        "tool_selection_accuracy": mean("exact_tools"),
        "tool_precision": mean("tool_precision"),
        "tool_recall": mean("tool_recall"),
        "argument_validity": mean("argument_validity"),
        "mean_steps": mean("steps"),
        "pct_hit_max_steps": mean("hit_max_steps"),
        "max_steps": AGENT_MAX_STEPS,
        "groundedness": mean("grounded"),
        "grounded_fail_computed_only": sum(1 for row in scored if row.get("grounded_fail") == "computed"),
        "grounded_fail_nowhere": sum(1 for row in scored if row.get("grounded_fail") == "nowhere"),
        "answer_accuracy": mean("answer_accurate"),
        "out_of_scope_abstention": (
            sum(1 for row in oos if row.get("abstained")) / len(oos) if oos else None
        ),
        "latency_s_p50": percentile(totals, 50) if totals else None,
        "latency_s_p95": percentile(totals, 95) if totals else None,
        "step_latency_s_p50": percentile(step_times, 50) if step_times else None,
        "step_latency_s_p95": percentile(step_times, 95) if step_times else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the thesis ReAct agent")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args()
    if not args.questions.is_file():
        raise SystemExit(
            f"No approved questions at {args.questions}. "
            f"Review {CANDIDATES_PATH.name} and copy the accepted ones into agent_questions.json."
        )
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    from agent.graph import run_react

    if questions:
        print(f"  warmup {questions[0].get('id')} (excluded)", flush=True)
        run_react(questions[0]["question"])

    scored = []
    grading = []
    for item in questions:
        print(f"  {item.get('id')}", flush=True)
        started = time.perf_counter()
        result = run_react(item["question"])
        result["latency_s"] = round(time.perf_counter() - started, 4)
        row = score_run(item, result)
        scored.append(row)
        grading.append(
            {
                "id": item.get("id"),
                "question": item.get("question"),
                "type": item.get("type"),
                "reference_answer": item.get("reference_answer"),
                "answer": result.get("answer"),
                "trace": result.get("trace"),
            }
        )
        print(
            f"    tools {sorted(set(tool_names(result.get('trace') or [])))} "
            f"exact {row['exact_tools']:.0f} grounded {row['grounded']} "
            f"fail {row['grounded_fail'] or '-'} "
            f"answer {row['answer_accurate']:.0f}",
            flush=True,
        )
    summary = summarize(scored, questions)
    write_grading(grading)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{stamp}_agent.json"
    path.write_text(
        json.dumps({"summary": summary, "questions": scored}, indent=2),
        encoding="utf-8",
    )
    print(
        f"n={summary['n']}\n"
        f"tool-selection accuracy {summary['tool_selection_accuracy']:.0%}  "
        f"(routes correctly; precision {summary['tool_precision']:.0%}  "
        f"recall {summary['tool_recall']:.0%})\n"
        f"groundedness {summary['groundedness']:.0%}  "
        f"(every number in the answer appears in a tool result or the question)\n"
        f"  failed only on a computed number: {summary['grounded_fail_computed_only']}\n"
        f"  failed on a number nowhere in the tools or question: {summary['grounded_fail_nowhere']}\n"
        f"answer accuracy {summary['answer_accuracy']:.0%}  "
        f"(every key fact is in the answer, or the answer abstains when out of scope)\n"
        f"args {summary['argument_validity']:.0%}  "
        f"hit max {summary['pct_hit_max_steps']:.0%}  "
        f"e2e p50/p95 {summary['latency_s_p50']:.3f}/{summary['latency_s_p95']:.3f}s"
    )
    if summary["out_of_scope_abstention"] is not None:
        print(f"out-of-scope abstention {summary['out_of_scope_abstention']:.0%}")
    print(f"grading sheet → {GRADING_PATH}")
    print(f"→ {path.name}")


if __name__ == "__main__":
    main()
