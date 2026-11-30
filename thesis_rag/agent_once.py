#!/usr/bin/env python3
"""One-shot JSON agent answer for the website triage page."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))


def main() -> int:
    from agent_graph import run_agent

    raw = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()
    question = (raw or "").strip()
    if not question:
        print(json.dumps({"error": "empty question", "answer": ""}))
        return 1
    try:
        result = run_agent(question, use_llm=True)
        passage_ids = []
        for obs in result.get("observations") or []:
            if obs.get("tool") != "thesis_rag":
                continue
            for passage in obs.get("passages") or []:
                passage_ids.append(
                    {
                        "rank": passage.get("rank"),
                        "parent_id": passage.get("parent_id"),
                        "child_id": passage.get("child_id"),
                    }
                )
        print(
            json.dumps(
                {
                    "answer": result.get("answer") or "I don't know.",
                    "tools": result.get("tools") or [],
                    "trace": result.get("trace") or [],
                    "passage_ids": passage_ids,
                    "error": None,
                }
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc), "answer": ""}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
