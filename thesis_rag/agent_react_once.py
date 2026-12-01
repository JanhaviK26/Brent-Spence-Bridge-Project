#!/usr/bin/env python3
"""One ReAct turn. Reads {"question": "..."} on stdin and prints JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.graph import run_react  # noqa: E402


def main() -> None:
    raw = sys.stdin.read()
    try:
        question = (json.loads(raw or "{}").get("question") or "").strip()
    except json.JSONDecodeError:
        question = raw.strip()
    if not question:
        print(json.dumps({"error": "Empty question", "answer": "", "trace": []}))
        raise SystemExit(1)
    result = run_react(question)
    print(json.dumps(result, default=str))
    if result.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
