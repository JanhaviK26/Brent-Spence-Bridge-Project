#!/usr/bin/env python3
"""One-shot JSON answer for the website triage page (same RAG as Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from config import COLLECTION_NAME  # noqa: E402
from rag import answer, sanitize_answer  # noqa: E402


def main() -> int:
    raw = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()
    question = (raw or "").strip()
    if not question:
        print(json.dumps({"error": "empty question", "answer": ""}))
        return 1
    try:
        payload = answer(question, collection_name=COLLECTION_NAME)
        text = sanitize_answer(payload.get("answer") or "")
        print(json.dumps({"answer": text or "I don't know.", "error": None}))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc), "answer": ""}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
