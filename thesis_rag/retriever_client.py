"""Ask the long-running retriever. Falls back to the same in-process function."""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any, Dict

from config import RETRIEVER_URL

logger = logging.getLogger("thesis_rag.retriever")


def fetch_passages(question: str, k: int = 5) -> Dict[str, Any]:
    body = json.dumps({"question": question, "k": k}).encode("utf-8")
    req = urllib.request.Request(
        RETRIEVER_URL + "/retrieve",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except Exception as exc:
        logger.warning("Retriever server unavailable (%s). Using the in-process path.", exc)
        from eval.retrievers import configured_retrieve

        packed = configured_retrieve(question, k=k)
        return {
            "mode": packed.get("mode"),
            "passages": [
                {
                    "rank": p.get("rank"),
                    "parent_id": p.get("parent_id"),
                    "child_id": p.get("child_id"),
                    "label": p.get("label"),
                    "text": p.get("text") or "",
                }
                for p in packed.get("passages") or []
            ],
            "retrieval_s": packed.get("retrieval_s"),
            "rerank_s": packed.get("rerank_s"),
        }
