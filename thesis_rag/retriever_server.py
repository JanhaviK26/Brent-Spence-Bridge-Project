#!/usr/bin/env python3
"""One long-running retriever. The cross-encoder loads at process start, not per question."""

from __future__ import annotations

import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from config import RETRIEVER, RETRIEVER_URL  # noqa: E402
from eval.retrievers import configured_retrieve, shared_reranker  # noqa: E402

logger = logging.getLogger("thesis_rag.retriever")
_LOCK = threading.Lock()


def _port() -> int:
    return int(RETRIEVER_URL.rsplit(":", 1)[-1])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        logger.info(fmt, *args)

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/health":
            self._send(404, {"error": "not found"})
            return
        self._send(200, {"ok": True, "retriever": RETRIEVER})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/retrieve":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "bad json"})
            return
        question = (payload.get("question") or "").strip()
        k = int(payload.get("k") or 5)
        if not question:
            self._send(400, {"error": "empty question"})
            return
        with _LOCK:
            packed = configured_retrieve(question, k=k)
        passages = [
            {
                "rank": p.get("rank"),
                "parent_id": p.get("parent_id"),
                "child_id": p.get("child_id"),
                "label": p.get("label"),
                "text": p.get("text") or "",
            }
            for p in packed.get("passages") or []
        ]
        self._send(
            200,
            {
                "mode": packed.get("mode"),
                "passages": passages,
                "retrieval_s": packed.get("retrieval_s"),
                "rerank_s": packed.get("rerank_s"),
            },
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    if RETRIEVER == "hybrid_rerank":
        shared_reranker()
    server = ThreadingHTTPServer(("127.0.0.1", _port()), Handler)
    logger.info("retriever listening on %s mode=%s", RETRIEVER_URL, RETRIEVER)
    server.serve_forever()


if __name__ == "__main__":
    main()
