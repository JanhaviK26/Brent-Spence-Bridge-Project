"""Retrieval + generation. Dense children → unique parents → local llama3.2:3b."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPLEMENTATION", "none")
os.environ.setdefault("POSTHOG_DISABLED", "1")
os.environ.pop("OPENAI_API_KEY", None)

import chromadb
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_MODEL,
    LLM_NUM_CTX,
    LLM_TEMPERATURE,
    MAX_CONTEXT_TOKENS,
    OLLAMA_BASE_URL,
    PARENT_STORE_PATH,
    SYSTEM_PROMPT,
    TOP_K_CHILDREN,
    parent_store_path_for,
)
from retrieval import ChildHit, ParentContext, ParentStore, dense_retrieve, hybrid_retrieve


class JsonParentStore:
    def __init__(self, path: Path = PARENT_STORE_PATH):
        self.path = path
        self._data: Dict[str, Any] = {}
        if path.exists():
            self._data = json.loads(path.read_text(encoding="utf-8"))

    def get(self, parent_id: str) -> Optional[Dict[str, Any]]:
        return self._data.get(parent_id)

    def records(self) -> List[Dict[str, Any]]:
        rows = []
        for parent_id, rec in self._data.items():
            item = dict(rec)
            item["parent_id"] = parent_id
            rows.append(item)
        return rows


class ChromaChildSearcher:
    """Embed the query with nomic-embed-text and cosine-search child vectors."""

    def __init__(self, collection_name: str = COLLECTION_NAME):
        self.embed = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def search(self, query: str, top_k: int) -> List[ChildHit]:
        vec = self.embed.get_query_embedding(query)
        result = self.collection.query(
            query_embeddings=[vec],
            n_results=max(1, int(top_k)),
            include=["documents", "metadatas", "distances"],
        )
        hits: List[ChildHit] = []
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            # Chroma cosine distance: smaller is closer. Convert to similarity.
            score = 1.0 - float(dist) if dist is not None else 0.0
            hits.append(
                ChildHit(
                    child_id=str(meta.get("child_id") or ""),
                    text=doc or "",
                    score=score,
                    parent_id=str(meta.get("parent_id") or ""),
                    metadata=meta,
                )
            )
        return hits


def format_context(parents: List[ParentContext]) -> str:
    """Pass passage text only so the model does not parrot chapter/section labels."""
    blocks = []
    for p in parents:
        body = (p.text or "").strip()
        if body:
            blocks.append(body)
    return "\n\n---\n\n".join(blocks)


def ollama_up(timeout: float = 1.5) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout):
            return True
    except Exception:
        return False


def retrieve(
    query: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = TOP_K_CHILDREN,
    max_tokens: int = MAX_CONTEXT_TOKENS,
    use_bm25: bool = True,
    rerank: bool = True,
) -> List[ParentContext]:
    """Hybrid retrieval. Dense is skipped when THESIS_USE_DENSE=0 or Chroma fails."""
    store: ParentStore = JsonParentStore(parent_store_path_for(collection_name))
    searcher = None
    dense_on = os.environ.get("THESIS_USE_DENSE", "1").lower() not in {"0", "false", "no"}
    if dense_on and ollama_up():
        try:
            searcher = ChromaChildSearcher(collection_name)
        except Exception:
            searcher = None
    return hybrid_retrieve(
        query,
        searcher,
        store,
        top_k=top_k,
        max_tokens=max_tokens,
        use_bm25=use_bm25,
        rerank=rerank,
    )


_META_LINE = re.compile(
    r"(?im)^\s*(sources?\s*:.*|(source|chapter|section)\s*[:.].*|"
    r"chapter\s+\d+(\s*[,:].*)?|section\s+[\d.]+.*)\s*$"
)
_LEAD_PHRASE = re.compile(
    r"(?is)^\s*("
    r"according to (the )?(thesis|document|paper|text)[,:\s]+"
    r"|as (stated|noted|described|mentioned|explained) in (the )?(thesis|document|paper)[,:\s]+"
    r"|the thesis (states|says|notes|mentions|explains|describes)( that)?[,:\s]+"
    r"|based on (the )?(thesis|provided context)[,:\s]+"
    r"|from the (thesis|context)[,:\s]+"
    r"|in (the )?(thesis|document)[,:\s]+"
    r"|assistant\s*:\s*"
    r")"
)
_INLINE_SOURCE = re.compile(
    r"(?is)\s*\(?(source|chapter|section)\s*[:].{0,120}"
)


def sanitize_answer(text: str) -> str:
    """Strip source/thesis boilerplate the small model likes to prepend."""
    out = (text or "").strip()
    if not out:
        return out
    lines = [ln for ln in out.splitlines() if not _META_LINE.match(ln)]
    out = "\n".join(lines).strip()
    for _ in range(4):
        nxt = _LEAD_PHRASE.sub("", out, count=1).lstrip(" ,:-")
        if nxt == out:
            break
        out = nxt
    out = _INLINE_SOURCE.sub("", out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _messages(query: str, parents: List[ParentContext]) -> List[Dict[str, str]]:
    context = format_context(parents) if parents else "(no matching notes)"
    user = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Notes:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _ollama_llm() -> Ollama:
    return Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=LLM_TEMPERATURE,
        request_timeout=180.0,
        system_prompt=SYSTEM_PROMPT,
        additional_kwargs={"num_ctx": LLM_NUM_CTX},
    )


def answer(query: str, collection_name: str = COLLECTION_NAME) -> Dict[str, Any]:
    parents = retrieve(query, collection_name=collection_name)
    llm = _ollama_llm()
    text = str(llm.chat(_to_chat(parents, query)))
    text = sanitize_answer(text)
    return {"answer": text, "sources": [p.__dict__ for p in parents], "parents": parents}


def _to_chat(parents: List[ParentContext], query: str):
    from llama_index.core.base.llms.types import ChatMessage, MessageRole

    msgs = _messages(query, parents)
    return [
        ChatMessage(role=MessageRole.SYSTEM if m["role"] == "system" else MessageRole.USER, content=m["content"])
        for m in msgs
    ]


def stream_answer(query: str, collection_name: str = COLLECTION_NAME) -> Iterator[str]:
    """Yield answer tokens; caller should have already retrieved or use stream_chat."""
    parents = retrieve(query, collection_name=collection_name)
    yield from stream_answer_with_parents(query, parents)


def stream_answer_with_parents(query: str, parents: List[ParentContext]) -> Iterator[str]:
    llm = _ollama_llm()
    seen = ""
    shown = ""
    for delta in llm.stream_chat(_to_chat(parents, query)):
        piece = getattr(delta, "delta", None) or ""
        if not piece:
            msg = getattr(delta, "message", None)
            content = getattr(msg, "content", None) if msg else None
            if content and content.startswith(seen):
                piece = content[len(seen) :]
            elif content:
                piece = content
        if not piece:
            continue
        seen += piece
        cleaned = sanitize_answer(seen)
        if cleaned.startswith(shown):
            extra = cleaned[len(shown) :]
        else:
            extra = cleaned
            shown = ""
        if extra:
            shown += extra
            yield extra
