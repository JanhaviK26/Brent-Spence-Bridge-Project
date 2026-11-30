"""Retrieval variants for evaluation only.

The Streamlit app does not import this module. Every variant reads the same
Chroma child index and the same parent store, then keeps the same top-k parents.

dense          cosine search over child chunks
bm25           BM25Okapi over the same child chunks
hybrid         reciprocal rank fusion of those two child lists (k=60)
hybrid_rerank  fusion, then a local cross-encoder on the top 20 children
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi

from config import CHROMA_DIR, COLLECTION_NAME, PARENT_STORE_PATH
from rag import JsonParentStore

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
POOL = 20

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "this", "that", "it", "as", "at", "from",
    "about", "what", "how", "does", "do", "did", "into", "than", "then", "its",
    "their", "using", "used", "between", "which", "when", "where", "who",
}


def tokenize(text: str) -> List[str]:
    return [tok for tok in _TOKEN.findall((text or "").lower()) if tok not in _STOP and len(tok) > 1]


def rrf_score(rank: int, k: int = 60) -> float:
    """rank is 1-based. Standard RRF: 1 / (k + rank)."""
    return 1.0 / (k + rank)


class ChildCorpus:
    """All child chunks in the production Chroma collection."""

    def __init__(self, children: List[Dict[str, Any]]):
        self.children = children
        self.by_id = {row["child_id"]: row for row in children}
        tokenized = [tokenize(row.get("text") or "") for row in children]
        self.bm25 = BM25Okapi(tokenized) if children else None

    def bm25_top(self, query: str, n: int = POOL) -> List[Dict[str, Any]]:
        if not self.children or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        hits = []
        for i in order:
            if float(scores[i]) <= 0:
                continue
            row = dict(self.children[i])
            row["bm25_score"] = float(scores[i])
            hits.append(row)
            if len(hits) >= n:
                break
        return hits


def load_child_corpus(collection_name: str = COLLECTION_NAME) -> ChildCorpus:
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(collection_name)
    payload = collection.get(include=["documents", "metadatas"])
    children = []
    for doc, meta in zip(payload.get("documents") or [], payload.get("metadatas") or []):
        meta = meta or {}
        children.append(
            {
                "child_id": str(meta.get("child_id") or ""),
                "parent_id": str(meta.get("parent_id") or ""),
                "text": doc or "",
                "chapter": meta.get("chapter") or "",
                "section": meta.get("section") or "",
                "subsection": meta.get("subsection") or "",
            }
        )
    return ChildCorpus(children)


def dense_top(query: str, n: int = POOL, collection_name: str = COLLECTION_NAME) -> List[Dict[str, Any]]:
    from rag import ChromaChildSearcher

    searcher = ChromaChildSearcher(collection_name)
    hits = searcher.search(query, top_k=n)
    rows = []
    for hit in hits:
        rows.append(
            {
                "child_id": hit.child_id,
                "parent_id": hit.parent_id,
                "text": hit.text,
                "chapter": (hit.metadata or {}).get("chapter") or "",
                "section": (hit.metadata or {}).get("section") or "",
                "subsection": (hit.metadata or {}).get("subsection") or "",
                "dense_score": hit.score,
            }
        )
    return rows


def fuse_children(
    dense_hits: Sequence[Dict[str, Any]],
    bm25_hits: Sequence[Dict[str, Any]],
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = {}
    rows: Dict[str, Dict[str, Any]] = {}
    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit.get("child_id") or ""
        if not cid:
            continue
        scores[cid] = scores.get(cid, 0.0) + rrf_score(rank, rrf_k)
        rows[cid] = hit
    for rank, hit in enumerate(bm25_hits, start=1):
        cid = hit.get("child_id") or ""
        if not cid:
            continue
        scores[cid] = scores.get(cid, 0.0) + rrf_score(rank, rrf_k)
        rows.setdefault(cid, hit)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    fused = []
    for cid in ordered:
        row = dict(rows[cid])
        row["fusion_score"] = scores[cid]
        fused.append(row)
    return fused


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not hits:
            return []
        model = self._load()
        pairs = [(query, (hit.get("text") or "")[:2000]) for hit in hits]
        scores = model.predict(pairs)
        ranked = []
        for hit, score in zip(hits, scores):
            row = dict(hit)
            row["rerank_score"] = float(score)
            ranked.append(row)
        ranked.sort(key=lambda row: row["rerank_score"], reverse=True)
        return ranked


_SHARED_RERANKER: Optional[CrossEncoderReranker] = None
_SHARED_FAILED = False


def shared_reranker(model_name: str = DEFAULT_RERANK_MODEL) -> Optional[CrossEncoderReranker]:
    """Load the cross-encoder once per process. None means use dense instead."""
    global _SHARED_RERANKER, _SHARED_FAILED
    import logging

    if _SHARED_FAILED:
        return None
    if _SHARED_RERANKER is None:
        try:
            ranker = CrossEncoderReranker(model_name)
            ranker._load()
            _SHARED_RERANKER = ranker
        except Exception as exc:
            _SHARED_FAILED = True
            logging.getLogger("thesis_rag.retriever").warning(
                "Cross-encoder failed to load (%s). Falling back to dense.", exc
            )
            return None
    return _SHARED_RERANKER


def configured_retrieve(query: str, k: int = 5, mode: Optional[str] = None) -> Dict[str, Any]:
    """The retriever /chatbot and the eval share. RETRIEVER selects the mode."""
    from config import RETRIEVER

    chosen = mode or RETRIEVER
    if chosen not in MODES:
        chosen = "dense"
    reranker = None
    if chosen == "hybrid_rerank":
        reranker = shared_reranker()
        if reranker is None:
            chosen = "dense"
    return retrieve(query, chosen, k=k, reranker=reranker)


def expand_parents(child_hits: Sequence[Dict[str, Any]], store: JsonParentStore, k: int) -> List[Dict[str, Any]]:
    """Walk children in rank order. Keep the first time each parent appears."""
    passages = []
    seen = set()
    for hit in child_hits:
        pid = hit.get("parent_id") or ""
        if not pid or pid in seen:
            continue
        rec = store.get(pid) or {}
        text = rec.get("text") or hit.get("text") or ""
        label_parts = [p for p in (rec.get("chapter"), rec.get("section"), rec.get("subsection")) if p]
        seen.add(pid)
        passages.append(
            {
                "rank": len(passages) + 1,
                "parent_id": pid,
                "child_id": hit.get("child_id"),
                "label": " › ".join(label_parts),
                "text": text,
                "dense_score": hit.get("dense_score"),
                "bm25_score": hit.get("bm25_score"),
                "fusion_score": hit.get("fusion_score"),
                "rerank_score": hit.get("rerank_score"),
            }
        )
        if len(passages) >= k:
            break
    return passages


def retrieve(
    query: str,
    mode: str,
    k: int = 5,
    corpus: Optional[ChildCorpus] = None,
    store: Optional[JsonParentStore] = None,
    rrf_k: int = 60,
    pool: int = POOL,
    reranker: Optional[CrossEncoderReranker] = None,
    collection_name: str = COLLECTION_NAME,
) -> Dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"retriever must be one of {MODES}")
    corpus = corpus or load_child_corpus(collection_name)
    store = store or JsonParentStore(PARENT_STORE_PATH)
    t0 = time.perf_counter()
    rerank_s = 0.0
    if mode == "dense":
        children = dense_top(query, n=pool, collection_name=collection_name)
    elif mode == "bm25":
        children = corpus.bm25_top(query, n=pool)
    else:
        dense_hits = dense_top(query, n=pool, collection_name=collection_name)
        bm25_hits = corpus.bm25_top(query, n=pool)
        children = fuse_children(dense_hits, bm25_hits, rrf_k=rrf_k)[:pool]
        if mode == "hybrid_rerank":
            t_r = time.perf_counter()
            ranker = reranker or CrossEncoderReranker()
            children = ranker.rerank(query, children)
            rerank_s = time.perf_counter() - t_r
    retrieval_s = time.perf_counter() - t0 - rerank_s
    passages = expand_parents(children, store, k=k)
    return {
        "mode": mode,
        "passages": passages,
        "retrieval_s": retrieval_s,
        "rerank_s": rerank_s,
        "n_children_considered": len(children),
    }
