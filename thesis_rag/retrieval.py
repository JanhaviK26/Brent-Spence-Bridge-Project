"""Dense child retrieval, BM25 over parent passages, RRF fusion, and a rerank.

`dense_retrieve` is unchanged. `hybrid_retrieve` unions dense hits with Okapi
BM25 on the parent store, fuses them with reciprocal rank fusion, then
reranks the fused list by query-term coverage plus the fused score.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from config import MAX_CONTEXT_TOKENS, TOP_K_CHILDREN, estimated_tokens


@dataclass
class ChildHit:
    child_id: str
    text: str
    score: float
    parent_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParentContext:
    parent_id: str
    text: str
    chapter: str
    section: str
    subsection: str
    source_file: str
    child_scores: List[float] = field(default_factory=list)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    fusion_score: float = 0.0
    rerank_score: float = 0.0

    def label(self) -> str:
        parts = [p for p in (self.chapter, self.section, self.subsection) if p]
        return " › ".join(parts) if parts else self.source_file or "thesis"


class ChildSearcher(Protocol):
    def search(self, query: str, top_k: int) -> List[ChildHit]:
        ...


class ParentStore(Protocol):
    def get(self, parent_id: str) -> Optional[Dict[str, Any]]:
        ...

    def records(self) -> List[Dict[str, Any]]:
        """Parent dicts including parent_id. Required for BM25."""
        ...


def expand_parents(
    hits: List[ChildHit],
    store: ParentStore,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> List[ParentContext]:
    """Dedupe children → unique parents, cap total context tokens."""
    ordered: List[ParentContext] = []
    seen = set()
    used = 0
    for hit in hits:
        pid = hit.parent_id
        if not pid or pid in seen:
            if pid in seen:
                for ctx in ordered:
                    if ctx.parent_id == pid:
                        ctx.child_scores.append(hit.score)
            continue
        rec = store.get(pid)
        if not rec:
            continue
        text = rec.get("text") or ""
        cost = estimated_tokens(text)
        if ordered and used + cost > max_tokens:
            continue
        seen.add(pid)
        used += cost
        ordered.append(
            ParentContext(
                parent_id=pid,
                text=text,
                chapter=rec.get("chapter") or "",
                section=rec.get("section") or "",
                subsection=rec.get("subsection") or "",
                source_file=rec.get("source_file") or "",
                child_scores=[hit.score],
            )
        )
    return ordered


def dense_retrieve(
    query: str,
    searcher: ChildSearcher,
    store: ParentStore,
    top_k: int = TOP_K_CHILDREN,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> List[ParentContext]:
    hits = searcher.search(query, top_k=top_k)
    return expand_parents(hits, store, max_tokens=max_tokens)


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "this", "that", "it", "as", "at", "from",
    "about", "what", "how", "does", "do", "did", "say", "says",
}
# Question boilerplate. Dropped only when the query still has a content word,
# so "maintenance doc" does not outrank the section the question is about.
_BOILER = {
    "maintenance", "doc", "document", "documents", "manual", "thesis",
    "paper", "note", "notes", "according",
}
_RRF_K = 60


def tokenize(text: str) -> List[str]:
    return [
        tok
        for tok in _TOKEN.findall((text or "").lower())
        if tok not in _STOP and len(tok) > 1
    ]


def focused_query(query: str) -> str:
    terms = tokenize(query)
    content = [term for term in terms if term not in _BOILER]
    return " ".join(content or terms)


class BM25Index:
    """Okapi BM25 over parent passage text. Built in memory from the parent store."""

    def __init__(self, records: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.records = records
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(rec.get("text") or "") for rec in records]
        self.n = len(self.docs)
        self.tf = [Counter(doc) for doc in self.docs]
        self.df: Counter = Counter()
        for counts in self.tf:
            for term in counts:
                self.df[term] += 1
        self.avgdl = (sum(len(doc) for doc in self.docs) / self.n) if self.n else 0.0

    def _idf(self, term: str) -> float:
        n_q = self.df.get(term, 0)
        return math.log(1.0 + (self.n - n_q + 0.5) / (n_q + 0.5))

    def scores(self, query: str) -> List[float]:
        q_terms = tokenize(query)
        out = [0.0] * self.n
        if not self.n or not q_terms:
            return out
        for term in q_terms:
            idf = self._idf(term)
            for i, counts in enumerate(self.tf):
                freq = counts.get(term, 0)
                if not freq:
                    continue
                dl = len(self.docs[i]) or 1
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                out[i] += idf * (freq * (self.k1 + 1)) / denom
        return out

    def top(self, query: str, n: int) -> List[tuple]:
        ranked = sorted(
            ((score, i) for i, score in enumerate(self.scores(query)) if score > 0),
            key=lambda pair: pair[0],
            reverse=True,
        )
        hits = []
        for score, i in ranked[: max(1, n)]:
            rec = dict(self.records[i])
            rec["_bm25"] = float(score)
            hits.append(rec)
        return hits


def _parent_from_record(rec: Dict[str, Any], **scores: float) -> ParentContext:
    return ParentContext(
        parent_id=str(rec.get("parent_id") or ""),
        text=rec.get("text") or "",
        chapter=rec.get("chapter") or "",
        section=rec.get("section") or "",
        subsection=rec.get("subsection") or "",
        source_file=rec.get("source_file") or "",
        child_scores=[],
        dense_score=float(scores.get("dense_score") or 0.0),
        bm25_score=float(scores.get("bm25_score") or 0.0),
        fusion_score=float(scores.get("fusion_score") or 0.0),
        rerank_score=float(scores.get("rerank_score") or 0.0),
    )


def _rrf(rank: int) -> float:
    return 1.0 / (_RRF_K + rank + 1)


def _coverage(query: str, text: str) -> float:
    q_terms = tokenize(query)
    if not q_terms:
        return 0.0
    have = set(tokenize(text))
    return sum(1 for term in q_terms if term in have) / len(q_terms)


def _cap_parents(parents: List[ParentContext], max_tokens: int) -> List[ParentContext]:
    kept: List[ParentContext] = []
    used = 0
    for parent in parents:
        cost = estimated_tokens(parent.text)
        if kept and used + cost > max_tokens:
            continue
        kept.append(parent)
        used += cost
    return kept


def _rerank(query: str, parents: List[ParentContext]) -> List[ParentContext]:
    """Second-stage ranker over the fused candidates.

    Score is query-term coverage (how much of the question is in the passage)
    plus the normalized fusion score and the normalized BM25 score. This
    reorders the candidate set; it does not go back to the full corpus.
    """
    if not parents:
        return []
    fuse_max = max((p.fusion_score for p in parents), default=0.0) or 1.0
    bm_max = max((p.bm25_score for p in parents), default=0.0) or 1.0
    for parent in parents:
        cover = _coverage(query, parent.text)
        parent.rerank_score = (
            0.55 * cover
            + 0.30 * (parent.fusion_score / fuse_max)
            + 0.15 * (parent.bm25_score / bm_max)
        )
    parents.sort(key=lambda p: p.rerank_score, reverse=True)
    return parents


def hybrid_retrieve(
    query: str,
    searcher: Optional[ChildSearcher],
    store: ParentStore,
    top_k: int = TOP_K_CHILDREN,
    max_tokens: int = MAX_CONTEXT_TOKENS,
    use_bm25: bool = False,
    rerank: bool = False,
) -> List[ParentContext]:
    """Fuse dense children with BM25 parents, then optionally rerank.

    Dense failure (Ollama down, empty index) leaves the BM25 list in place.
    With both flags off this is the original dense-only path.
    """
    focus = focused_query(query)
    dense_parents: List[ParentContext] = []
    if searcher is not None:
        try:
            hits = searcher.search(query, top_k=max(int(top_k) * 3, int(top_k)))
            dense_parents = expand_parents(hits, store, max_tokens=10**9)
        except Exception:
            dense_parents = []
    if not use_bm25 and not rerank:
        return _cap_parents(dense_parents, max_tokens)

    bm25_hits: List[Dict[str, Any]] = []
    if use_bm25 and hasattr(store, "records"):
        records = list(store.records() or [])
        if records:
            bm25_hits = BM25Index(records).top(focus, n=max(int(top_k) * 3, 12))

    fused: Dict[str, Dict[str, Any]] = {}
    for rank, parent in enumerate(dense_parents):
        slot = fused.setdefault(parent.parent_id, {"parent": parent, "rrf": 0.0})
        slot["rrf"] += _rrf(rank)
        slot["dense"] = max(parent.child_scores) if parent.child_scores else parent.dense_score
        slot["parent"] = parent
    for rank, rec in enumerate(bm25_hits):
        pid = str(rec.get("parent_id") or "")
        if not pid:
            continue
        slot = fused.setdefault(pid, {"parent": None, "rrf": 0.0, "record": rec})
        slot["rrf"] += _rrf(rank)
        slot["bm25"] = float(rec.get("_bm25") or 0.0)
        slot["record"] = rec

    ordered: List[ParentContext] = []
    for pid, slot in sorted(fused.items(), key=lambda item: item[1]["rrf"], reverse=True):
        parent = slot.get("parent")
        rec = slot.get("record")
        if parent is None and rec is not None:
            parent = _parent_from_record(rec)
        if parent is None:
            continue
        parent.dense_score = float(slot.get("dense") or parent.dense_score or 0.0)
        parent.bm25_score = float(slot.get("bm25") or 0.0)
        parent.fusion_score = float(slot["rrf"])
        ordered.append(parent)

    # Keep a short candidate list before the reranker so coverage can promote
    # a lexical match that dense search ranked low.
    ordered = ordered[: max(int(top_k) * 3, 12)]
    if rerank:
        ordered = _rerank(focus, ordered)
    return _cap_parents(ordered, max_tokens)
