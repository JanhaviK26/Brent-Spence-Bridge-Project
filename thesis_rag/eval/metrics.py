"""Content-based retrieval metrics. A hit means every key fact is in the top-k passages."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence


def is_todo(fact: str) -> bool:
    return (fact or "").strip().upper().startswith("TODO")


def scorable_facts(facts: Sequence[str]) -> List[str]:
    return [f for f in facts if f and not is_todo(f)]


def flatten(text: str) -> str:
    """Join PDF line breaks so a fact split as 'temperature-adjusted\\nstrain' still matches."""
    return " ".join((text or "").split()).lower()


def passage_blob(passages: Sequence[Dict[str, Any]]) -> str:
    parts = []
    for p in passages:
        parts.append(p.get("text") or "")
        parts.append(p.get("label") or "")
    return flatten("\n".join(parts))


def facts_covered(facts: Sequence[str], passages: Sequence[Dict[str, Any]]) -> Dict[str, bool]:
    blob = passage_blob(passages)
    return {fact: fact.lower() in blob for fact in scorable_facts(facts)}


def all_facts_covered(facts: Sequence[str], passages: Sequence[Dict[str, Any]]) -> bool:
    needed = scorable_facts(facts)
    if not needed:
        return False
    covered = facts_covered(facts, passages)
    return all(covered.values())


def first_hit_rank(facts: Sequence[str], passages: Sequence[Dict[str, Any]]) -> Optional[int]:
    """1-based rank of the passage that completes the set of key facts."""
    needed = [f.lower() for f in scorable_facts(facts)]
    if not needed:
        return None
    seen = set()
    for passage in passages:
        blob = flatten((passage.get("text") or "") + "\n" + (passage.get("label") or ""))
        for fact in needed:
            if fact in blob:
                seen.add(fact)
        if len(seen) == len(needed):
            return int(passage.get("rank") or 0) or None
    return None


def context_precision(facts: Sequence[str], passages: Sequence[Dict[str, Any]], k: int = 5) -> float:
    """Fraction of the top-k passages that contain at least one key fact."""
    needed = [f.lower() for f in scorable_facts(facts)]
    top = list(passages)[:k]
    if not top or not needed:
        return 0.0
    useful = 0
    for passage in top:
        blob = flatten((passage.get("text") or "") + "\n" + (passage.get("label") or ""))
        if any(fact in blob for fact in needed):
            useful += 1
    return useful / len(top)


def retrieval_scores(facts: Sequence[str], passages: Sequence[Dict[str, Any]], ks: Iterable[int] = (1, 3, 5)) -> Dict[str, Any]:
    rank = first_hit_rank(facts, passages)
    out: Dict[str, Any] = {
        "first_hit_rank": rank,
        "mrr": (1.0 / rank) if rank else 0.0,
        "context_precision@5": context_precision(facts, passages, 5),
    }
    for k in ks:
        top = list(passages)[:k]
        out[f"recall@{k}"] = all_facts_covered(facts, top)
    return out


def mean(values: Sequence[float]) -> Optional[float]:
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return None
    return sum(vals) / len(vals)


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    vals = sorted(v for v in values if isinstance(v, (int, float)))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    idx = (len(vals) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(vals) - 1)
    frac = idx - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac
