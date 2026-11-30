"""Offline checks for content metrics and child-level BM25. No Ollama."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.metrics import all_facts_covered, first_hit_rank, retrieval_scores
from eval.retrievers import ChildCorpus, fuse_children, rrf_score


def test_pdf_line_break_joins_a_phrase():
    from chunking import join_pdf_breaks

    assert join_pdf_breaks("temperature-adjusted\nstrain") == "temperature-adjusted strain"
    assert join_pdf_breaks("in-\njected") == "injected"


def test_line_break_still_matches():
    passages = [{"rank": 1, "text": "training on temperature-adjusted\nstrain cut false alarms", "label": "6.2"}]
    assert all_facts_covered(["temperature-adjusted strain", "false alarms"], passages)
    assert first_hit_rank(["temperature-adjusted strain"], passages) == 1


def test_hit_requires_every_fact():
    passages = [
        {"rank": 1, "text": "The CR1000Xe is a Campbell logger.", "label": ""},
        {"rank": 2, "text": "Data and program code sit in nonvolatile flash.", "label": ""},
    ]
    facts = ["CR1000Xe", "nonvolatile flash"]
    assert all_facts_covered(facts, passages[:1]) is False
    assert all_facts_covered(facts, passages) is True
    assert first_hit_rank(facts, passages) == 2


def test_recall_and_precision():
    passages = [
        {"rank": 1, "text": "unrelated bridge inventory", "label": ""},
        {"rank": 2, "text": "AVW200 swept-frequency Fourier", "label": ""},
    ]
    scores = retrieval_scores(["AVW200", "Fourier"], passages)
    assert scores["recall@1"] is False
    assert scores["recall@3"] is True
    assert scores["mrr"] == 0.5
    assert scores["context_precision@5"] == 0.5


def test_bm25_ranks_the_child_that_contains_the_term():
    corpus = ChildCorpus(
        [
            {
                "child_id": "noise:0",
                "parent_id": "noise",
                "text": "background motivation inventory of bridges and inspections",
                "chapter": "",
                "section": "",
                "subsection": "",
            },
            {
                "child_id": "pad:0",
                "parent_id": "pad",
                "text": "temperature humidity concrete deck inspection schedule notes",
                "chapter": "",
                "section": "",
                "subsection": "",
            },
            {
                "child_id": "mux:0",
                "parent_id": "mux",
                "text": "The AM16 multiplexer uses mechanical relays to connect each sensor channel.",
                "chapter": "",
                "section": "",
                "subsection": "",
            },
        ]
    )
    hits = corpus.bm25_top("multiplexer relays", n=2)
    assert hits[0]["child_id"] == "mux:0"
    assert hits[0]["bm25_score"] > 0


def test_rrf_combines_ranks():
    assert rrf_score(1, 60) == 1 / 61
    dense = [{"child_id": "a", "parent_id": "a", "text": "a"}]
    bm25 = [{"child_id": "b", "parent_id": "b", "text": "b"}, {"child_id": "a", "parent_id": "a", "text": "a"}]
    fused = fuse_children(dense, bm25, rrf_k=60)
    # a is rank 1 dense and rank 2 bm25; b is rank 1 bm25 only.
    assert fused[0]["child_id"] == "a"
    assert fused[0]["fusion_score"] > fused[1]["fusion_score"]


if __name__ == "__main__":
    test_hit_requires_every_fact()
    test_recall_and_precision()
    test_bm25_ranks_the_child_that_contains_the_term()
    test_rrf_combines_ranks()
    print("ok")
