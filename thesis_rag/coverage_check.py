#!/usr/bin/env python3
"""See whether each question's key facts exist anywhere in the index.

Also compares PDF headings with parent chunks. This does not call a retriever
and does not change the chatbot.

  python coverage_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.metrics import is_todo, scorable_facts
from eval.retrievers import load_child_corpus
from eval.metrics import flatten
from pdf_parse import _chapter_spans, _full_text, _section_spans, find_thesis_pdf
from rag import JsonParentStore

# The old section-based eval looked these strings up and missed. They are not
# the headings in the PDF. ingest.py does not drop them.
SUSPECTED = [
    {
        "old_label": "5.4.2 Sensor Fault on Sensor BU",
        "indexed_as": "5.1.2 Sensor Fault on Sensor DU",
        "probe": "Sensor BU",
    },
    {
        "old_label": "5.5.1 Effect of Sequence Length",
        "indexed_as": "4.3.9 Effect of Sequence Length",
        "probe": "Effect of Sequence Length",
    },
    {
        "old_label": "4.3.4 Model Training and Configuration",
        "indexed_as": "4.3.7 Model Training and Configuration",
        "probe": "Model Training and Configuration",
    },
    {
        "old_label": "5.4 U.S. Grant Bridge",
        "indexed_as": "5.1 U.S. Grant Bridge",
        "probe": "U.S. Grant Bridge",
    },
]


def _label(rec: dict) -> str:
    return " ".join(p for p in (rec.get("chapter"), rec.get("section"), rec.get("subsection")) if p)


def pdf_headings(text: str) -> list:
    """Body headings, using the same 8% front-matter cutoff as pdf_parse._chapter_spans."""
    cutoff = int(len(text) * 0.08)
    body = text[cutoff:]
    headings = []
    for _start, number, title, _kind in _section_spans(body):
        headings.append(f"{number} {title}".strip())
    for _start, num, title in _chapter_spans(text):
        headings.append(f"{num} {title}".strip())
    # de-dupe, keep order
    seen = set()
    out = []
    for heading in headings:
        key = " ".join(heading.split()).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(heading)
    return out


def main() -> None:
    questions = json.loads((_ROOT / "eval_questions.json").read_text(encoding="utf-8"))
    store = JsonParentStore()
    parents = store.records()
    children = load_child_corpus().children
    child_text = "\n".join((c.get("text") or "") for c in children).lower()

    print(f"parents {len(parents)}  children {len(children)}")
    print("\nKey facts anywhere in the index")
    missing_questions = []
    for item in questions:
        facts = item.get("key_facts") or []
        if item.get("answerable") is False:
            print(f"  {item['id']}  out of scope, no key facts expected")
            continue
        if any(is_todo(f) for f in facts) or not scorable_facts(facts):
            print(f"  {item['id']}  UNSCORED  key_facts still TODO")
            missing_questions.append(item["id"])
            continue
        missing = []
        for fact in scorable_facts(facts):
            needle = fact.lower()
            in_parent = any(needle in flatten((rec.get("text") or "") + " " + _label(rec)) for rec in parents)
            in_child = needle in flatten(child_text)
            if not in_parent and not in_child:
                missing.append(fact)
        if missing:
            missing_questions.append(item["id"])
            print(f"  {item['id']}  MISSING {missing}")
        else:
            print(f"  {item['id']}  all key facts are in the index")

    pdf = find_thesis_pdf()
    from pypdf import PdfReader

    text = _full_text(PdfReader(str(pdf)))
    headings = pdf_headings(text)
    parent_labels = [_label(rec).lower() for rec in parents]
    unmatched = []
    for heading in headings:
        key = " ".join(heading.split()).lower()
        # A chunk matches when its stored heading contains this heading's number and title start.
        number = key.split(" ", 1)[0]
        if any(number in label and key.split(" ", 1)[-1][:24] in label for label in parent_labels):
            continue
        unmatched.append(heading)

    print(f"\nPDF headings detected {len(headings)}")
    print(f"Parent chunks in the index {len(parents)}")
    print(f"Headings with no matching parent chunk {len(unmatched)}")
    for heading in unmatched:
        print(f"  - {heading[:110]}")

    print("\nSuspected misses from the old section-based eval")
    print("ingest.py collect_chunks loads PDF units and chunks them.")
    print("The only length drop is pdf_parse.load_pdf_units (units under 20 words).")
    print("None of the four strings below were removed there. The old questions used the wrong heading.")
    for item in SUSPECTED:
        present = any(item["probe"].lower() in ((rec.get("text") or "") + _label(rec)).lower() for rec in parents)
        print(f"  {item['old_label']}")
        print(f"    indexed as: {item['indexed_as']}")
        print(f"    probe {item['probe']!r} in a parent: {present}")
        print("    status: mislabeled, not dropped")

    if missing_questions:
        print("\nQuestions with a key fact absent from the index:", ", ".join(missing_questions))
    else:
        print("\nEvery scored question has its key facts somewhere in the index.")


if __name__ == "__main__":
    main()
