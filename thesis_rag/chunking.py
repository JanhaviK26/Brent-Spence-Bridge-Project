"""Parent/child chunking: split on headings, then ~N-word children.

Tables, equations, and code listings are never split (atomic chunks).
Small-to-big: children are embedded; parents (subsection text) go to the LLM.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List

from config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, MAX_PARENT_WORDS
from latex_parse import protect_atomic_blocks, split_chapters, split_sections, strip_latex

_ATOMIC_TOKEN = re.compile(r"<<ATOMIC_\d+>>")
_ATOMIC_BODY = re.compile(
    r"(\\begin\{(?:table|tabular|longtable|equation\*?|align\*?|gather\*?|multline|"
    r"lstlisting|listing|verbatim|minted|figure)\}.*?\\end\{(?:table|tabular|longtable|"
    r"equation\*?|align\*?|gather\*?|multline|lstlisting|listing|verbatim|minted|figure)\}|"
    r"\$\$.*?\$\$)",
    re.DOTALL,
)


def join_pdf_breaks(text: str) -> str:
    """Make a PDF line break read as one phrase.

    A hyphen at the end of a line is a broken word ("in-\\njected" → "injected").
    Any other break becomes a space ("temperature-adjusted\\nstrain" →
    "temperature-adjusted strain"), which is the same join fact matching uses.
    """
    raw = (text or "").replace("\u00ad", "")
    raw = re.sub(r"-\s*\n\s*(?=[a-z])", "", raw)
    return " ".join(raw.split())


def word_list(text: str) -> List[str]:
    return [w for w in re.split(r"\s+", join_pdf_breaks(text)) if w]


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _windows(words: List[str], size: int, overlap: int) -> List[str]:
    if not words:
        return []
    size = max(20, int(size))
    overlap = max(0, min(int(overlap), size - 1))
    step = max(1, size - overlap)
    chunks = []
    i = 0
    while i < len(words):
        piece = words[i : i + size]
        chunks.append(" ".join(piece))
        if i + size >= len(words):
            break
        i += step
    return chunks


def _split_keeping_atomic(text: str, size: int, overlap: int) -> List[str]:
    """Split prose; each atomic table/equation/listing stays a single child."""
    protected, mapping = protect_atomic_blocks(text)
    # PDF path may already contain raw LaTeX-like blocks; also wrap $$ / begin-end.
    extras: Dict[str, str] = {}
    idx = len(mapping)

    def stash(match: re.Match) -> str:
        nonlocal idx
        key = f"<<ATOMIC_{idx}>>"
        idx += 1
        extras[key] = match.group(0)
        return f"\n{key}\n"

    protected = _ATOMIC_BODY.sub(stash, protected)
    mapping.update(extras)

    children: List[str] = []
    for part in re.split(r"(<<ATOMIC_\d+>>)", protected):
        if not part.strip():
            continue
        if _ATOMIC_TOKEN.fullmatch(part.strip()):
            body = mapping.get(part.strip(), part)
            children.append(body.strip())
            continue
        words = word_list(part)
        if len(words) <= size:
            if words:
                children.append(" ".join(words))
        else:
            children.extend(_windows(words, size, overlap))
    return [c for c in children if c.strip()]


def chunks_from_latex_chapter(
    chapter: dict,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[dict]:
    size = chunk_size if chunk_size is not None else CHUNK_SIZE_WORDS
    overlap = overlap if overlap is not None else CHUNK_OVERLAP_WORDS
    out: List[dict] = []
    source = chapter.get("source_file") or ""
    ch_title = chapter.get("title") or ""
    for node in split_sections(chapter.get("tex") or ""):
        atomic_map: Dict[str, str]
        protected, atomic_map = protect_atomic_blocks(node.get("tex") or "")
        parent_text = strip_latex(protected, atomic_map)
        if not parent_text.strip():
            continue
        parent_id = _hash_text(ch_title + "|" + node.get("section", "") + "|" + node.get("subsection", "") + "|" + parent_text[:400])
        children = _split_keeping_atomic(parent_text, size, overlap)
        for i, child in enumerate(children):
            out.append(
                {
                    "child_id": f"{parent_id}:{i}",
                    "parent_id": parent_id,
                    "text": child,
                    "parent_text": parent_text,
                    "chapter": ch_title,
                    "section": node.get("section") or "",
                    "subsection": node.get("subsection") or "",
                    "source_file": source,
                    "child_index": i,
                }
            )
    return out


_SUBSECTION_HEAD = re.compile(r"(?m)(?=^\d+\.\d+\.\d+\s+[A-Z])")


def _split_sentences(text: str, limit: int) -> List[str]:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if not sentences:
        return [text] if text.strip() else []
    pieces: List[str] = []
    buf: List[str] = []
    count = 0
    for sentence in sentences:
        n = len(word_list(sentence))
        if buf and count + n > limit:
            pieces.append(" ".join(buf))
            buf, count = [], 0
        buf.append(sentence)
        count += n
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def split_long_parent(text: str, limit: int | None = None) -> List[str]:
    """Split a parent only when MAX_PARENT_WORDS is set. Default is one piece."""
    cap = MAX_PARENT_WORDS if limit is None else limit
    if not cap or len(word_list(text)) <= cap:
        return [text]
    headed = [part.strip() for part in _SUBSECTION_HEAD.split(text) if part.strip()]
    if len(headed) <= 1:
        headed = [text]
    pieces: List[str] = []
    for part in headed:
        if len(word_list(part)) <= cap:
            pieces.append(part)
        else:
            pieces.extend(_split_sentences(part, cap))
    return pieces or [text]


def chunks_from_pdf_unit(
    unit: dict,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[dict]:
    size = chunk_size if chunk_size is not None else CHUNK_SIZE_WORDS
    overlap = overlap if overlap is not None else CHUNK_OVERLAP_WORDS
    parent_text = join_pdf_breaks(unit.get("text") or "")
    if not parent_text:
        return []
    chapter = unit.get("chapter") or ""
    section = unit.get("section") or ""
    subsection = unit.get("subsection") or ""
    source = unit.get("source_file") or ""
    out = []
    for piece in split_long_parent(parent_text):
        parent_id = _hash_text(chapter + "|" + section + "|" + subsection + "|" + piece[:400])
        children = _split_keeping_atomic(piece, size, overlap)
        for i, child in enumerate(children):
            out.append(
                {
                    "child_id": f"{parent_id}:{i}",
                    "parent_id": parent_id,
                    "text": child,
                    "parent_text": piece,
                    "chapter": chapter,
                    "section": section,
                    "subsection": subsection,
                    "source_file": source,
                    "child_index": i,
                }
            )
    return out
