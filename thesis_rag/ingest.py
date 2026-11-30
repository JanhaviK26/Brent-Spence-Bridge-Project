#!/usr/bin/env python3
"""Parse thesis → parent/child chunks → optional contextual prefixes → Chroma."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

# Keep Chroma / LlamaIndex from phoning home.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPLEMENTATION", "none")
os.environ.setdefault("POSTHOG_DISABLED", "1")

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    COLLECTION_NAME,
    CONTEXT_CACHE_PATH,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    LLM_MODEL,
    LLM_NUM_CTX,
    OLLAMA_BASE_URL,
    PARENT_STORE_PATH,
    STORAGE_DIR,
    THESIS_DIR,
    USE_CONTEXTUAL_PREFIX,
    collection_name_for,
    overlap_for_chunk_size,
    parent_store_path_for,
)
from chunking import chunks_from_latex_chapter, chunks_from_pdf_unit
from latex_parse import load_main_tex, split_chapters
from pdf_parse import find_thesis_pdf, load_pdf_units


def _disable_network_except_ollama() -> None:
    """Refuse accidental cloud OpenAI/Anthropic defaults from LlamaIndex."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HUGGINGFACE_API_KEY"):
        os.environ.pop(key, None)


def require_ollama() -> None:
    """Fail fast if the local Ollama server is not reachable (no cloud fallback)."""
    import urllib.request

    url = OLLAMA_BASE_URL.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
    except Exception as exc:
        raise SystemExit(
            f"Ollama is not reachable at {OLLAMA_BASE_URL} ({exc}). "
            "Start it with `ollama serve` and pull llama3.2:3b plus nomic-embed-text. "
            "This chatbot never uses cloud APIs."
        ) from exc
    names = [m.get("name", "") for m in payload.get("models", [])]
    missing = [m for m in (EMBED_MODEL, LLM_MODEL) if not any(m in n for n in names)]
    if missing:
        raise SystemExit(
            "Ollama is running but missing models: "
            + ", ".join(missing)
            + f". Pull with: ollama pull {' && ollama pull '.join(missing)}"
        )


def load_context_cache(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_context_cache(path: Path, cache: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_contextual_prefix(llm, chapter_text: str, chunk_text: str) -> str:
    chapter_excerpt = chapter_text[:6000]
    prompt = (
        "Write 1–2 sentences that situate the CHUNK inside its CHAPTER. "
        "Name the chapter and the system, model, or bridge it refers to. "
        "Do not answer questions. Output only those 1–2 sentences.\n\n"
        f"CHAPTER:\n{chapter_excerpt}\n\nCHUNK:\n{chunk_text[:2000]}\n"
    )
    resp = llm.complete(prompt)
    return str(resp).strip().replace("\n", " ")


def apply_contextual_prefixes(chunks: List[dict], enabled: bool) -> List[dict]:
    if not enabled:
        return chunks
    from llama_index.llms.ollama import Ollama

    llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=180.0,
        additional_kwargs={"num_ctx": min(LLM_NUM_CTX, 4096)},
    )
    cache = load_context_cache(CONTEXT_CACHE_PATH)
    chapter_text: Dict[str, str] = {}
    for ch in chunks:
        chapter_text.setdefault(ch["chapter"], "")
        # Accumulate parent texts per chapter for the situating prompt.
        if ch["parent_text"] not in chapter_text[ch["chapter"]]:
            chapter_text[ch["chapter"]] += "\n\n" + ch["parent_text"]

    n_new = 0
    for ch in chunks:
        key = _chunk_hash(ch["text"])
        if key not in cache:
            cache[key] = generate_contextual_prefix(
                llm, chapter_text.get(ch["chapter"], ch["parent_text"]), ch["text"]
            )
            n_new += 1
        prefix = cache[key]
        ch["embed_text"] = f"{prefix}\n\n{ch['text']}"
        ch["context_prefix"] = prefix
    save_context_cache(CONTEXT_CACHE_PATH, cache)
    print(f"Contextual prefixes: {n_new} generated, {len(chunks) - n_new} cached")
    return chunks


def describe_source_pdf() -> None:
    """Print the PDF that ingestion will index. Does not read a hardcoded name."""
    pdf = find_thesis_pdf()
    if pdf is None:
        print("THESIS_PDF is not set. Ingest will not choose a PDF. Export THESIS_PDF to the final file.")
        return
    from pypdf import PdfReader

    pages = len(PdfReader(str(pdf)).pages)
    modified = datetime.fromtimestamp(pdf.stat().st_mtime).isoformat(timespec="seconds")
    print(f"Indexing PDF: {pdf.name}")
    print(f"  path: {pdf}")
    print(f"  pages: {pages}")
    print(f"  modified: {modified}")


def _length_stats(parents: Dict[str, dict]) -> None:
    lengths = []
    for rec in parents.values():
        n = len((rec.get("text") or "").split())
        lengths.append((n, rec.get("section") or "", rec.get("subsection") or ""))
    if not lengths:
        print("  no parents")
        return
    words = [n for n, _, _ in lengths]
    print(f"  parents {len(words)}  avg words {sum(words) / len(words):.1f}  max words {max(words)}")
    for n, section, subsection in sorted(lengths, reverse=True):
        if n > 800:
            label = " › ".join(p for p in (section, subsection) if p) or "(no heading)"
            print(f"  OVER 800 WORDS  {n}  {label}")


def _existing_parent_stats(path: Path) -> None:
    print("Before:")
    if not path.exists():
        print("  no parent store")
    else:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
            print("  parent store unreadable")
        if isinstance(data, dict):
            _length_stats(data)
    try:
        import chromadb

        from config import CHROMA_DIR, COLLECTION_NAME

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        print(f"  children {client.get_collection(COLLECTION_NAME).count()}")
    except Exception:
        print("  children (no collection yet)")


def collect_chunks(chunk_size: int, overlap: int) -> List[dict]:
    tex_files = list(Path(THESIS_DIR).rglob("*.tex")) if THESIS_DIR.exists() else []
    if tex_files:
        expanded, main = load_main_tex(THESIS_DIR)
        chapters = split_chapters(expanded, main.name)
        chunks: List[dict] = []
        for chapter in chapters:
            chunks.extend(chunks_from_latex_chapter(chapter, chunk_size, overlap))
        print(f"LaTeX: {len(chapters)} chapters (acks/refs skipped) → {len(chunks)} children")
        return chunks

    describe_source_pdf()
    pdf = find_thesis_pdf()
    if pdf is None:
        raise SystemExit(
            "THESIS_PDF is not set, so no PDF was indexed. "
            "Export THESIS_PDF to the final thesis file and run ingest again."
        )
    units = load_pdf_units(pdf)
    chunks = []
    for unit in units:
        chunks.extend(chunks_from_pdf_unit(unit, chunk_size, overlap))
    print(f"PDF {pdf.name}: {len(units)} outline units → {len(chunks)} children")
    return chunks


def persist_parents(chunks: Iterable[dict], path: Path) -> None:
    parents: Dict[str, dict] = {}
    for ch in chunks:
        pid = ch["parent_id"]
        if pid in parents:
            continue
        parents[pid] = {
            "text": ch["parent_text"],
            "chapter": ch["chapter"],
            "section": ch["section"],
            "subsection": ch["subsection"],
            "source_file": ch["source_file"],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parents, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(parents)} parents → {path}")
    print("After:")
    _length_stats(parents)


def embed_and_store(chunks: List[dict], collection_name: str) -> None:
    import chromadb
    from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.vector_stores.chroma import ChromaVectorStore

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    embed = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
        embed_batch_size=EMBED_BATCH_SIZE,
    )
    Settings.embed_model = embed
    Settings.llm = None

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    docs = []
    for ch in chunks:
        text = ch.get("embed_text") or ch["text"]
        docs.append(
            Document(
                text=text,
                metadata={
                    "child_id": ch["child_id"],
                    "parent_id": ch["parent_id"],
                    "chapter": ch["chapter"][:200],
                    "section": (ch["section"] or "")[:200],
                    "subsection": (ch["subsection"] or "")[:200],
                    "source_file": ch["source_file"][:200],
                    "child_index": ch["child_index"],
                },
                excluded_embed_metadata_keys=[
                    "child_id",
                    "parent_id",
                    "chapter",
                    "section",
                    "subsection",
                    "source_file",
                    "child_index",
                ],
            )
        )
    VectorStoreIndex.from_documents(
        docs,
        storage_context=storage_context,
        embed_model=embed,
        show_progress=True,
    )
    print(f"Indexed {len(docs)} children in Chroma collection '{collection_name}'")


def run_ingest(
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int | None = None,
    contextual: bool = USE_CONTEXTUAL_PREFIX,
    collection_name: str | None = None,
) -> None:
    _disable_network_except_ollama()
    require_ollama()
    if overlap is None:
        overlap = overlap_for_chunk_size(chunk_size)
    name = collection_name or (
        collection_name_for(chunk_size, contextual)
        if contextual or chunk_size != CHUNK_SIZE_WORDS
        else COLLECTION_NAME
    )
    parent_path = parent_store_path_for(name)
    _existing_parent_stats(parent_path)
    chunks = collect_chunks(chunk_size, overlap)
    if not chunks:
        raise SystemExit("No chunks produced — check skip-chapter filters and sources.")
    n_children = len(chunks)
    print(f"Children: {n_children}")
    persist_parents(chunks, parent_path)
    chunks = apply_contextual_prefixes(chunks, enabled=contextual)
    embed_and_store(chunks, name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest thesis into local Chroma.")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE_WORDS)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--contextual", dest="contextual", action="store_true")
    parser.add_argument("--no-contextual", dest="contextual", action="store_false")
    parser.set_defaults(contextual=USE_CONTEXTUAL_PREFIX)
    parser.add_argument("--collection", default=None)
    args = parser.parse_args()
    contextual = bool(args.contextual)
    run_ingest(args.chunk_size, args.overlap, contextual, args.collection)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
