"""Tunable RAG settings. All models talk only to local Ollama — no cloud keys."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent

# Preferred: chapter .tex files (included from main.tex). Fallback: PDF in uploads/.
THESIS_DIR = Path(os.environ.get("THESIS_DIR", REPO_ROOT / "thesis"))
_DEFAULT_UPLOADS = (
    REPO_ROOT / "data" / "bridgebot" / "uploads",
    REPO_ROOT / "data" / "bridgebot" / "upload",
)
THESIS_UPLOAD_DIR = Path(os.environ.get("THESIS_UPLOAD_DIR", _DEFAULT_UPLOADS[0]))
THESIS_UPLOAD_DIRS = [THESIS_UPLOAD_DIR, *[p for p in _DEFAULT_UPLOADS if p != THESIS_UPLOAD_DIR]]

# Final thesis PDF. Empty until you set it. Ingest will not guess a file.
# Absolute path, or a path relative to the repo root.
THESIS_PDF = os.environ.get("THESIS_PDF", "").strip()

# Eval retriever used by /chatbot. "dense" skips the cross-encoder.
RETRIEVER = os.environ.get("RETRIEVER", "hybrid_rerank").strip() or "hybrid_rerank"

# When set to an integer, parents longer than this are split. None leaves them whole.
_max_parent = os.environ.get("MAX_PARENT_WORDS", "").strip()
MAX_PARENT_WORDS = int(_max_parent) if _max_parent else None

# Long-running retriever started once with the Flask app.
RETRIEVER_URL = os.environ.get("RETRIEVER_URL", "http://127.0.0.1:8765").rstrip("/")

STORAGE_DIR = Path(os.environ.get("THESIS_RAG_STORAGE", PACKAGE_DIR / "storage"))
CHROMA_DIR = STORAGE_DIR / "chroma"
PARENT_STORE_PATH = STORAGE_DIR / "parents.json"
CONTEXT_CACHE_PATH = STORAGE_DIR / "context_cache.json"
COLLECTION_NAME = os.environ.get("THESIS_CHROMA_COLLECTION", "thesis_children")

# ---------------------------------------------------------------------------
# Local models (Ollama must already be running)
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
# THESIS_LLM_MODEL wins; otherwise use the backend's OLLAMA_CHAT_MODEL so the
# health check and the answer use the same model.
LLM_MODEL = (
    os.environ.get("THESIS_LLM_MODEL", "").strip()
    or os.environ.get("OLLAMA_CHAT_MODEL", "").strip()
    or "llama3.2:3b"
)
EMBED_MODEL = os.environ.get("THESIS_EMBED_MODEL", "nomic-embed-text")

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE_WORDS = int(os.environ.get("THESIS_CHUNK_SIZE", "300"))
CHUNK_OVERLAP_WORDS = int(os.environ.get("THESIS_CHUNK_OVERLAP", "60"))


def overlap_for_chunk_size(chunk_size: int) -> int:
    """Keep ~20% overlap (30 @ 150 words, 60 @ 300, 100 @ 500)."""
    return max(20, int(round(int(chunk_size) * 0.2)))


def parent_store_path_for(collection_name: str) -> Path:
    if collection_name == COLLECTION_NAME:
        return PARENT_STORE_PATH
    return STORAGE_DIR / f"parents_{collection_name}.json"

# Drop acknowledgements and bibliography/references only (keep literature survey body).
SKIP_CHAPTER_SUBSTRINGS = (
    "bibliography",
    "references",
    "acknowledgement",
    "acknowledgment",
    "table of contents",
    "list of figures",
    "list of tables",
)

# Whole-line headings dropped at ingest. Not matched inside a paragraph.
# "crbasic data-acquisition program" is the appendix glued onto 6.2 Future Work.
EXCLUDED_SECTION_TITLES = (
    "references",
    "bibliography",
    "chapter a",
    "crbasic data-acquisition program",
)

# Phrase list for abstention. An answer abstains when any phrase appears.
# Edit this list; do not special-case individual questions.
ABSTAIN_PHRASES = (
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "not in the thesis",
    "not in the context",
    "not in the notes",
    "not in the passages",
    "not covered",
    "cannot find",
    "can't find",
    "cannot answer",
    "can't answer",
    "not enough information",
    "no information",
    "does not contain",
    "doesn't contain",
    "do not contain",
    "not mentioned",
    "no mention",
    "does not mention",
    "not discussed",
    "unable to find",
    "provided text does not",
    "text does not contain",
)

# ---------------------------------------------------------------------------
# Contextual retrieval (Anthropic-style prefix). Off by default for first ingest.
# ---------------------------------------------------------------------------
USE_CONTEXTUAL_PREFIX = os.environ.get("USE_CONTEXTUAL_PREFIX", "false").lower() in {
    "1",
    "true",
    "yes",
}

# ---------------------------------------------------------------------------
# Retrieval + generation
# ---------------------------------------------------------------------------
TOP_K_CHILDREN = int(os.environ.get("THESIS_TOP_K", "5"))
MAX_CONTEXT_TOKENS = int(os.environ.get("THESIS_MAX_CONTEXT_TOKENS", "2800"))
# Rough local estimate: ~1.3 tokens per English word (no tiktoken / cloud tokenizer).
CHARS_PER_TOKEN = 4

SYSTEM_PROMPT = (
    "Answer the question directly using only the provided context. "
    "If the answer isn't in the context, say you don't know. "
    "Do not mention the thesis, sources, chapters, sections, or headings. "
    "Do not start with phrases like 'According to the thesis', 'The thesis states', "
    "'Source:', or 'In Chapter'."
)

LLM_TEMPERATURE = 0.1
LLM_NUM_CTX = 4096  # keep modest for 8–16 GB unified memory

# ReAct agent. Off until AGENT_ENABLED is set. Does not change /chatbot/chat.
AGENT_ENABLED = os.environ.get("AGENT_ENABLED", "false").strip().lower() in {"1", "true", "yes"}
# Defaults to the chat model so no extra Ollama pull is needed.
AGENT_MODEL = os.environ.get("AGENT_MODEL", "").strip() or LLM_MODEL
AGENT_MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "6"))
AGENT_TEMPERATURE = 0.0

# Rule-based risk score. Each weight is applied to a 0–1 component.
# ratio: min(peak_test_mse / threshold, 3) / 3
# persistence: min(flagged windows, 4) / 4
# neighbors: min(other B27 sensors with a flagged window overlapping the requested dates, 3) / 3
# construction: 1 when a chart event overlaps those dates and at least one window is flagged, else 0
# Level is high at >= 0.66, medium at >= 0.33, otherwise low.
# A missing component is reported as "insufficient data" and dropped from the average.
RISK_WEIGHTS = {
    "ratio": 0.40,
    "persistence": 0.25,
    "neighbors": 0.20,
    "construction": 0.15,
}
RISK_HIGH = 0.66
RISK_MEDIUM = 0.33

# Embedding batches stay small so MacBook Air RAM does not spike.
EMBED_BATCH_SIZE = 8


def estimated_tokens(text: str) -> int:
    return max(1, len(text or "") // CHARS_PER_TOKEN)


def collection_name_for(chunk_size: int, contextual: bool) -> str:
    suffix = "ctx" if contextual else "base"
    return f"thesis_w{int(chunk_size)}_{suffix}"
