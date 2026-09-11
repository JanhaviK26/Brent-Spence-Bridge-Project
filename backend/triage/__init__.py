"""Bridge SHM chat triage agent — tools, RAG, and Ollama loop.

Sits on top of existing results CSVs + uploaded docs. Does not touch model code.
"""

from .agent import run_triage_chat
from .rag import ingest_document, list_documents, ensure_seed_documents
from .paths import TRIAGE_UPLOAD_DIR, TRIAGE_INDEX_DIR

__all__ = [
    'run_triage_chat',
    'ingest_document',
    'list_documents',
    'ensure_seed_documents',
    'TRIAGE_UPLOAD_DIR',
    'TRIAGE_INDEX_DIR',
]
