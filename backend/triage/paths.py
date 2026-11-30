"""Filesystem paths for the triage agent."""

from __future__ import annotations

import os
from typing import Optional


def _repo_root() -> str:
    # backend/triage/paths.py → backend → repo
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def data_dir() -> str:
    return os.environ.get('DATA_DIR') or os.path.join(_repo_root(), 'data')


def results_dir() -> str:
    env = os.environ.get('RESULTS_DIR')
    if env:
        return env
    # Docker: /app/results when mounted; else repo/results
    candidates = [
        os.path.join(_repo_root(), 'results'),
        '/app/results',
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def public_dir() -> str:
    env = os.environ.get('PUBLIC_DIR')
    if env:
        return env
    candidates = [
        os.path.join(_repo_root(), 'public'),
        '/app/public',
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


TRIAGE_UPLOAD_DIR = os.path.join(data_dir(), 'triage', 'uploads')
TRIAGE_INDEX_DIR = os.path.join(data_dir(), 'triage', 'faiss')
SEED_DOCS_DIR = os.path.join(public_dir(), 'chatbotpdfs')

CONSTRUCTION_LOG_CANDIDATES = (
    os.path.join(results_dir(), 'construction_log.csv'),
    os.path.join(data_dir(), 'construction_log.csv'),
)

MODEL_COMPARISON_CSV = os.path.join(results_dir(), 'model_comparison.csv')
MODEL_COMPARISON_BY_VARIANT_CSV = os.path.join(results_dir(), 'model_comparison_by_variant.csv')
MODEL_COMPARISON_WINDOWS_CSV = os.path.join(results_dir(), 'model_comparison_windows.csv')

OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
OLLAMA_CHAT_MODEL = os.environ.get('OLLAMA_CHAT_MODEL', 'llama3.2:3b')
OLLAMA_EMBED_MODEL = os.environ.get('OLLAMA_EMBED_MODEL', 'nomic-embed-text')


def find_construction_log() -> Optional[str]:
    for path in CONSTRUCTION_LOG_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def ensure_triage_dirs() -> None:
    os.makedirs(TRIAGE_UPLOAD_DIR, exist_ok=True)
    os.makedirs(TRIAGE_INDEX_DIR, exist_ok=True)
