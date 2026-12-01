"""Thesis RAG on the website chatbot page.

Replaces the old FAISS + llama3.1 tool agent. The website calls thesis_rag/agent_once.py:
LangGraph plan → act → observe over the anomaly table, hybrid thesis search, and
the XGBoost risk scorer, then llama3.2:3b for thesis passages.
Runs inside thesis_rag/.venv so Flask/torch is not mixed with LlamaIndex/Chroma.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional

from triage.ollama_client import probe_ollama
from triage.paths import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL, OLLAMA_EMBED_MODEL

logger = logging.getLogger('triage.agent')

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
# Docker sets both: thesis_rag is mounted at /app/thesis_rag and its Python 3.11
# venv lives at /opt/thesis-venv. Locally they default to thesis_rag/.venv.
THESIS_RAG_DIR = os.environ.get('THESIS_RAG_DIR') or os.path.join(_REPO, 'thesis_rag')
THESIS_RAG_PYTHON = os.environ.get('THESIS_RAG_PYTHON') or os.path.join(
    THESIS_RAG_DIR, '.venv', 'bin', 'python'
)
ANSWER_SCRIPT = os.path.join(THESIS_RAG_DIR, 'agent_once.py')
PARENTS_JSON = os.path.join(THESIS_RAG_DIR, 'storage', 'parents.json')
CHROMA_DIR = os.path.join(THESIS_RAG_DIR, 'storage', 'chroma')


def _venv_ready() -> Optional[str]:
    if not os.path.isfile(THESIS_RAG_PYTHON):
        return f'thesis RAG venv missing ({THESIS_RAG_PYTHON})'
    if not os.path.isfile(ANSWER_SCRIPT):
        return f'thesis RAG script missing ({ANSWER_SCRIPT})'
    if not os.path.isfile(PARENTS_JSON):
        return 'thesis index missing — run: cd thesis_rag && .venv/bin/python ingest.py'
    return None


def list_thesis_documents() -> List[Dict[str, Any]]:
    """Label for /chatbot/documents. The filename comes from the indexed PDF."""
    n_parents = 0
    name = 'thesis.pdf'
    if os.path.isfile(PARENTS_JSON):
        try:
            with open(PARENTS_JSON, encoding='utf-8') as fh:
                data = json.load(fh)
            n_parents = len(data) if isinstance(data, dict) else 0
            names = [
                rec.get('source_file')
                for rec in (data.values() if isinstance(data, dict) else [])
                if isinstance(rec, dict) and rec.get('source_file')
            ]
            if names:
                name = max(set(names), key=names.count)
        except Exception:
            n_parents = 0
    return [{
        'name': name,
        'chunks': n_parents,
        'source': 'thesis_rag/storage (chunk 300 / overlap 60)',
    }]


def _retriever_url() -> str:
    return os.environ.get('RETRIEVER_URL', 'http://127.0.0.1:8765').rstrip('/')


def _retriever_healthy() -> bool:
    try:
        with urllib.request.urlopen(_retriever_url() + '/health', timeout=1) as resp:
            return resp.status == 200
    except Exception:
        return False


# Retry a failed start at most this often, so a broken retriever does not
# spawn a new process (and block) on every chat request.
_RETRIEVER_RETRY_S = 300
_retriever_lock = threading.Lock()
_retriever_proc: Optional[subprocess.Popen] = None
_retriever_last_try = 0.0


def ensure_retriever_server() -> None:
    """Start the thesis retriever in the background if it is not running.

    Never blocks the caller. Until the server is healthy, thesis_rag falls back
    to in-process dense retrieval (see thesis_rag/retriever_client.py).
    """
    global _retriever_proc, _retriever_last_try
    if _retriever_healthy():
        return
    with _retriever_lock:
        if _retriever_proc is not None and _retriever_proc.poll() is None:
            return  # still loading the cross-encoder
        now = time.monotonic()
        if _retriever_last_try and now - _retriever_last_try < _RETRIEVER_RETRY_S:
            return
        _retriever_last_try = now
        if not os.path.isfile(THESIS_RAG_PYTHON):
            logger.warning('retriever not started: %s missing', THESIS_RAG_PYTHON)
            return
        script = os.path.join(THESIS_RAG_DIR, 'retriever_server.py')
        env = os.environ.copy()
        env['PYTHONPATH'] = THESIS_RAG_DIR
        env.setdefault('RETRIEVER', 'hybrid_rerank')
        env['ANONYMIZED_TELEMETRY'] = 'False'
        log_path = os.path.join(THESIS_RAG_DIR, 'eval', 'retriever_server.log')
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, 'a', encoding='utf-8') as log:
            _retriever_proc = subprocess.Popen(
                [THESIS_RAG_PYTHON, script],
                cwd=THESIS_RAG_DIR,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        logger.info('retriever server starting (pid %s)', _retriever_proc.pid)


def run_triage_chat(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    del history  # dense RAG is per-question; history is not in the Streamlit model
    question = (message or '').strip()
    if not question:
        return {'error': 'Empty question', 'answer': ''}

    probe = probe_ollama(timeout=3.0)
    if not probe.get('ok'):
        err = probe.get('error') or 'ollama_unreachable'
        return {
            'answer': '',
            'error': err,
            'degraded_mode': True,
            'reason': err,
            'mode': 'thesis_rag',
            'citations': [],
        }
    if not probe.get('chat_model_ready'):
        err = f"chat model '{OLLAMA_CHAT_MODEL}' not pulled"
        return {
            'answer': '',
            'error': err,
            'degraded_mode': True,
            'reason': err,
            'mode': 'thesis_rag',
            'citations': [],
        }
    if not probe.get('embed_model_ready'):
        err = f"embed model '{OLLAMA_EMBED_MODEL}' not pulled"
        return {
            'answer': '',
            'error': err,
            'degraded_mode': True,
            'reason': err,
            'mode': 'thesis_rag',
            'citations': [],
        }

    missing = _venv_ready()
    if missing:
        return {
            'answer': '',
            'error': missing,
            'degraded_mode': True,
            'reason': missing,
            'mode': 'thesis_rag',
            'citations': [],
        }

    ensure_retriever_server()
    env = os.environ.copy()
    env['PYTHONPATH'] = THESIS_RAG_DIR
    env.pop('OPENAI_API_KEY', None)
    env['ANONYMIZED_TELEMETRY'] = 'False'
    try:
        proc = subprocess.run(
            [THESIS_RAG_PYTHON, ANSWER_SCRIPT],
            cwd=THESIS_RAG_DIR,
            env=env,
            input=question,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            'answer': '',
            'error': 'Thesis RAG timed out',
            'degraded_mode': True,
            'reason': 'timeout',
            'mode': 'thesis_rag',
            'citations': [],
            'passage_ids': [],
        }

    raw = (proc.stdout or '').strip()
    payload: Dict[str, Any] = {}
    if raw:
        try:
            payload = json.loads(raw.splitlines()[-1])
        except json.JSONDecodeError:
            payload = {}
    if proc.returncode != 0 and not payload.get('answer'):
        logger.error(
            'thesis RAG failed rc=%s err=%s stderr=%s',
            proc.returncode, payload.get('error'), (proc.stderr or '')[-2000:],
        )
        # Tracebacks stay in the server log, not in the browser.
        err = 'The thesis chatbot failed. See the backend log for details.'
        return {
            'answer': '',
            'error': err,
            'degraded_mode': True,
            'reason': err,
            'mode': 'thesis_rag',
            'citations': [],
            'passage_ids': [],
        }
    text = (payload.get('answer') or '').strip()
    return {
        'answer': text or "I don't know.",
        'citations': [],
        'verdict': 'informational',
        'mode': 'thesis_agent',
        'tools': payload.get('tools') or [],
        'trace': payload.get('trace') or [],
        # The passages the answer was actually built from.
        'passage_ids': payload.get('passage_ids') or [],
        'degraded_mode': False,
        'reason': None,
        'ollama_base': OLLAMA_BASE_URL,
        'model': OLLAMA_CHAT_MODEL,
    }
