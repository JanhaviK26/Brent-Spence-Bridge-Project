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
import time
import urllib.request
from typing import Any, Dict, List, Optional

from triage.ollama_client import probe_ollama
from triage.paths import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL, OLLAMA_EMBED_MODEL

logger = logging.getLogger('triage.agent')

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
THESIS_RAG_DIR = os.path.join(_REPO, 'thesis_rag')
THESIS_RAG_PYTHON = os.path.join(THESIS_RAG_DIR, '.venv', 'bin', 'python')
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


def ensure_retriever_server() -> None:
    """Start the thesis retriever once. Later requests reuse the loaded cross-encoder."""
    if _retriever_healthy():
        return
    script = os.path.join(THESIS_RAG_DIR, 'retriever_server.py')
    env = os.environ.copy()
    env['PYTHONPATH'] = THESIS_RAG_DIR
    env.setdefault('RETRIEVER', 'hybrid_rerank')
    env['ANONYMIZED_TELEMETRY'] = 'False'
    log_path = os.path.join(THESIS_RAG_DIR, 'eval', 'retriever_server.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, 'a', encoding='utf-8')
    subprocess.Popen(
        [THESIS_RAG_PYTHON, script],
        cwd=THESIS_RAG_DIR,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(90):
        if _retriever_healthy():
            logger.info('retriever server ready at %s', _retriever_url())
            return
        time.sleep(1)
    logger.warning(
        'Cross-encoder retriever did not start. Thesis requests will fall back to dense.'
    )


def fetch_passage_ids(question: str, k: int = 5) -> List[Dict[str, Any]]:
    """Passage ids from the shared retriever. Empty on failure; the chat still answers."""
    body = json.dumps({'question': question, 'k': k}).encode('utf-8')
    req = urllib.request.Request(
        _retriever_url() + '/retrieve',
        data=body,
        headers={'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode('utf-8') or '{}')
    except Exception as exc:
        logger.warning('retriever request failed (%s). Returning no passage ids.', exc)
        return []
    ids = []
    for passage in payload.get('passages') or []:
        ids.append(
            {
                'rank': passage.get('rank'),
                'parent_id': passage.get('parent_id'),
                'child_id': passage.get('child_id'),
            }
        )
    return ids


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

    ensure_retriever_server()
    passage_ids = fetch_passage_ids(question, k=5)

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
            'passage_ids': passage_ids,
        }

    raw = (proc.stdout or '').strip()
    payload: Dict[str, Any] = {}
    if raw:
        try:
            payload = json.loads(raw.splitlines()[-1])
        except json.JSONDecodeError:
            payload = {}
    if proc.returncode != 0 and not payload.get('answer'):
        err = payload.get('error') or (proc.stderr or 'thesis RAG failed')[-400:]
        logger.error('thesis RAG failed rc=%s err=%s', proc.returncode, err)
        return {
            'answer': '',
            'error': err,
            'degraded_mode': True,
            'reason': err,
            'mode': 'thesis_rag',
            'citations': [],
            'passage_ids': passage_ids,
        }
    text = (payload.get('answer') or '').strip()
    return {
        'answer': text or "I don't know.",
        'citations': [],
        'verdict': 'informational',
        'mode': 'thesis_agent',
        'tools': payload.get('tools') or [],
        'trace': payload.get('trace') or [],
        'passage_ids': passage_ids,
        'degraded_mode': False,
        'reason': None,
        'ollama_base': OLLAMA_BASE_URL,
        'model': OLLAMA_CHAT_MODEL,
    }
