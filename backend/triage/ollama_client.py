"""Ollama connectivity helpers with explicit logging (no silent failures)."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from triage.paths import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL, OLLAMA_EMBED_MODEL

logger = logging.getLogger('triage.ollama')


def probe_ollama(timeout: float = 3.0) -> Dict[str, Any]:
    """
    Probe Ollama /api/tags. Never swallows errors silently.
    Returns dict with ok, url, models, error, chat_model_ready, embed_model_ready.
    """
    url = f'{OLLAMA_BASE_URL.rstrip("/")}/api/tags'
    out: Dict[str, Any] = {
        'ok': False,
        'url': url,
        'base_url': OLLAMA_BASE_URL,
        'models': [],
        'error': None,
        'chat_model': OLLAMA_CHAT_MODEL,
        'embed_model': OLLAMA_EMBED_MODEL,
        'chat_model_ready': False,
        'embed_model_ready': False,
    }
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            status = getattr(resp, 'status', None) or resp.getcode()
            raw = resp.read().decode('utf-8')
            if status != 200:
                out['error'] = f'HTTP {status}'
                logger.error('Ollama probe FAILED url=%s status=%s body=%s', url, status, raw[:200])
                return out
            payload = json.loads(raw)
            names = [m.get('name') for m in (payload.get('models') or []) if m.get('name')]
            out['models'] = names
            out['ok'] = True

            def _has(model: str) -> bool:
                want = (model or '').strip()
                if not want:
                    return False
                # allow "llama3.1" to match "llama3.1:latest"
                return any(n == want or n.startswith(want + ':') for n in names)

            out['chat_model_ready'] = _has(OLLAMA_CHAT_MODEL)
            out['embed_model_ready'] = _has(OLLAMA_EMBED_MODEL)
            if not out['chat_model_ready']:
                logger.error(
                    'Ollama reachable but chat model missing: want=%s available=%s',
                    OLLAMA_CHAT_MODEL, names,
                )
            if not out['embed_model_ready']:
                logger.error(
                    'Ollama reachable but embed model missing: want=%s available=%s',
                    OLLAMA_EMBED_MODEL, names,
                )
            logger.info(
                'Ollama probe OK url=%s models=%s chat_ready=%s embed_ready=%s',
                url, names, out['chat_model_ready'], out['embed_model_ready'],
            )
            return out
    except urllib.error.HTTPError as exc:
        out['error'] = f'HTTPError {exc.code}: {exc.reason}'
        logger.error('Ollama probe FAILED url=%s error=%s', url, out['error'])
    except urllib.error.URLError as exc:
        out['error'] = f'URLError: {exc.reason}'
        logger.error('Ollama probe FAILED url=%s error=%s', url, out['error'])
    except Exception as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'
        logger.error('Ollama probe FAILED url=%s error=%s', url, out['error'])
    return out


def ollama_available(timeout: float = 3.0) -> bool:
    return bool(probe_ollama(timeout=timeout).get('ok'))


def ollama_chat(
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.2,
    timeout: float = 180.0,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Call Ollama /api/chat. Returns (content, error).
    error is None on success.
    """
    probe = probe_ollama(timeout=min(3.0, timeout))
    if not probe.get('ok'):
        return None, probe.get('error') or 'ollama_unreachable'
    if not probe.get('chat_model_ready'):
        err = f"chat model '{OLLAMA_CHAT_MODEL}' not pulled (have {probe.get('models')})"
        logger.error(err)
        return None, err

    url = f'{OLLAMA_BASE_URL.rstrip("/")}/api/chat'
    body = json.dumps({
        'model': OLLAMA_CHAT_MODEL,
        'messages': messages,
        'stream': False,
        'options': {'temperature': temperature},
    }).encode('utf-8')
    req = urllib.request.Request(
        url, data=body, headers={'Content-Type': 'application/json'}, method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        content = (data.get('message') or {}).get('content') or data.get('response')
        if not content:
            err = 'empty chat response'
            logger.error('Ollama chat empty response url=%s payload_keys=%s', url, list(data.keys()))
            return None, err
        return str(content), None
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
        logger.error('Ollama chat FAILED url=%s model=%s error=%s', url, OLLAMA_CHAT_MODEL, err)
        return None, err


def ollama_embed(texts: List[str], *, timeout: float = 60.0) -> Tuple[Optional[List[List[float]]], Optional[str]]:
    """Embed texts via Ollama. Returns (vectors, error)."""
    if not texts:
        return [], None
    probe = probe_ollama(timeout=min(3.0, timeout))
    if not probe.get('ok'):
        return None, probe.get('error') or 'ollama_unreachable'
    if not probe.get('embed_model_ready'):
        err = f"embed model '{OLLAMA_EMBED_MODEL}' not pulled (have {probe.get('models')})"
        logger.error(err)
        return None, err

    vectors: List[List[float]] = []
    url = f'{OLLAMA_BASE_URL.rstrip("/")}/api/embeddings'
    try:
        for text in texts:
            body = json.dumps({'model': OLLAMA_EMBED_MODEL, 'prompt': text}).encode('utf-8')
            req = urllib.request.Request(
                url, data=body, headers={'Content-Type': 'application/json'}, method='POST',
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
            emb = payload.get('embedding')
            if not emb:
                err = 'empty embedding'
                logger.error('Ollama embed empty url=%s', url)
                return None, err
            vectors.append(emb)
        return vectors, None
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
        logger.error('Ollama embed FAILED url=%s model=%s error=%s', url, OLLAMA_EMBED_MODEL, err)
        return None, err
