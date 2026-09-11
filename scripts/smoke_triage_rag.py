#!/usr/bin/env python3
"""
Smoke test for triage RAG pipeline.

(a) Probe Ollama connectivity + required models → PASS/FAIL
(b) Ingest BSB_Chatbot_Knowledge_Base.docx and print first 5 chunks
(c) Run known hardware questions through run_triage_chat(); expect mode ollama*

Usage (from repo root, with backend deps):
  PYTHONPATH=backend python3 scripts/smoke_triage_rag.py

Or inside the backend container:
  docker exec -w /app brent-backend python3 /app/../scripts/smoke_triage_rag.py
  (prefer mounting scripts or copy; see compose)
"""

from __future__ import annotations

import os
import sys
import textwrap

# Allow running from repo root
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BACKEND = os.path.join(REPO, 'backend')
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

# Prefer host Ollama when not in compose network
os.environ.setdefault('OLLAMA_BASE_URL', os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434'))


def main() -> int:
    from triage.ollama_client import probe_ollama
    from triage.paths import (
        OLLAMA_BASE_URL,
        OLLAMA_CHAT_MODEL,
        OLLAMA_EMBED_MODEL,
        SEED_DOCS_DIR,
        TRIAGE_INDEX_DIR,
    )
    from triage.rag import chunk_document, extract_text, ingest_document, rebuild_index_from_meta
    from triage.agent import run_triage_chat

    print('=' * 72)
    print('TRIAGE RAG SMOKE TEST')
    print('=' * 72)
    print(f'OLLAMA_BASE_URL={OLLAMA_BASE_URL}')
    print(f'OLLAMA_CHAT_MODEL={OLLAMA_CHAT_MODEL}')
    print(f'OLLAMA_EMBED_MODEL={OLLAMA_EMBED_MODEL}')
    print(f'SEED_DOCS_DIR={SEED_DOCS_DIR}')
    print(f'TRIAGE_INDEX_DIR={TRIAGE_INDEX_DIR}')
    print()

    # --- (a) Ollama probe ---
    print('--- (a) Ollama connectivity ---')
    probe = probe_ollama(timeout=5.0)
    print(f'  url={probe.get("url")}')
    print(f'  reachable={probe.get("ok")} error={probe.get("error")}')
    print(f'  models={probe.get("models")}')
    print(f'  chat_model_ready={probe.get("chat_model_ready")}')
    print(f'  embed_model_ready={probe.get("embed_model_ready")}')

    ollama_pass = bool(probe.get('ok') and probe.get('chat_model_ready') and probe.get('embed_model_ready'))
    if ollama_pass:
        print('RESULT: PASS — Ollama reachable with chat + embed models')
    else:
        print('RESULT: FAIL — Ollama missing or models not pulled')
        print('  Fix: docker compose up -d ollama')
        print(f'        docker exec brent-ollama ollama pull {OLLAMA_CHAT_MODEL}')
        print(f'        docker exec brent-ollama ollama pull {OLLAMA_EMBED_MODEL}')
        print('  And ensure backend OLLAMA_BASE_URL=http://ollama:11434 on the compose network.')
    print()

    # --- (b) Chunk / ingest inspection ---
    print('--- (b) Ingest + first 5 chunks ---')
    docx = os.path.join(SEED_DOCS_DIR, 'BSB_Chatbot_Knowledge_Base.docx')
    if not os.path.isfile(docx):
        # try uploads copy
        alt = os.path.join(REPO, 'data', 'triage', 'uploads', 'BSB_Chatbot_Knowledge_Base.docx')
        docx = alt if os.path.isfile(alt) else docx
    if not os.path.isfile(docx):
        print(f'FAIL: knowledge base not found at {SEED_DOCS_DIR} or uploads')
        return 1

    raw = extract_text(docx)
    preview_chunks = chunk_document(raw)[:5]
    print(f'  source={docx}')
    print(f'  extracted_chars={len(raw)} preview_chunks={len(preview_chunks)}')
    tree_leak = False
    midword_suspect = False
    for i, ch in enumerate(preview_chunks):
        text = ch.get('text') or ''
        ctype = ch.get('chunk_type')
        print(f'\n  [{i}] type={ctype} len={len(text)}')
        print(textwrap.indent(textwrap.fill(text[:500], width=88), '    '))
        if any(c in text for c in '├└│'):
            tree_leak = True
            print('    !! WARNING: ASCII tree characters in this chunk')
        # crude mid-word cut heuristic: chunk starts with lowercase letter mid-token
        if text and text[0].islower() and not text.startswith(('e.g', 'i.e', 'and ', 'or ', 'the ')):
            # only flag if starts with fragment-like short word
            first = text.split(' ', 1)[0]
            if len(first) <= 4 and first.isalpha():
                midword_suspect = True
                print(f'    !! WARNING: possible mid-word start: {first!r}')

    if tree_leak:
        print('\n  CHUNK CHECK: FAIL — tree leakage in first 5 chunks (prose should be clean)')
    else:
        print('\n  CHUNK CHECK: OK — no ASCII-tree leakage in first 5 chunks')
    if midword_suspect:
        print('  CHUNK CHECK: WARN — possible mid-word cut')

    print('\n  Re-ingesting document (rebuild index)...')
    info = ingest_document(docx, original_name=os.path.basename(docx), copy_into_uploads=True)
    print(f'  ingest → chunks={info.get("chunks")} embed_backend={info.get("embed_backend")} '
          f'embed_error={info.get("embed_error")}')
    if info.get('embed_backend') != 'ollama':
        print('  EMBED: FAIL/DEGRADED — using hash fallback (answers will be weak)')
    else:
        print('  EMBED: PASS — Ollama embeddings')
    print()

    # --- (c) Chat questions ---
    print('--- (c) Hardware Q&A via run_triage_chat ---')
    questions = [
        'What does the CR1000XE do?',
        'What sensors are used on the bridge?',
        'What hardware is on the bridge according to the knowledge base?',
        'What is the position of sensor 2?',
    ]
    modes_ok = True
    for q in questions:
        print(f'\nQ: {q}')
        out = run_triage_chat(q)
        mode = out.get('mode')
        degraded = out.get('degraded_mode')
        reason = out.get('reason')
        answer = (out.get('answer') or '')[:600]
        print(f'  mode={mode} degraded_mode={degraded} reason={reason}')
        print(textwrap.indent(textwrap.fill(answer, width=88), '  '))
        if mode not in ('ollama', 'ollama_final'):
            modes_ok = False
            print('  !! expected mode ollama or ollama_final')

    print()
    print('=' * 72)
    if ollama_pass and modes_ok and info.get('embed_backend') == 'ollama' and not tree_leak:
        print('OVERALL: PASS')
        return 0
    print('OVERALL: FAIL (see notes above)')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
