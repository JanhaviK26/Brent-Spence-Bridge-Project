"""Ollama llama3.1 tool-calling triage loop with explicit degraded-mode fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from triage.ollama_client import ollama_chat, probe_ollama
from triage.paths import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL
from triage.tools import TOOL_SPECS, dispatch_tool

logger = logging.getLogger('triage.agent')

MAX_TOOL_ROUNDS = 4

SYSTEM_PROMPT = """You are a structural health monitoring triage agent for the Brent Spence Bridge.
Answer only what the user asked. Be concise.
Do NOT quote anomaly_rate, explained_rate, recall, MSE, or knowledge-base intro boilerplate.
Do NOT dump raw document chunks; synthesize a short natural-language answer from evidence.
NEVER invent hardware, sensor positions, or numbers that are not in tool results.

Available tools (emit a single JSON object, nothing else):
{"tool":"<name>","args":{...}}

Tools:
1) query_construction_log — construction / schedule events
2) query_anomaly_results — flagged anomaly dates (only for spike/anomaly questions)
3) query_uploaded_documents — RAG over uploaded PDFs/DOCX (hardware/doc questions only)
4) get_correlated_sensors — nearby channels (only if asked)

Final response ONLY:
{"answer":"<natural language>","citations":[...],"verdict":"likely_explained"|"unexplained"|"informational"}
"""

RAG_SYNTH_PROMPT = """You answer questions using ONLY the provided retrieved document passages.
If the passages do not contain enough information to answer, reply exactly with:
I don't have information about that in the uploaded documents.
Do not invent facts, locations, distances, or sensor IDs. Do not dump raw chunks —
write 2–5 clear sentences when the passages do answer the question.
Ignore ASCII folder trees unless the question is about file paths.
"""


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            text = m.group(0)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_sensor(question: str) -> Optional[str]:
    m = re.search(r'strain\s*\(?\s*(\d+)\s*\)?', question, re.I)
    if m:
        return f'Strain({int(m.group(1))})'
    m = re.search(r'\bsensor\s*#?\s*(\d+)\b', question, re.I)
    if m:
        return f'Strain({int(m.group(1))})'
    return None


def _extract_date_range(question: str) -> Optional[str]:
    q = question.strip()
    m = re.search(
        r'(spring|summer|fall|autumn|winter)\s+(20\d{2})',
        q, re.I,
    )
    if m:
        return f'{m.group(1).lower()} {m.group(2)}'
    m = re.search(
        r'(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d{2})',
        q, re.I,
    )
    if m:
        return f'{m.group(1)} {m.group(2)}'
    m = re.search(r'(20\d{2})-(\d{2})', q)
    if m:
        return f'{m.group(1)}-{m.group(2)}'
    return None


def _is_construction_question(q: str) -> bool:
    q = q.lower()
    return any(tok in q for tok in (
        'construction', 'schedule event', 'what events', 'which events',
        'overlap', 'falsework', 'cast segment', 'parapet', 'overlay',
    ))


def _is_anomaly_question(q: str) -> bool:
    q = q.lower()
    if _is_construction_question(q) and not any(
        tok in q for tok in ('spike', 'anomal', 'flag', 'why did', 'triage')
    ):
        return False
    return any(tok in q for tok in (
        'anomal', 'spike', 'flag', 'triage', 'why did',
    ))


def _wants_docs(q: str) -> bool:
    q = q.lower()
    return any(tok in q for tok in (
        'knowledge', 'document', 'pdf', 'docx', 'report',
        'hardware', 'cr1000', 'avw', 'logger', 'what is', 'how does',
        'multiplexer', 'knowledge base', 'according to the knowledge',
        'on the bridge', 'sensor', 'position', 'where is', 'what does',
        'what sensors', 'geokon', 'thermistor',
    )) and not _is_anomaly_question(q) and not (
        _is_construction_question(q) and 'hardware' not in q and 'knowledge' not in q
    )


def _wants_correlation(q: str) -> bool:
    q = q.lower()
    return any(tok in q for tok in ('correlat', 'nearby', 'neighbor', 'adjacent', 'related sensor'))


def _degraded_payload(reason: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = {
        'degraded_mode': True,
        'reason': reason or 'ollama_unreachable',
        'ollama_base': OLLAMA_BASE_URL,
        'ollama_model': OLLAMA_CHAT_MODEL,
    }
    if extra:
        out.update(extra)
    return out


def _heuristic_plan(question: str) -> List[Dict[str, Any]]:
    q = question.lower()
    sensor = _extract_sensor(question)
    date_range = _extract_date_range(question)
    calls: List[Dict[str, Any]] = []

    if _is_anomaly_question(q):
        calls.append({'tool': 'query_anomaly_results', 'args': {'sensor': sensor, 'date_range': date_range}})
        calls.append({'tool': 'query_construction_log', 'args': {'date_range': date_range, 'sensor': sensor}})
    elif _is_construction_question(q) or (
        date_range and ('event' in q or 'construct' in q or 'schedule' in q)
    ):
        calls.append({'tool': 'query_construction_log', 'args': {'date_range': date_range, 'sensor': sensor}})
    elif date_range and sensor and not _wants_docs(q):
        calls.append({'tool': 'query_construction_log', 'args': {'date_range': date_range, 'sensor': sensor}})

    if sensor and _wants_correlation(q):
        calls.append({'tool': 'get_correlated_sensors', 'args': {'sensor': sensor, 'date_range': date_range}})

    if _wants_docs(q):
        calls.append({'tool': 'query_uploaded_documents', 'args': {'question': question}})
    elif not calls:
        calls.append({'tool': 'query_uploaded_documents', 'args': {'question': question}})

    seen = set()
    out = []
    for c in calls:
        key = (c['tool'], json.dumps(c.get('args') or {}, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _pick_primary_event(events: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
    return events[0]


def _llm_synthesize_rag(question: str, hits: List[Dict[str, Any]]) -> tuple[Optional[str], Optional[str]]:
    """Force RAG answer through Ollama when reachable. Returns (answer, error)."""
    context = []
    for i, h in enumerate(hits[:5], 1):
        src = h.get('source') or 'doc'
        ctype = h.get('chunk_type') or 'prose'
        score = h.get('score')
        text = (h.get('text') or '').strip()
        context.append(f'[{i}] source={src} type={ctype} score={score}\n{text}')
    messages = [
        {'role': 'system', 'content': RAG_SYNTH_PROMPT},
        {
            'role': 'user',
            'content': (
                f'Question: {question}\n\n'
                f'Retrieved passages:\n\n' + '\n\n---\n\n'.join(context) + '\n\n'
                'Write the answer now (plain text, not JSON).'
            ),
        },
    ]
    return ollama_chat(messages, temperature=0.1)


def _docs_no_info_answer() -> str:
    return (
        "I don't have information about that in the uploaded documents "
        '(no passage scored above the relevance threshold).'
    )


def _synthesize_from_tools(
    question: str,
    tool_results: List[Dict[str, Any]],
    *,
    ollama_ok: bool,
    ollama_error: Optional[str],
) -> Dict[str, Any]:
    citations: List[str] = []
    by_source = {r.get('tool'): r.get('result') for r in tool_results}
    q = (question or '').lower()
    construction_only = _is_construction_question(q) and not _is_anomaly_question(q)
    docs_only = _wants_docs(q) and not _is_anomaly_question(q) and not construction_only

    anom = by_source.get('query_anomaly_results') or {}
    clog = by_source.get('query_construction_log') or {}
    docs = by_source.get('query_uploaded_documents') or {}
    corr = by_source.get('get_correlated_sensors') or {}

    events = (clog.get('events') or []) if isinstance(clog, dict) else []
    anomaly_dates = (anom.get('anomaly_dates') or []) if isinstance(anom, dict) else []
    hits = (docs.get('hits') or []) if isinstance(docs, dict) else []
    docs_relevant = bool(docs.get('relevant')) if isinstance(docs, dict) else bool(hits)
    sensor = (anom.get('sensor') if isinstance(anom, dict) else None) or _extract_sensor(question)

    embed_backend = docs.get('embed_backend') if isinstance(docs, dict) else None
    embed_error = docs.get('embed_error') if isinstance(docs, dict) else None

    base_meta: Dict[str, Any] = {
        'tool_trace': tool_results,
        'ollama_base': OLLAMA_BASE_URL,
        'ollama_model': OLLAMA_CHAT_MODEL,
        'embed_backend': embed_backend,
        'degraded_mode': False,
        'reason': None,
    }
    if embed_backend == 'hash':
        base_meta['degraded_mode'] = True
        base_meta['reason'] = embed_error or 'hash_embeddings'
    if not ollama_ok:
        base_meta['degraded_mode'] = True
        base_meta['reason'] = ollama_error or 'ollama_unreachable'

    # --- Construction-only answers ---
    if construction_only:
        citations.append('construction_log')
        if not events:
            answer = (
                f"No construction-log events found"
                f"{f' for {sensor}' if sensor else ''}"
                f"{f' in {_extract_date_range(question)}' if _extract_date_range(question) else ''}."
            )
        else:
            lines = []
            for e in events:
                ch = e.get('channels_affected')
                extra = f', channels {ch}' if ch else ''
                lines.append(
                    f"- {e.get('event')} ({e.get('date_start')}–{e.get('date_end')}){extra}"
                )
            who = f" affecting {sensor}" if sensor else ''
            when = f" in {_extract_date_range(question)}" if _extract_date_range(question) else ''
            answer = f"Construction events{who}{when}:\n" + '\n'.join(lines)
        out = {
            **base_meta,
            'answer': answer,
            'citations': citations,
            'verdict': 'informational',
            'mode': 'heuristic',
        }
        return out

    # --- Docs / hardware answers ---
    if docs_only or (hits and _wants_docs(q) and not _is_anomaly_question(q)) or (
        isinstance(docs, dict) and 'hits' in docs and not events and not anomaly_dates
    ):
        citations.append('uploaded_documents')
        if not hits or not docs_relevant:
            answer = _docs_no_info_answer()
            mode = 'heuristic'
            if ollama_ok:
                # Still ask LLM to phrase a refusal with empty context once
                llm_ans, llm_err = _llm_synthesize_rag(question, [])
                if llm_ans:
                    answer = llm_ans.strip()
                    mode = 'ollama_final'
                elif llm_err:
                    logger.error(
                        'run_triage_chat RAG synthesize failed; using no-info heuristic. error=%s',
                        llm_err,
                    )
            out = {
                **base_meta,
                'answer': answer,
                'citations': citations,
                'verdict': 'informational',
                'mode': mode,
            }
            if mode == 'heuristic' and ollama_ok is False:
                logger.error(
                    'run_triage_chat FALLBACK to heuristic docs mode (no Ollama). reason=%s',
                    base_meta.get('reason'),
                )
            return out

        # Prefer real LLM synthesis when Ollama is up
        if ollama_ok:
            llm_ans, llm_err = _llm_synthesize_rag(question, hits)
            if llm_ans:
                return {
                    **base_meta,
                    'answer': llm_ans.strip(),
                    'citations': citations,
                    'verdict': 'informational',
                    'mode': 'ollama_final',
                    'degraded_mode': bool(base_meta.get('degraded_mode')),
                    'reason': base_meta.get('reason') if base_meta.get('degraded_mode') else None,
                }
            logger.error(
                'run_triage_chat never got usable Ollama response for RAG; '
                'falling back to heuristic. error=%s',
                llm_err,
            )
            base_meta['degraded_mode'] = True
            base_meta['reason'] = llm_err or 'ollama_chat_failed'

        # Heuristic-only path: NEVER dump raw chunks as the answer
        logger.error(
            'run_triage_chat FALLBACK to _synthesize_from_tools heuristic docs mode '
            '(no usable Ollama generation). reason=%s',
            base_meta.get('reason'),
        )
        # Give a short structured summary from high-scoring prose only
        snippets = []
        for h in hits[:2]:
            if (h.get('chunk_type') or 'prose') == 'code':
                continue
            text = (h.get('text') or '').strip()
            if re.search(r'(?i)friendly knowledge base|curious human|├──', text[:200]):
                continue
            if len(text) > 280:
                text = text[:280].rsplit(' ', 1)[0] + '…'
            snippets.append(text)
        if not snippets:
            answer = _docs_no_info_answer()
        else:
            answer = (
                '(Degraded mode — Ollama unavailable; showing short excerpts, not a synthesized answer.)\n\n'
                + '\n\n'.join(snippets)
            )
        return {
            **base_meta,
            'answer': answer,
            'citations': citations,
            'verdict': 'informational',
            'mode': 'heuristic',
            'degraded_mode': True,
            'reason': base_meta.get('reason') or 'ollama_unreachable',
        }

    # --- Anomaly triage answers ---
    parts: List[str] = []
    verdict = 'informational'

    if sensor or anomaly_dates:
        citations.append('anomaly_results')
        label = sensor or 'Sensor'
        if anomaly_dates:
            sample = ', '.join(anomaly_dates[:10])
            more = f' (+{len(anomaly_dates) - 10} more)' if len(anomaly_dates) > 10 else ''
            parts.append(f"{label} was flagged on: {sample}{more}.")
        else:
            parts.append(f"No flagged anomaly dates found for {label} in that window.")

    if events:
        citations.append('construction_log')
        primary = _pick_primary_event(events, question)
        ev_list = ', '.join(
            f"{e.get('event')} ({e.get('date_start')}–{e.get('date_end')})"
            for e in events[:4]
        )
        parts.append(f"Overlapping construction activity: {ev_list}.")
        verdict = 'likely_explained'
        parts.append(
            f"Likely explained by {primary.get('event')} "
            f"[{primary.get('date_start')}–{primary.get('date_end')}] "
            f"(construction_log)."
        )
    elif anomaly_dates:
        verdict = 'unexplained'
        parts.append(
            'Unexplained — recommend manual review (no overlapping construction-log event).'
        )

    if corr and _wants_correlation(q):
        citations.append('sensor_correlation')
        nbr = corr.get('neighbor_anomaly_snapshot') or []
        flagged = [n['sensor'] for n in nbr if n.get('anomaly_dates')]
        parts.append(
            f"Nearby channels also flagged: {', '.join(flagged) if flagged else 'none'}."
        )

    if not parts:
        parts.append(
            'I could not gather enough evidence. '
            'Try naming a sensor (e.g. Strain(3)) and a month (e.g. June 2016).'
        )

    answer = ' '.join(parts)
    if ollama_ok:
        polished, err = ollama_chat([
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {
                'role': 'user',
                'content': (
                    f'Question: {question}\n\nTool results JSON:\n'
                    f'{json.dumps(tool_results, default=str)[:12000]}\n\n'
                    'Return the final {"answer","citations","verdict"} JSON only. '
                    'Answer only what was asked; no rates; no knowledge-base intro text.'
                ),
            },
        ])
        parsed = _extract_json(polished or '')
        if parsed and parsed.get('answer'):
            return {
                **base_meta,
                'answer': parsed['answer'],
                'citations': parsed.get('citations') or citations,
                'verdict': parsed.get('verdict') or verdict,
                'mode': 'ollama_final',
            }
        if err:
            logger.error('Anomaly polish via Ollama failed: %s', err)
            base_meta['degraded_mode'] = True
            base_meta['reason'] = err

    if not ollama_ok:
        logger.error(
            'run_triage_chat FALLBACK to heuristic (no Ollama). reason=%s',
            base_meta.get('reason'),
        )

    return {
        **base_meta,
        'answer': answer,
        'citations': citations,
        'verdict': verdict,
        'mode': 'heuristic',
    }


def run_triage_chat(
    message: str,
    *,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    message = (message or '').strip()
    if not message:
        return {'error': 'Empty message', 'answer': '', 'degraded_mode': False}

    probe = probe_ollama(timeout=3.0)
    ollama_ok = bool(probe.get('ok') and probe.get('chat_model_ready'))
    ollama_error = None
    if not probe.get('ok'):
        ollama_error = probe.get('error') or 'ollama_unreachable'
        logger.error(
            'run_triage_chat: Ollama unreachable url=%s error=%s — heuristic mode',
            probe.get('url'), ollama_error,
        )
    elif not probe.get('chat_model_ready'):
        ollama_error = f"chat model '{OLLAMA_CHAT_MODEL}' not pulled"
        ollama_ok = False
        logger.error('run_triage_chat: %s available=%s', ollama_error, probe.get('models'))

    messages: List[Dict[str, str]] = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    for turn in (history or [])[-6:]:
        role = turn.get('role') or 'user'
        content = turn.get('content') or ''
        if content:
            messages.append({'role': role, 'content': content})
    messages.append({'role': 'user', 'content': message})

    tool_results: List[Dict[str, Any]] = []
    used_ollama = False

    # Docs/hardware questions: always retrieve first, then synthesize via RAG.
    # Do not let the free-form tool loop invent answers without evidence.
    force_docs_rag = _wants_docs(message) and not _is_anomaly_question(message) and not _is_construction_question(message)

    if ollama_ok and not force_docs_rag:
        for _round in range(MAX_TOOL_ROUNDS):
            content, err = ollama_chat(messages)
            if not content:
                if err:
                    logger.error('Ollama tool-loop chat failed: %s', err)
                    ollama_error = err
                    ollama_ok = False
                break
            used_ollama = True
            parsed = _extract_json(content)
            if not parsed:
                messages.append({'role': 'assistant', 'content': content})
                messages.append({
                    'role': 'user',
                    'content': 'Respond with JSON only: either a tool call or the final answer object.',
                })
                continue
            if parsed.get('answer'):
                return {
                    'answer': parsed['answer'],
                    'citations': parsed.get('citations') or [],
                    'verdict': parsed.get('verdict') or 'informational',
                    'tool_trace': tool_results,
                    'mode': 'ollama',
                    'degraded_mode': False,
                    'reason': None,
                    'tools_available': [t['name'] for t in TOOL_SPECS],
                    'ollama_base': OLLAMA_BASE_URL,
                    'ollama_model': OLLAMA_CHAT_MODEL,
                }
            tool = parsed.get('tool')
            if not tool:
                continue
            args = parsed.get('args') or {}
            result = dispatch_tool(str(tool), args if isinstance(args, dict) else {})
            tool_results.append({'tool': tool, 'args': args, 'result': result})
            messages.append({'role': 'assistant', 'content': json.dumps(parsed)})
            messages.append({
                'role': 'user',
                'content': (
                    f'Tool `{tool}` result:\n{json.dumps(result, default=str)[:8000]}\n'
                    'Continue: call another tool as JSON, or return the final answer JSON.'
                ),
            })

    if not tool_results:
        for call in _heuristic_plan(message):
            result = dispatch_tool(call['tool'], call.get('args') or {})
            tool_results.append({'tool': call['tool'], 'args': call.get('args'), 'result': result})

    out = _synthesize_from_tools(
        message,
        tool_results,
        ollama_ok=ollama_ok,
        ollama_error=ollama_error,
    )
    if used_ollama and out.get('mode') == 'heuristic':
        out['mode'] = 'ollama_partial_heuristic'
    if out.get('mode') == 'heuristic' and not out.get('degraded_mode') and not ollama_ok:
        out['degraded_mode'] = True
        out['reason'] = ollama_error or 'ollama_unreachable'
    out['tools_available'] = [t['name'] for t in TOOL_SPECS]
    out['ollama_base'] = OLLAMA_BASE_URL
    out['ollama_model'] = OLLAMA_CHAT_MODEL
    return out
