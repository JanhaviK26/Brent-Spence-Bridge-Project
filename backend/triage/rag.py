"""PDF/DOCX ingestion, chunking, embedding, and FAISS retrieval."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from triage.paths import (
    SEED_DOCS_DIR,
    TRIAGE_INDEX_DIR,
    TRIAGE_UPLOAD_DIR,
    ensure_triage_dirs,
)
from triage.ollama_client import ollama_embed

logger = logging.getLogger('triage.rag')

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5
MIN_RELEVANCE = 0.18  # cosine/IP floor for hash/ollama normalized vectors

_TREE_LINE = re.compile(r'^[\s│├└─\|\\/+]*[├└─\\|].*|^\s*[├└].*|^[│\s]*[├└]')
_TREE_CHARS = re.compile(r'[├└│─┌┐┘┴┬┤▄▀■□◆◇]')


def _safe_name(name: str) -> str:
    base = os.path.basename(name)
    return re.sub(r'[^A-Za-z0-9._-]+', '_', base)[:180]


def extract_text(path: str) -> str:
    lower = path.lower()
    if lower.endswith('.pdf'):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError('pypdf is required to read PDF uploads') from exc
        reader = PdfReader(path)
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or '')
            except Exception:
                continue
        return '\n'.join(parts)
    if lower.endswith('.docx'):
        # Prefer python-docx when available; else stdlib zip+xml (no lxml).
        try:
            import docx
            doc = docx.Document(path)
            return '\n'.join(p.text for p in doc.paragraphs if p.text and p.text.strip())
        except Exception:
            import zipfile
            import xml.etree.ElementTree as ET
            with zipfile.ZipFile(path) as zf:
                root = ET.fromstring(zf.read('word/document.xml'))
            paras = []
            for p in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
                texts = [
                    (t.text or '')
                    for t in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')
                ]
                line = ''.join(texts).strip()
                if line:
                    paras.append(line)
            return '\n'.join(paras)
    if lower.endswith('.txt') or lower.endswith('.md'):
        with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
            return fh.read()
    raise ValueError(f'Unsupported document type: {path}')


def _is_tree_or_code_line(line: str) -> bool:
    s = line.rstrip()
    if not s.strip():
        return False
    if _TREE_CHARS.search(s) or _TREE_LINE.match(s):
        return True
    # dense path/listing lines
    if re.search(r'(?i)(/[\w.-]+){2,}|\\[\w.-]+\\[\w.-]+|\.dat\b|\.csv\b', s) and len(s) < 120:
        if s.count('/') >= 2 or s.count('\\') >= 2:
            return True
    # bare project/folder roots used in hierarchy sections
    if re.match(r'^[A-Za-z0-9._-]+/(?:\s|$)', s) and ' ' not in s.strip():
        return True
    return False


def split_prose_and_code(text: str) -> Tuple[str, str]:
    """Separate ASCII folder-tree / path listings from prose."""
    prose_lines: List[str] = []
    code_lines: List[str] = []
    in_hierarchy = False
    for line in (text or '').splitlines():
        stripped = line.strip()
        if re.search(r'(?i)folder hierarchy|directory tree|file structure|big picture', stripped):
            in_hierarchy = True
            code_lines.append(line.rstrip())
            continue
        if in_hierarchy:
            # leave hierarchy block on blank line followed by a numbered prose section
            if re.match(r'^\d+\.\d*\s+\S', stripped) and 'folder' not in stripped.lower():
                in_hierarchy = False
            elif _is_tree_or_code_line(line) or not stripped or re.match(r'^[A-Za-z0-9._/-]+$', stripped):
                code_lines.append(line.rstrip())
                continue
            else:
                # still in hierarchy until a clear prose sentence
                if len(stripped) < 80 and ('/' in stripped or stripped.endswith('/')):
                    code_lines.append(line.rstrip())
                    continue
                in_hierarchy = False
        if _is_tree_or_code_line(line):
            code_lines.append(line.rstrip())
        else:
            prose_lines.append(line.rstrip())
    return '\n'.join(prose_lines).strip(), '\n'.join(code_lines).strip()


def _split_sentences(paragraph: str) -> List[str]:
    para = re.sub(r'[ \t]+', ' ', (paragraph or '').strip())
    if not para:
        return []
    # Keep abbreviations somewhat intact; split on .!? followed by space+capital/digit
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\"\'(])', para)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Recursive-ish splitter: paragraphs -> sentences -> pack without mid-sentence cuts.
    Only falls through to word-splitting when a single sentence exceeds chunk_size.
    """
    prose, _code = split_prose_and_code(text or '')
    if not prose.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r'\n\s*\n+', prose) if p.strip()]
    if not paragraphs:
        # single-newline paragraphs
        paragraphs = [p.strip() for p in prose.split('\n') if p.strip()]

    units: List[str] = []
    for para in paragraphs:
        sents = _split_sentences(para)
        if sents:
            units.extend(sents)
        else:
            units.append(para)

    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if buf:
            chunks.append(' '.join(buf).strip())
            buf = []
            buf_len = 0

    for unit in units:
        if len(unit) <= chunk_size:
            extra = (1 if buf else 0) + len(unit)
            if buf and buf_len + extra > chunk_size:
                flush()
                # overlap: keep trailing sentences that fit
                if overlap > 0 and chunks:
                    prev = chunks[-1]
                    # take last ~overlap chars worth of sentences from previous chunk
                    prev_sents = _split_sentences(prev) or [prev]
                    keep: List[str] = []
                    keep_len = 0
                    for s in reversed(prev_sents):
                        if keep_len + len(s) + 1 > overlap:
                            break
                        keep.insert(0, s)
                        keep_len += len(s) + 1
                    buf = keep[:]
                    buf_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
            buf.append(unit)
            buf_len += len(unit) + (1 if len(buf) > 1 else 0)
            continue

        # Oversized sentence: flush then hard-split on words
        flush()
        words = unit.split(' ')
        cur: List[str] = []
        cur_len = 0
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > chunk_size:
                chunks.append(' '.join(cur))
                # word-level overlap
                overlap_words: List[str] = []
                ow_len = 0
                for pw in reversed(cur):
                    if ow_len + len(pw) + 1 > overlap:
                        break
                    overlap_words.insert(0, pw)
                    ow_len += len(pw) + 1
                cur = overlap_words + [w]
                cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            chunks.append(' '.join(cur))

    flush()
    return [c for c in chunks if c]


def chunk_document(text: str) -> List[Dict[str, Any]]:
    """Return chunk dicts with type prose|code."""
    prose, code = split_prose_and_code(text or '')
    out: List[Dict[str, Any]] = []
    for i, c in enumerate(chunk_text(prose)):
        out.append({'text': c, 'chunk_type': 'prose', 'local_index': i})
    if code.strip():
        # Keep code/tree as separate coarse chunks (paragraph packs)
        code_paras = [p.strip() for p in re.split(r'\n\s*\n+', code) if p.strip()]
        if not code_paras:
            code_paras = [code.strip()]
        buf = ''
        local = 0
        for para in code_paras:
            if buf and len(buf) + len(para) + 1 > CHUNK_SIZE:
                out.append({'text': buf, 'chunk_type': 'code', 'local_index': local})
                local += 1
                buf = para
            else:
                buf = f'{buf}\n{para}'.strip() if buf else para
        if buf:
            out.append({'text': buf, 'chunk_type': 'code', 'local_index': local})
    return out


def _meta_path() -> str:
    return os.path.join(TRIAGE_INDEX_DIR, 'meta.json')


def _index_path() -> str:
    return os.path.join(TRIAGE_INDEX_DIR, 'index.faiss')


def _load_meta() -> Dict[str, Any]:
    path = _meta_path()
    if not os.path.isfile(path):
        return {'documents': [], 'chunks': [], 'embed_backend': None, 'dim': None}
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def _save_meta(meta: Dict[str, Any]) -> None:
    ensure_triage_dirs()
    with open(_meta_path(), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, indent=2)


def _ollama_available(timeout: float = 3.0) -> bool:
    from triage.ollama_client import probe_ollama
    return bool(probe_ollama(timeout=timeout).get('ok'))


def _hash_embed(texts: List[str], dim: int = 384) -> np.ndarray:
    """Deterministic local fallback embedding (no external model)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = re.findall(r'[a-z0-9]+', (text or '').lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode('utf-8')).hexdigest(), 16)
            idx = h % dim
            sign = 1.0 if (h // dim) % 2 == 0 else -1.0
            out[i, idx] += sign
        n = np.linalg.norm(out[i]) + 1e-9
        out[i] /= n
    return out


def embed_texts(texts: List[str]) -> Tuple[np.ndarray, str, Optional[str]]:
    """
    Returns (vectors, backend, error_reason).
    backend is 'ollama' or 'hash'. error_reason set when falling back.
    """
    vectors, err = ollama_embed(texts)
    if vectors is not None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.size:
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
            return arr / norms, 'ollama', None
        err = err or 'empty_ollama_vectors'
    reason = err or 'ollama_unreachable'
    logger.warning(
        'embed_texts FALLBACK to hash embeddings (%d texts). reason=%s',
        len(texts), reason,
    )
    return _hash_embed(texts), 'hash', reason


def _faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except Exception:
        return False


def _vectors_path() -> str:
    return os.path.join(TRIAGE_INDEX_DIR, 'vectors.npy')


def _write_faiss(vectors: np.ndarray) -> None:
    ensure_triage_dirs()
    if vectors.ndim != 2:
        vectors = np.zeros((0, 384), dtype=np.float32)
    # Always persist raw vectors for numpy fallback / reload
    np.save(_vectors_path(), vectors.astype(np.float32))
    if not _faiss_available():
        return
    import faiss
    if vectors.shape[0] == 0:
        index = faiss.IndexFlatIP(int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[1] else 384)
        faiss.write_index(index, _index_path())
        return
    index = faiss.IndexFlatIP(int(vectors.shape[1]))
    index.add(np.ascontiguousarray(vectors.astype(np.float32)))
    faiss.write_index(index, _index_path())


def _search_vectors(q_vec: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (scores[1,k], idxs[1,k]). Prefer FAISS; else numpy cosine."""
    if _faiss_available() and os.path.isfile(_index_path()):
        import faiss
        index = faiss.read_index(_index_path())
        if index.ntotal > 0 and q_vec.shape[1] == index.d:
            k2 = min(k, int(index.ntotal))
            return index.search(np.ascontiguousarray(q_vec.astype(np.float32)), k2)
    if not os.path.isfile(_vectors_path()):
        return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.int64)
    mat = np.load(_vectors_path())
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.int64)
    if q_vec.shape[1] != mat.shape[1]:
        return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.int64)
    scores = (mat @ q_vec[0]).astype(np.float32)
    k2 = min(k, mat.shape[0])
    idxs = np.argsort(-scores)[:k2]
    return scores[idxs][None, :], idxs[None, :].astype(np.int64)


def _read_faiss():
    # Kept for compatibility; search uses _search_vectors
    if _faiss_available() and os.path.isfile(_index_path()):
        import faiss
        return faiss.read_index(_index_path())
    return None


def rebuild_index_from_meta(meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    meta = meta or _load_meta()
    texts = [c.get('text', '') for c in meta.get('chunks') or []]
    if not texts:
        _write_faiss(np.zeros((0, 384), dtype=np.float32))
        meta['embed_backend'] = None
        meta['embed_error'] = None
        meta['dim'] = 384
        _save_meta(meta)
        return meta
    vectors, backend, err = embed_texts(texts)
    meta['embed_backend'] = backend
    meta['embed_error'] = err
    meta['dim'] = int(vectors.shape[1])
    _write_faiss(vectors)
    _save_meta(meta)
    if backend == 'hash':
        logger.warning('Index rebuilt with HASH embeddings (degraded). reason=%s', err)
    else:
        logger.info('Index rebuilt with Ollama embeddings dim=%s n=%s', meta['dim'], len(texts))
    return meta


def ingest_document(
    src_path: str,
    *,
    original_name: Optional[str] = None,
    copy_into_uploads: bool = True,
) -> Dict[str, Any]:
    ensure_triage_dirs()
    if not os.path.isfile(src_path):
        raise FileNotFoundError(src_path)
    name = _safe_name(original_name or os.path.basename(src_path))
    dest = os.path.join(TRIAGE_UPLOAD_DIR, name)
    if copy_into_uploads:
        if os.path.abspath(src_path) != os.path.abspath(dest):
            shutil.copy2(src_path, dest)
        path = dest
    else:
        path = src_path

    text = extract_text(path)
    chunk_dicts = chunk_document(text)
    if not chunk_dicts:
        raise ValueError(f'No extractable text in {name}')

    meta = _load_meta()
    # Replace prior chunks for same document name
    meta['chunks'] = [c for c in (meta.get('chunks') or []) if c.get('source') != name]
    docs = [d for d in (meta.get('documents') or []) if d.get('name') != name]
    docs.append({
        'name': name,
        'path': path,
        'chars': len(text),
        'chunks': len(chunk_dicts),
        'prose_chunks': sum(1 for c in chunk_dicts if c.get('chunk_type') == 'prose'),
        'code_chunks': sum(1 for c in chunk_dicts if c.get('chunk_type') == 'code'),
    })
    meta['documents'] = docs
    for i, ch in enumerate(chunk_dicts):
        meta['chunks'].append({
            'id': f'{name}::{i}',
            'source': name,
            'chunk_index': i,
            'chunk_type': ch.get('chunk_type') or 'prose',
            'text': ch.get('text') or '',
        })
    meta = rebuild_index_from_meta(meta)
    return {
        'name': name,
        'chunks': len(chunk_dicts),
        'chars': len(text),
        'embed_backend': meta.get('embed_backend'),
        'embed_error': meta.get('embed_error'),
        'documents': len(meta.get('documents') or []),
    }


def list_documents() -> List[Dict[str, Any]]:
    return list((_load_meta().get('documents') or []))


_INTRO_SKIP = re.compile(
    r'(?i)^(meet the brent|a friendly knowledge base|hi!\s*this document|this project is a collaboration)',
)
_HARDWARE_TERMS = (
    'cr1000', 'avw200', 'am16', 'multiplexer', 'geokon', 'vibrating wire',
    'data logger', 'thermistor', 'strain gauge', 'hardware', 'sensor',
)


def _is_boilerplate_chunk(text: str) -> bool:
    t = (text or '').strip()
    if not t:
        return True
    if _INTRO_SKIP.search(t[:120]):
        return True
    # Very generic intro without hardware nouns
    low = t.lower()
    if 'friendly knowledge base' in low or 'curious human' in low:
        return True
    return False


def _keyword_score(text: str, question: str) -> float:
    low = (text or '').lower()
    q = (question or '').lower()
    score = 0.0
    for term in _HARDWARE_TERMS:
        if term in q and term in low:
            score += 2.0
        elif term in low:
            score += 0.35
    # Prefer the dedicated hardware section
    if 'the hardware' in low or 'cr1000xe' in low or 'avw200' in low:
        score += 2.5
    if 'am16/32b' in low or 'multiplexer' in low:
        score += 1.5
    if 'geokon' in low:
        score += 1.0
    # token overlap
    q_toks = set(re.findall(r'[a-z0-9]{3,}', q))
    t_toks = set(re.findall(r'[a-z0-9]{3,}', low))
    if q_toks:
        score += 1.5 * len(q_toks & t_toks) / max(len(q_toks), 1)
    return score


def query_uploaded_documents(question: str, top_k: int = TOP_K) -> Dict[str, Any]:
    meta = _load_meta()
    chunks = meta.get('chunks') or []
    if not chunks:
        return {
            'hits': [],
            'message': 'No documents indexed yet. Upload a PDF/DOCX first.',
            'source': 'uploaded_documents',
            'max_score': 0.0,
            'relevant': False,
        }
    if not os.path.isfile(_vectors_path()) and not os.path.isfile(_index_path()):
        rebuild_index_from_meta(meta)

    q = (question or '').strip()
    wants_paths = bool(re.search(
        r'(?i)\b(path|folder|directory|file structure|pipeline|\.dat|\.csv|datfiles)\b',
        q,
    ))
    search_q = q
    if re.search(r'(?i)hardware|logger|multiplexer|cr1000|avw|geokon', q):
        search_q = (
            f'{q} CR1000XE AVW200 AM16/32B multiplexer Geokon vibrating wire '
            'strain gauge thermistor data logger hardware'
        )

    q_vec, backend, embed_err = embed_texts([search_q])
    meta_dim = meta.get('dim')
    if meta_dim and int(meta_dim) != int(q_vec.shape[1]):
        meta = rebuild_index_from_meta(meta)
        q_vec, backend, embed_err = embed_texts([search_q])

    candidate_idxs = []
    for i, c in enumerate(chunks):
        ctype = (c.get('chunk_type') or 'prose').lower()
        if ctype == 'code' and not wants_paths:
            continue
        text_c = c.get('text') or ''
        if not wants_paths and (_is_boilerplate_chunk(text_c) or _TREE_CHARS.search(text_c)):
            continue
        candidate_idxs.append(i)

    if not candidate_idxs:
        candidate_idxs = list(range(len(chunks)))

    fetch_k = min(max(int(top_k) * 5, 15), len(chunks))
    scores, idxs = _search_vectors(q_vec, fetch_k)

    scored: List[Dict[str, Any]] = []
    seen = set()
    if scores.size:
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
            if idx < 0 or idx >= len(chunks):
                continue
            if idx not in candidate_idxs and not wants_paths:
                continue
            c = chunks[idx]
            ctype = (c.get('chunk_type') or 'prose').lower()
            if ctype == 'code' and not wants_paths:
                continue
            text_c = c.get('text') or ''
            if not wants_paths and (_is_boilerplate_chunk(text_c) or _TREE_CHARS.search(text_c)):
                continue
            key = c.get('id') or f"{c.get('source')}::{c.get('chunk_index')}"
            if key in seen:
                continue
            seen.add(key)
            scored.append({
                'score': float(score),
                'rank_score': float(score) + 0.05 * _keyword_score(text_c, q),
                'source': c.get('source'),
                'chunk_index': c.get('chunk_index'),
                'chunk_type': ctype,
                'text': text_c,
            })

    if len(scored) < top_k:
        for idx in candidate_idxs:
            c = chunks[idx]
            text_c = c.get('text') or ''
            ctype = (c.get('chunk_type') or 'prose').lower()
            if ctype == 'code' and not wants_paths:
                continue
            key = c.get('id') or f"{c.get('source')}::{c.get('chunk_index')}"
            if key in seen:
                continue
            ks = _keyword_score(text_c, search_q)
            if ks < 1.2:
                continue
            seen.add(key)
            scored.append({
                'score': ks / 10.0,
                'rank_score': ks,
                'source': c.get('source'),
                'chunk_index': c.get('chunk_index'),
                'chunk_type': ctype,
                'text': text_c,
            })

    scored.sort(key=lambda h: h['rank_score'], reverse=True)

    # Hardware questions: prefer inventory sections, drop trees/paths
    if re.search(r'(?i)hardware|cr1000|avw|multiplexer|on the bridge|what sensors', q):
        hw_hits = []
        for h in scored:
            low = (h.get('text') or '').lower()
            if h.get('chunk_type') == 'code':
                continue
            if any(bad in low for bad in ('├──', 'endpier', '.dat', 'toa5_', 'csvfiles')):
                continue
            if any(good in low for good in (
                'cr1000', 'avw200', 'am16', 'multiplexer', 'geokon',
                '1.1 ', '1.2 ', '1.3 ', '1.4 ', 'the hardware', 'sensor',
            )):
                text_c = h.get('text') or ''
                m = re.search(
                    r'(1\.\s*The Hardware.*|1\.[1-5]\s+[^\n]+.*)',
                    text_c,
                    re.I | re.S,
                )
                if m:
                    h = {**h, 'text': m.group(1).strip()}
                hw_hits.append(h)
        if hw_hits:
            def _sec_key(h):
                m = re.search(r'1\.(\d+)', h.get('text') or '')
                if m:
                    return (0, int(m.group(1)))
                if re.search(r'1\.\s*The Hardware', h.get('text') or '', re.I):
                    return (0, 0)
                return (1, h.get('chunk_index') if h.get('chunk_index') is not None else 999)
            hw_hits.sort(key=_sec_key)
            scored = hw_hits

    hits = scored[: int(top_k)]
    max_score = float(hits[0]['score']) if hits else 0.0
    relevant = bool(hits) and (
        max_score >= MIN_RELEVANCE or (hits[0].get('rank_score') or 0) >= 2.5
    )

    # Specific factual asks (e.g. "position of sensor 2") need lexical support
    # in the hit text — vector similarity alone often matches nearby hardware prose.
    q_toks = set(re.findall(r'[a-z0-9]{2,}', q.lower()))
    rare = q_toks - {
        'what', 'where', 'when', 'which', 'how', 'does', 'do', 'the', 'a', 'an',
        'is', 'are', 'of', 'on', 'in', 'to', 'for', 'and', 'or', 'with', 'about',
    }
    # Single-digit / short numeric tokens from questions like "sensor 2"
    for m in re.finditer(r'(?i)\b(?:sensor|strain)\s*\(?\s*(\d+)\s*\)?', q):
        rare.add(m.group(1))
    rare.discard('2')  # alone too noisy; only keep via sensor/strain pairing below
    if rare and hits:
        joined = ' '.join((h.get('text') or '').lower() for h in hits[:3])
        support = 0
        for tok in rare:
            if tok.isdigit():
                # require sensor/strain + number co-occurrence, not "2-channel"
                if re.search(rf'(?i)\b(?:sensor|strain)\s*\(?\s*{re.escape(tok)}\s*\)?', joined):
                    support += 1
            elif tok in joined:
                support += 1
        # Also credit explicit "sensor N" / "strain(N)" phrases from the question
        for m in re.finditer(r'(?i)\b(?:sensor|strain)\s*\(?\s*(\d+)\s*\)?', q):
            num = m.group(1)
            if re.search(rf'(?i)\b(?:sensor|strain)\s*\(?\s*{re.escape(num)}\s*\)?', joined):
                support += 1
            else:
                # missing required entity id → not relevant
                support = 0
                break
        need = max(1, min(2, (len(rare) + 1) // 2))
        # Position/location questions with no location language in hits
        if re.search(r'(?i)\b(position|location|where)\b', q) and not re.search(
            r'(?i)\b(position|location|where|north|south|pier|span|meter|ft)\b', joined
        ):
            support = 0
        if support < need:
            logger.info(
                'query_uploaded_documents lexical miss q=%r support=%s need=%s rare=%s',
                q[:80], support, need, sorted(rare),
            )
            relevant = False

    if not relevant:
        logger.info(
            'query_uploaded_documents low relevance q=%r max_score=%.4f hits=%d',
            q[:80], max_score, len(hits),
        )
        hits = []

    return {
        'hits': hits,
        'source': 'uploaded_documents',
        'embed_backend': backend,
        'embed_error': embed_err,
        'index_backend': 'faiss' if _faiss_available() else 'numpy',
        'max_score': max_score,
        'relevant': relevant,
    }



def ensure_seed_documents() -> Dict[str, Any]:
    """Ingest files from public/chatbotpdfs if not already indexed."""
    ensure_triage_dirs()
    seeded = []
    skipped = []
    if not os.path.isdir(SEED_DOCS_DIR):
        return {'seeded': [], 'skipped': [], 'message': f'Seed dir missing: {SEED_DOCS_DIR}'}
    meta = _load_meta()
    known = {d.get('name') for d in (meta.get('documents') or [])}
    for name in sorted(os.listdir(SEED_DOCS_DIR)):
        lower = name.lower()
        if not (lower.endswith('.pdf') or lower.endswith('.docx') or lower.endswith('.txt')):
            continue
        safe = _safe_name(name)
        if safe in known:
            skipped.append(name)
            continue
        path = os.path.join(SEED_DOCS_DIR, name)
        try:
            info = ingest_document(path, original_name=name, copy_into_uploads=True)
            seeded.append(info)
        except Exception as exc:
            skipped.append(f'{name} ({exc})')
    return {'seeded': seeded, 'skipped': skipped, 'documents': list_documents()}
