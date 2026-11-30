"""Local Ollama judge. Defaults to qwen2.5:7b so the generator is not grading itself."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import OLLAMA_BASE_URL

PROMPTS = Path(__file__).resolve().parent / "prompts"
CORRECT_SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}


def model_ready(name: str, timeout: float = 2.0) -> bool:
    url = OLLAMA_BASE_URL.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
    except Exception:
        return False
    names = [m.get("name") or "" for m in payload.get("models") or []]
    return any(name in n for n in names)


def chat_json(model: str, prompt: str, seed: int = 0) -> Dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": seed, "num_ctx": 4096},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    text = ((payload.get("message") or {}).get("content") or "").strip()
    return _parse_json(text)


def _parse_json(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"_raw": text}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"_raw": text}


def _fill(name: str, **kwargs: str) -> str:
    template = (PROMPTS / name).read_text(encoding="utf-8")
    return template.format(**kwargs)


def passages_block(passages: List[Dict[str, Any]], limit: int = 5) -> str:
    blocks = []
    for passage in passages[:limit]:
        blocks.append(f"[{passage.get('rank')}] {passage.get('label')}\n{(passage.get('text') or '')[:1500]}")
    return "\n\n".join(blocks) or "(no passages)"


def judge_contains(model: str, question: str, passages: List[Dict[str, Any]], seed: int) -> Optional[bool]:
    prompt = _fill("contain_enough.txt", question=question, passages=passages_block(passages))
    parsed = chat_json(model, prompt, seed=seed)
    answer = str(parsed.get("answer") or "").strip().lower()
    if answer in {"yes", "no"}:
        return answer == "yes"
    return None


def judge_correctness(model: str, question: str, reference: str, answer: str, seed: int) -> Dict[str, Any]:
    prompt = _fill(
        "correctness.txt",
        question=question,
        reference=reference or "(no reference)",
        answer=answer or "(empty)",
    )
    parsed = chat_json(model, prompt, seed=seed)
    label = str(parsed.get("label") or "").strip().lower()
    if label not in CORRECT_SCORE:
        label = "wrong"
    return {"label": label, "score": CORRECT_SCORE[label]}


def judge_faithfulness(model: str, question: str, passages: List[Dict[str, Any]], answer: str, seed: int) -> Dict[str, Any]:
    prompt = _fill(
        "faithfulness.txt",
        question=question,
        passages=passages_block(passages),
        answer=answer or "(empty)",
    )
    parsed = chat_json(model, prompt, seed=seed)
    claims = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []
    clean = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        clean.append(
            {
                "claim": str(claim.get("claim") or ""),
                "supported": bool(claim.get("supported")),
            }
        )
    n = len(clean)
    supported = sum(1 for c in clean if c["supported"])
    return {
        "claims": clean,
        "supported_fraction": (supported / n) if n else None,
        "fully_grounded": bool(n) and supported == n,
    }


def judge_relevance(model: str, question: str, answer: str, seed: int) -> Optional[int]:
    prompt = _fill("relevance.txt", question=question, answer=answer or "(empty)")
    parsed = chat_json(model, prompt, seed=seed)
    try:
        score = int(parsed.get("score"))
    except (TypeError, ValueError):
        return None
    return max(1, min(5, score))


def abstains(answer: str) -> bool:
    """Rule match against config.ABSTAIN_PHRASES. No model call."""
    from config import ABSTAIN_PHRASES

    text = " ".join((answer or "").lower().split())
    return any(phrase in text for phrase in ABSTAIN_PHRASES)
