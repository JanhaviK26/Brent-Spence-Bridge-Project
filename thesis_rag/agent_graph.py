"""LangGraph ReAct loop: plan → act → observe, then a grounded answer.

Routing is deterministic (see tools_runtime.route_tools) so the three intents
stay stable on a small local model. The loop itself is LangGraph. When
use_llm is set, llama3.2 writes the thesis-passage sentence; anomaly and risk
sentences stay numeric so the model cannot change a level.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from config import LLM_MODEL, OLLAMA_BASE_URL
from tools_runtime import ANOMALY, RAG, RISK, TOOLS, route_tools


class AgentState(TypedDict, total=False):
    question: str
    pending: List[str]
    observations: List[Dict[str, Any]]
    trace: List[str]
    current_tool: str
    answer: str
    use_llm: bool


def _done(state: AgentState) -> set:
    return {obs.get("tool") for obs in state.get("observations") or []}


def plan_node(state: AgentState) -> Dict[str, Any]:
    pending = [name for name in route_tools(state.get("question") or "") if name not in _done(state)]
    trace = list(state.get("trace") or [])
    trace.append("plan:" + (",".join(pending) if pending else "finish"))
    return {"pending": pending, "trace": trace}


def act_node(state: AgentState) -> Dict[str, Any]:
    tool = (state.get("pending") or [""])[0]
    trace = list(state.get("trace") or [])
    trace.append(f"act:{tool}")
    return {"current_tool": tool, "trace": trace}


def observe_node(state: AgentState) -> Dict[str, Any]:
    tool = state.get("current_tool") or ""
    try:
        obs = TOOLS[tool](state.get("question") or "")
    except Exception as exc:
        obs = {"tool": tool, "error": str(exc)}
    obs["tool"] = tool
    observations = list(state.get("observations") or []) + [obs]
    trace = list(state.get("trace") or [])
    trace.append(f"observe:{tool}")
    return {"observations": observations, "trace": trace}


def _next(state: AgentState) -> str:
    pending = [name for name in route_tools(state.get("question") or "") if name not in _done(state)]
    if pending and len(state.get("observations") or []) < 4:
        return "act"
    return "synthesize"


def _anomaly_sentence(obs: Dict[str, Any]) -> str:
    if obs.get("error") and obs.get("anomalous") is None:
        return f"Anomaly detector: {obs['error']}"
    sensor = obs.get("sensor")
    rate = float(obs.get("anomaly_rate") or 0.0)
    count = int(obs.get("anomaly_count") or 0)
    scored = int(obs.get("scored_windows") or 0)
    variant = obs.get("variant")
    if obs.get("anomalous"):
        head = f"{sensor} is anomalous"
    else:
        head = f"{sensor} is not above the anomaly cutoff"
    return (
        f"{head} under {variant}: anomaly rate {rate:.3f} "
        f"({count} of {scored} scored windows). "
        f"Cutoff is rate {obs.get('cutoff', {}).get('anomaly_rate', 0.02)} "
        f"or count {obs.get('cutoff', {}).get('anomaly_count', 30)}. "
        f"Source: {obs.get('source')}."
    )


def _risk_sentence(obs: Dict[str, Any]) -> str:
    if obs.get("error"):
        return f"Risk scorer: {obs['error']}"
    if obs.get("ranking") and not obs.get("sensor"):
        bits = ", ".join(
            f"{row['sensor']} {row['risk_level']}" for row in obs["ranking"]
        )
        return (
            "No channel was named. Highest XGBoost risk levels "
            f"(leave-one-sensor-out, {PREFERRED_NOTE()}): {bits}."
        )
    probs = obs.get("probabilities") or {}
    pretty = ", ".join(f"{name} {float(probs.get(name) or 0):.2f}" for name in ("low", "medium", "high"))
    return (
        f"Risk level for {obs.get('sensor')} is {obs.get('risk_level')} "
        f"(XGBoost probabilities {pretty}). "
        f"Fit on the other sensors ({obs.get('n_train_rows')} rows, variant {obs.get('variant')}). "
        f"Rubric label on this row is {obs.get('rubric_level')}."
    )


def PREFERRED_NOTE() -> str:
    return "lstm_new_threshold"


def _excerpt(obs: Dict[str, Any]) -> str:
    passages = obs.get("passages") or []
    if not passages:
        return obs.get("error") or "No matching thesis passage."
    blocks = []
    for passage in passages[:3]:
        label = passage.get("label") or "passage"
        text = (passage.get("text") or "").strip()
        blocks.append(f"{label}\n{text}")
    return "\n\n".join(blocks)


def _llm_passage(question: str, obs: Dict[str, Any]) -> str:
    notes = _excerpt(obs)
    prompt = (
        "Answer the question in one short paragraph using only the notes. "
        "If the notes do not contain the answer, say you don't know. "
        "Do not invent numbers.\n\n"
        f"Notes:\n{notes[:4000]}\n\nQuestion: {question}\n\nAnswer:"
    )
    body = json.dumps(
        {
            "model": LLM_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.1, "num_ctx": 4096},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return ((payload.get("message") or {}).get("content") or "").strip()


def synthesize_node(state: AgentState) -> Dict[str, Any]:
    sentences: List[str] = []
    rag_obs = None
    for obs in state.get("observations") or []:
        tool = obs.get("tool")
        if tool == ANOMALY:
            sentences.append(_anomaly_sentence(obs))
        elif tool == RISK:
            sentences.append(_risk_sentence(obs))
        elif tool == RAG:
            rag_obs = obs
    if rag_obs is not None:
        text = ""
        if state.get("use_llm"):
            try:
                text = _llm_passage(state.get("question") or "", rag_obs)
            except Exception as exc:
                text = f"(local model unavailable: {exc})\n\n{_excerpt(rag_obs)}"
        if not text:
            text = _excerpt(rag_obs)
        sentences.append(text)
    answer = "\n\n".join(s for s in sentences if s).strip() or "I don't know."
    return {"answer": answer}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("act", act_node)
    graph.add_node("observe", observe_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", _next, {"act": "act", "synthesize": "synthesize"})
    graph.add_edge("act", "observe")
    graph.add_edge("observe", "plan")
    graph.add_edge("synthesize", END)
    return graph.compile()


_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def run_agent(question: str, use_llm: bool = False) -> Dict[str, Any]:
    state = get_graph().invoke(
        {
            "question": (question or "").strip(),
            "observations": [],
            "trace": [],
            "pending": [],
            "use_llm": use_llm,
        }
    )
    observations = state.get("observations") or []
    return {
        "answer": state.get("answer") or "",
        "trace": state.get("trace") or [],
        "tools": [obs.get("tool") for obs in observations],
        "observations": observations,
    }
