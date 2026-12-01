"""LangGraph ReAct loop. The model calls tools until it answers or MAX_STEPS."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from config import AGENT_MAX_STEPS, AGENT_MODEL, AGENT_TEMPERATURE, OLLAMA_BASE_URL

from agent.tools import call_tool, result_size, tool_specs

SYSTEM_PROMPT = """You answer questions about a bridge-monitoring thesis and its saved detector outputs.
Use a tool for any sensor, date, or anomaly fact. Use search_thesis for methodology and for what the thesis says.
Never invent numbers. Cite event ids, dates, or passage ids that the tools returned.
If the tools return nothing relevant, say "I don't know".
Construction events are approximate: they were read from a chart, not an official schedule. Say so when you mention them.
You do not run the detector. You only read saved outputs.
Answer with file channel names such as Strain(5). Thesis position labels T, W, DL, and DU are not confirmed against file columns.
Mention a thesis sensor name only for the fault sensor: the 5.1.2 heading calls it Sensor DU, the paragraph calls it Sensor BU, and the Grant file channel is Strain(5).
"""


class AgentState(TypedDict, total=False):
    messages: List[Dict[str, Any]]
    steps: int
    trace: List[Dict[str, Any]]
    answer: str
    hit_max_steps: bool
    error: str


# run_log.jsonl is renamed to run_log.jsonl.1 past this size.
_RUN_LOG_MAX_BYTES = 20 * 1024 * 1024


def _ollama(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    body = json.dumps(
        {
            "model": AGENT_MODEL,
            "stream": False,
            "messages": messages,
            "tools": tool_specs(),
            "options": {"temperature": AGENT_TEMPERATURE},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_BASE_URL.rstrip("/") + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def _tool_calls(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    calls = message.get("tool_calls") or []
    parsed = []
    for call in calls:
        function = call.get("function") or call
        name = function.get("name") or call.get("name")
        arguments = function.get("arguments") if "arguments" in function else call.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": arguments}
        if not isinstance(arguments, dict):
            arguments = {}
        parsed.append({"name": name, "arguments": arguments, "id": call.get("id")})
    return [item for item in parsed if item.get("name")]


def agent_node(state: AgentState) -> Dict[str, Any]:
    started = time.perf_counter()
    steps = int(state.get("steps") or 0) + 1
    trace = list(state.get("trace") or [])
    try:
        payload = _ollama(state.get("messages") or [])
    except Exception as exc:  # Ollama down, model missing, timeout
        trace.append({"step": steps, "kind": "model", "error": str(exc)})
        return {"steps": steps, "trace": trace, "error": f"model call failed: {exc}"}
    message = payload.get("message") or {}
    latency = time.perf_counter() - started
    trace.append(
        {
            "step": steps,
            "kind": "model",
            "tool_calls": [call["name"] for call in _tool_calls(message)],
            "latency_s": round(latency, 4),
        }
    )
    messages = list(state.get("messages") or [])
    messages.append(message)
    return {"messages": messages, "steps": steps, "trace": trace}


def tool_node(state: AgentState) -> Dict[str, Any]:
    message = (state.get("messages") or [])[-1]
    calls = _tool_calls(message)
    messages = list(state.get("messages") or [])
    trace = list(state.get("trace") or [])
    steps = int(state.get("steps") or 0)
    for call in calls:
        started = time.perf_counter()
        result = call_tool(call["name"], call["arguments"])
        latency = time.perf_counter() - started
        body = json.dumps(result, default=str)
        trace.append(
            {
                "step": steps,
                "kind": "tool",
                "tool": call["name"],
                "arguments": call["arguments"],
                "result": result,
                "result_bytes": result_size(result),
                "latency_s": round(latency, 4),
                "error": result.get("error") if isinstance(result, dict) else None,
            }
        )
        tool_message: Dict[str, Any] = {"role": "tool", "name": call["name"], "content": body}
        if call.get("id"):
            tool_message["tool_call_id"] = call["id"]
        messages.append(tool_message)
    return {"messages": messages, "trace": trace}


def _route(state: AgentState) -> str:
    if state.get("error"):
        return "finish"
    if int(state.get("steps") or 0) >= AGENT_MAX_STEPS:
        return "finish"
    message = (state.get("messages") or [])[-1]
    if _tool_calls(message):
        return "tools"
    return "finish"


def finish_node(state: AgentState) -> Dict[str, Any]:
    if state.get("error"):
        return {"answer": "", "hit_max_steps": False}
    message = (state.get("messages") or [])[-1]
    answer = (message.get("content") or "").strip()
    hit = int(state.get("steps") or 0) >= AGENT_MAX_STEPS and bool(_tool_calls(message))
    if hit:
        answer = (
            f"I stopped after {AGENT_MAX_STEPS} steps without reaching an answer. "
            "Try a narrower question, for example one sensor and one date range."
        )
    elif not answer:
        answer = "I don't know."
    return {"answer": answer, "hit_max_steps": hit}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("finish", finish_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _route, {"tools": "tools", "finish": "finish"})
    graph.add_edge("tools", "agent")
    graph.add_edge("finish", END)
    return graph.compile()


_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def run_react(question: str) -> Dict[str, Any]:
    """One question. Logs the trace next to the answer."""
    started = time.perf_counter()
    state = get_graph().invoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (question or "").strip()},
            ],
            "steps": 0,
            "trace": [],
            "answer": "",
            "hit_max_steps": False,
        }
    )
    total = time.perf_counter() - started
    trace = state.get("trace") or []
    error = state.get("error")
    result = {
        "question": question,
        "answer": "" if error else (state.get("answer") or "I don't know."),
        "error": error,
        "trace": trace,
        "steps": state.get("steps") or 0,
        "hit_max_steps": bool(state.get("hit_max_steps")),
        "latency_s": round(total, 4),
        "model": AGENT_MODEL,
    }
    _log(result)
    return result


def _log(result: Dict[str, Any]) -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parent / "run_log.jsonl"
    try:
        if path.stat().st_size > _RUN_LOG_MAX_BYTES:
            path.replace(path.with_name(path.name + ".1"))
    except FileNotFoundError:
        pass
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, default=str) + "\n")
