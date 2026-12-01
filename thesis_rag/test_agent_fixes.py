"""Checks for the chatbot and risk-model fixes.

Run from thesis_rag/ with the chatbot venv:
    .venv/bin/python test_agent_fixes.py
Also collected by pytest if it is installed. No Ollama or retriever needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import risk_model  # noqa: E402
from agent import graph as react_graph  # noqa: E402
from agent import tools as agent_tools  # noqa: E402


def test_call_tool_turns_any_exception_into_an_error():
    def boom(**_kwargs):
        raise KeyError("missing column")

    original = agent_tools.TOOL_FNS["list_sensors"]
    agent_tools.TOOL_FNS["list_sensors"] = boom
    try:
        result = agent_tools.call_tool("list_sensors", {})
    finally:
        agent_tools.TOOL_FNS["list_sensors"] = original
    assert "error" in result
    assert "list_sensors failed" in result["error"]


def test_call_tool_still_reports_bad_arguments():
    result = agent_tools.call_tool("get_readings", {"nope": 1})
    assert result["error"].startswith("invalid arguments")


def _run_with_fake_model(replies):
    """Run the ReAct graph with a scripted model and a no-op log."""
    calls = iter(replies)

    def fake_ollama(_messages):
        reply = next(calls)
        if isinstance(reply, Exception):
            raise reply
        return {"message": reply}

    original_ollama, original_log = react_graph._ollama, react_graph._log
    react_graph._ollama = fake_ollama
    react_graph._log = lambda _result: None
    react_graph._GRAPH = None
    try:
        return react_graph.run_react("Is Strain(5) anomalous?")
    finally:
        react_graph._ollama, react_graph._log = original_ollama, original_log
        react_graph._GRAPH = None


def test_agent_says_when_it_hits_the_step_limit():
    tool_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "list_sensors", "arguments": {}}}],
    }
    result = _run_with_fake_model([tool_call] * react_graph.AGENT_MAX_STEPS)
    assert result["hit_max_steps"] is True
    assert "stopped after" in result["answer"]
    assert result["steps"] == react_graph.AGENT_MAX_STEPS


def test_agent_reports_a_model_failure_instead_of_crashing():
    result = _run_with_fake_model([RuntimeError("connection refused")])
    assert result["answer"] == ""
    assert "model call failed" in result["error"]


def test_agent_returns_the_model_answer():
    result = _run_with_fake_model([{"role": "assistant", "content": "Strain(5) is flagged."}])
    assert result["answer"] == "Strain(5) is flagged."
    assert result["error"] is None
    assert result["hit_max_steps"] is False


def test_risk_features_do_not_use_the_label_columns():
    row = {
        "sensor": "Strain(1)",
        "variant": "lstm_new_threshold",
        "recall": "0.5",
        "mse_during_construction": "0.002",
        "mse_outside_construction": "0.001",
        "scored_windows": "4000",
        "anomaly_rate": "0.01",
        "unexplained_rate": "0.1",
        "anomaly_count": "40",
    }
    changed = dict(row, anomaly_rate="0.9", unexplained_rate="0.9", anomaly_count="3600")
    assert risk_model.rubric_level(row) != risk_model.rubric_level(changed)
    assert risk_model.features(row) == risk_model.features(changed)


def test_scoring_does_not_write_a_model_file():
    if not risk_model.load_rows():
        return  # results/ not present on this machine
    existed = risk_model.MODEL_PATH.exists()
    risk_model.score_sensor("Strain(5)")
    assert risk_model.MODEL_PATH.exists() == existed


def _main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    _main()
