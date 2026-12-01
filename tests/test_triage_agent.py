"""Backend chatbot bridge (backend/triage/agent.py). No Ollama or thesis venv needed."""

import json
import os
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from triage import agent  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_retriever_state(monkeypatch):
    monkeypatch.setattr(agent, "_retriever_proc", None)
    monkeypatch.setattr(agent, "_retriever_last_try", 0.0)
    monkeypatch.setattr(agent, "_retriever_healthy", lambda: False)


def test_retriever_start_does_not_block_or_retry_every_request(monkeypatch, tmp_path):
    spawned = []

    class FakeProc:
        pid = 123

        def poll(self):
            return 1  # exited: the retriever failed to start

    def fake_popen(*args, **kwargs):
        spawned.append(args)
        return FakeProc()

    python = tmp_path / "python"
    python.write_text("")
    monkeypatch.setattr(agent, "THESIS_RAG_PYTHON", str(python))
    monkeypatch.setattr(agent, "THESIS_RAG_DIR", str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    started = time.monotonic()
    agent.ensure_retriever_server()
    agent.ensure_retriever_server()
    agent.ensure_retriever_server()
    assert time.monotonic() - started < 1.0
    assert len(spawned) == 1  # backed off after the first failed start


def test_retriever_start_skips_missing_python(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "THESIS_RAG_PYTHON", str(tmp_path / "missing" / "python"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("should not spawn"))
    agent.ensure_retriever_server()


def _ready_chat(monkeypatch, completed):
    monkeypatch.setattr(
        agent,
        "probe_ollama",
        lambda timeout=3.0: {"ok": True, "chat_model_ready": True, "embed_model_ready": True},
    )
    monkeypatch.setattr(agent, "_venv_ready", lambda: None)
    monkeypatch.setattr(agent, "ensure_retriever_server", lambda: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: completed)


def test_chat_returns_the_passage_ids_the_answer_used(monkeypatch):
    ids = [{"rank": 1, "parent_id": "p7", "child_id": "c7_2"}]
    out = json.dumps({"answer": "From section 5.1.2.", "passage_ids": ids, "error": None})
    _ready_chat(monkeypatch, subprocess.CompletedProcess([], 0, stdout=out + "\n", stderr=""))
    result = agent.run_triage_chat("What does the thesis say about Sensor DU?")
    assert result["answer"] == "From section 5.1.2."
    assert result["passage_ids"] == ids


def test_chat_failure_does_not_send_the_traceback(monkeypatch):
    stderr = 'Traceback (most recent call last):\n  File "/app/thesis_rag/rag.py"\nKeyError: secret'
    _ready_chat(monkeypatch, subprocess.CompletedProcess([], 1, stdout="", stderr=stderr))
    result = agent.run_triage_chat("hello")
    assert result["degraded_mode"] is True
    assert "Traceback" not in result["error"]
    assert "rag.py" not in result["error"]
