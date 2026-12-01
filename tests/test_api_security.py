"""The backend API is only what the Data Analysis page uses. No network needed."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import app as backend_app  # noqa: E402

LIVE_ROUTES = {"/", "/health", "/analysis-files", "/dataaaa-analysis"}

REMOVED = [
    ("get", "/piers"), ("get", "/verify-data"), ("post", "/contact"),
    ("get", "/plot-data"), ("get", "/predict"), ("get", "/detect-anomalies"),
    ("get", "/mom"), ("get", "/export-filtered-data"),
    ("post", "/upload"), ("post", "/insert-direct"), ("post", "/columns"), ("get", "/export-data"),
    ("get", "/b27-regime-sensors"), ("get", "/b27-regime-adaptation"),
    ("post", "/b27-regime-adaptation/start"), ("get", "/b27-regime-rolling"),
    ("post", "/b27-regime-rolling/start"),
    ("get", "/chatbot/health"), ("get", "/chatbot/documents"), ("post", "/chatbot/seed"),
    ("post", "/chatbot/upload"), ("post", "/chatbot/chat"), ("post", "/chatbot/agent"),
]


@pytest.fixture
def client():
    return backend_app.app.test_client()


def test_only_the_data_analysis_routes_exist():
    rules = {r.rule for r in backend_app.app.url_map.iter_rules() if r.endpoint != "static"}
    assert rules == LIVE_ROUTES


@pytest.mark.parametrize("method, path", REMOVED)
def test_removed_endpoints_are_gone(client, method, path):
    assert getattr(client, method)(path).status_code == 404


def test_health_and_file_list(client):
    assert client.get("/health").get_json()["status"] == "ok"
    files = client.get("/analysis-files").get_json()
    assert files["files"], "data/ should register at least one dataset"
    assert files["default"] == files["files"][0]["id"]


@pytest.mark.parametrize(
    "query, message",
    [
        ("sequence_length=500", "sequence_length must be from 3 to 96"),
        ("sequence_length=2", "sequence_length must be from 3 to 96"),
        ("sequence_length=10&bottleneck_dim=999", "bottleneck_dim must be from 2 to 64"),
        ("sequence_length=10&num_layers=50", "num_layers must be from 2 to 6"),
    ],
)
def test_analysis_rejects_oversized_models(client, query, message):
    default = client.get("/analysis-files").get_json()["default"]
    response = client.get(f"/dataaaa-analysis?source={default}&sensor=1&{query}")
    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_analysis_is_busy_while_another_model_trains(client, monkeypatch):
    monkeypatch.setattr(backend_app, "_TRAINING_WAIT_S", 0.05)
    assert backend_app._TRAINING_SLOTS.acquire(timeout=1)
    try:
        response = client.get("/dataaaa-analysis?sequence_length=5")
    finally:
        backend_app._TRAINING_SLOTS.release()
    assert response.status_code == 503


def test_server_errors_do_not_leak_details(client, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("cannot read /app/data/secret_file.csv")

    monkeypatch.setattr(backend_app, "load_analysis_dataframe", boom)
    response = client.get("/dataaaa-analysis?source=b27&sensor=1")
    assert response.status_code == 500
    body = response.get_data(as_text=True)
    assert "secret_file" not in body
    assert "/app/data" not in body
