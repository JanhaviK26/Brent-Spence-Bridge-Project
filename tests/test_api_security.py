"""Security fixes in backend/app.py and backend/utils/db.py. No MySQL needed."""

import os
import sys

import pytest

BACKEND = os.path.join(os.path.dirname(__file__), "..", "backend")
sys.path.insert(0, BACKEND)
# Importing app.py tries to start the thesis retriever; point it at nothing.
os.environ.setdefault("THESIS_RAG_PYTHON", os.path.join(BACKEND, "no-such-python"))

import app as backend_app  # noqa: E402
from utils import db as db_utils  # noqa: E402

INJECTION = "1_status_data UNION SELECT user, authentication_string FROM mysql.user -- "


class FakeCursor:
    def __init__(self, queries, fail_with=None):
        self.queries = queries
        self.fail_with = fail_with

    def execute(self, sql, params=None):
        if self.fail_with:
            raise self.fail_with
        self.queries.append(sql)

    def fetchall(self):
        return []

    def close(self):
        pass


class FakeConnection:
    def __init__(self, queries, fail_with=None):
        self.queries = queries
        self.fail_with = fail_with

    def cursor(self, dictionary=False):
        return FakeCursor(self.queries, self.fail_with)

    def close(self):
        pass


@pytest.fixture
def client():
    return backend_app.app.test_client()


@pytest.fixture
def queries(monkeypatch):
    seen = []
    monkeypatch.setattr(backend_app, "get_db_connection", lambda: FakeConnection(seen))
    return seen


@pytest.mark.parametrize("pier", [INJECTION, "1;DROP TABLE x", "-1", "0", "1.5", "abc", "1000"])
def test_export_filtered_data_rejects_non_integer_pier(client, queries, pier):
    response = client.get("/export-filtered-data", query_string={"pier": pier})
    assert response.status_code == 400
    assert "pier must be" in response.get_json()["error"]
    assert queries == []


@pytest.mark.parametrize("pier", [INJECTION, "abc", "0"])
def test_plot_data_rejects_non_integer_pier(client, queries, pier):
    response = client.get("/plot-data", query_string={"pier": pier})
    assert response.status_code == 400
    assert queries == []


def test_export_filtered_data_uses_the_integer_pier_table(client, queries):
    response = client.get("/export-filtered-data", query_string={"pier": "4", "plotType": "status"})
    assert response.status_code == 400  # fake DB has no rows
    assert any("pier4_status_data" in sql for sql in queries)


@pytest.mark.parametrize(
    "method, path",
    [("post", "/upload"), ("post", "/insert-direct"), ("post", "/columns"), ("get", "/export-data")],
)
def test_removed_endpoints_are_gone(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 404


def test_server_errors_do_not_leak_details(client, monkeypatch):
    secret = RuntimeError("Table 'brent_db1.secret_table' doesn't exist at /app/backend")
    monkeypatch.setattr(backend_app, "get_db_connection", lambda: FakeConnection([], fail_with=secret))
    response = client.get("/export-filtered-data", query_string={"pier": "1"})
    assert response.status_code == 500
    body = response.get_data(as_text=True)
    assert "secret_table" not in body
    assert "/app/backend" not in body


def test_db_connects_as_app_user_when_configured(monkeypatch):
    seen = {}
    monkeypatch.setenv("DB_USER", "brent_app")
    monkeypatch.setenv("DB_PASSWORD", "app-pass")
    monkeypatch.setenv("MYSQL_ROOT_PASSWORD", "root-pass")
    monkeypatch.setattr(db_utils.mysql.connector, "connect", lambda **kwargs: seen.update(kwargs))
    db_utils.get_db_connection()
    assert seen["user"] == "brent_app"
    assert seen["password"] == "app-pass"
    assert seen["database"] == "brent_db1"
