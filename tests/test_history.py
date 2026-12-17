"""Query history: the app.db store, and saving/listing through the API (temp app.db)."""

import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.history import QueryHistory
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.models import AnalystResult, ChartSpec, TraceEvent

TRACE = [
    TraceEvent(node="generate_sql", status="ok", detail="Sums profit.", duration_ms=900.0),
    TraceEvent(node="execute_sql", status="ok", detail="1 row in 3 ms", duration_ms=3.0),
]


def result(question: str = "What is the total profit?", **changes: object) -> AnalystResult:
    base = AnalystResult(
        question=question,
        status="success",
        answer="Total profit was $286,397.02.",
        sql="SELECT ROUND(SUM(oi.profit), 2) AS total_profit FROM order_items oi",
        columns=["total_profit"],
        rows=[[286397.02]],
        row_count=1,
        trace=TRACE,
        intent="data_question",
        chart_spec=ChartSpec(type="metric", y=["total_profit"], title="Total profit"),
        latency_ms=95_000.0,
    )
    return base.model_copy(update=changes)


@pytest.fixture
def history(tmp_path: Path) -> QueryHistory:
    return QueryHistory(tmp_path / "history" / "app.db")


# --- Store ---


def test_table_is_created_on_first_use(history: QueryHistory) -> None:
    assert not history.db_path.exists()

    assert history.list_recent(10) == []

    assert history.db_path.is_file()  # parent folder created too


def test_init_is_idempotent(history: QueryHistory) -> None:
    history.init()
    history.add(result())
    history.init()

    assert len(history.list_recent(10)) == 1


def test_add_then_list_newest_first(history: QueryHistory) -> None:
    first = history.add(result("Q one"))
    second = history.add(result("Q two", status="error", row_count=0, latency_ms=10.0))

    items = history.list_recent(10)

    assert second > first
    assert [(i.id, i.question, i.status) for i in items] == [
        (second, "Q two", "error"),
        (first, "Q one", "success"),
    ]
    assert (items[1].row_count, items[1].latency_ms) == (1, 95_000.0)


def test_list_respects_the_limit(history: QueryHistory) -> None:
    for n in range(5):
        history.add(result(f"Question {n}"))

    assert [i.question for i in history.list_recent(2)] == ["Question 4", "Question 3"]


def test_get_returns_the_full_reply(history: QueryHistory) -> None:
    original = result(chart={"data": [{"type": "bar", "x": ["A"], "y": [1.5]}], "layout": {}})
    entry_id = history.add(original)

    entry = history.get(entry_id)

    assert entry is not None
    assert entry.result == original  # SQL, rows, trace, chart: everything comes back
    assert entry.question == original.question


def test_get_unknown_id(history: QueryHistory) -> None:
    assert history.get(42) is None


def test_times_are_stored_in_utc(history: QueryHistory) -> None:
    local = datetime(2026, 12, 16, 10, 30, tzinfo=timezone(timedelta(hours=6)))
    history.add(result(), created_at=local)

    (item,) = history.list_recent(1)

    assert item.created_at == datetime(2026, 12, 16, 4, 30, tzinfo=UTC)
    with sqlite3.connect(history.db_path) as conn:
        assert conn.execute("SELECT created_at FROM query_history").fetchone() == (
            "2026-12-16T04:30:00+00:00",
        )


def test_entries_survive_a_new_store_on_the_same_file(history: QueryHistory) -> None:
    """What a uvicorn restart does: a fresh object, the same file."""
    history.add(result("Before the restart"))

    assert [i.question for i in QueryHistory(history.db_path).list_recent(5)] == [
        "Before the restart"
    ]


# --- API ---


class StubAgent:
    def run(self, question: str) -> AnalystResult:
        return result(question)


class BrokenHistory(QueryHistory):
    def add(self, *_: object, **__: object) -> int:
        raise sqlite3.OperationalError("disk I/O error")

    def list_recent(self, limit: int) -> list:  # type: ignore[override]
        raise sqlite3.OperationalError("disk I/O error")

    def get(self, entry_id: int) -> None:
        raise sqlite3.OperationalError("disk I/O error")


def make_client(history: QueryHistory) -> TestClient:
    return TestClient(create_app(llm=FakeLLM(), agent=StubAgent(), history=history))


def test_every_answer_is_saved_and_listed(history: QueryHistory) -> None:
    client = make_client(history)
    client.post("/analyst/query", json={"question": "What is the total profit?"})
    client.post("/analyst/query", json={"question": "Top 5 customers by sales"})

    response = client.get("/analyst/history")

    assert response.status_code == 200
    items = response.json()
    assert [i["question"] for i in items] == [
        "Top 5 customers by sales",
        "What is the total profit?",
    ]
    assert set(items[0]) == {"id", "created_at", "question", "status", "row_count", "latency_ms"}


def test_entry_has_the_full_reply(history: QueryHistory) -> None:
    client = make_client(history)
    asked = client.post("/analyst/query", json={"question": "What is the total profit?"}).json()
    (item,) = client.get("/analyst/history").json()

    entry = client.get(f"/analyst/history/{item['id']}").json()

    assert entry["result"] == asked
    assert entry["result"]["trace"][0]["node"] == "generate_sql"


def test_history_survives_an_app_restart(history: QueryHistory) -> None:
    make_client(history).post("/analyst/query", json={"question": "What is the total profit?"})

    restarted = make_client(QueryHistory(history.db_path))

    assert [i["question"] for i in restarted.get("/analyst/history").json()] == [
        "What is the total profit?"
    ]


def test_limit_parameter(history: QueryHistory) -> None:
    for n in range(3):
        history.add(result(f"Question {n}"))
    client = make_client(history)

    assert len(client.get("/analyst/history", params={"limit": 2}).json()) == 2
    assert client.get("/analyst/history", params={"limit": 0}).status_code == 422
    assert client.get("/analyst/history", params={"limit": 101}).status_code == 422


def test_unknown_entry_is_404(history: QueryHistory) -> None:
    response = make_client(history).get("/analyst/history/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "No history entry 999."


def test_save_failure_still_returns_the_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    client = make_client(BrokenHistory(tmp_path / "app.db"))

    response = client.post("/analyst/query", json={"question": "What is the total profit?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Total profit was $286,397.02."
    assert "Could not save the question to the history" in caplog.text


def test_unreadable_history_is_503(tmp_path: Path) -> None:
    client = make_client(BrokenHistory(tmp_path / "app.db"))

    assert client.get("/analyst/history").status_code == 503
    assert client.get("/analyst/history/1").status_code == 503


def test_startup_creates_the_table(history: QueryHistory) -> None:
    with make_client(history):  # entering the client runs the app's startup
        assert history.db_path.is_file()
    with sqlite3.connect(history.db_path) as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    assert ("query_history",) in tables


def test_history_is_never_the_sales_database(sample_db: Path) -> None:
    with pytest.raises(ValueError, match="must not be written to the sales database"):
        create_app(llm=FakeLLM(), sales_db_path=sample_db, history=QueryHistory(sample_db))


def test_default_history_lives_in_the_settings_path(temp_app_db: Path) -> None:
    """The conftest fixture points APP_DB_PATH at a temp file for every test."""
    app = create_app(llm=FakeLLM(), agent=StubAgent())

    assert app.state.history.db_path == temp_app_db == get_settings().app_db_path
