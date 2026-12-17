"""History tab (AppTest): lazy loading, the list, selecting a past question, failures."""

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from frontend.api_client import ApiClient
from frontend.components.history import STATUS_LABELS, history_frame, local_time

TABS_KEY = "main_tabs"  # = streamlit_app.TABS_KEY (importing the page would run it)
APP_FILE = str(Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py")
SQL = "SELECT ROUND(SUM(oi.profit), 2) AS total_profit FROM order_items oi"
ITEMS = [
    {
        "id": 7,
        "created_at": "2026-12-16T04:31:00+00:00",
        "question": "Top 5 customers by sales",
        "status": "error",
        "row_count": 0,
        "latency_ms": 12_400.0,
    },
    {
        "id": 6,
        "created_at": "2026-12-16T04:30:00+00:00",
        "question": "What is the total profit?",
        "status": "success",
        "row_count": 1,
        "latency_ms": 95_000.0,
    },
]
RESULT = {
    "question": "What is the total profit?",
    "status": "success",
    "answer": "Total profit was $286,397.02.",
    "sql": SQL,
    "explanation": "Sums profit over all order lines.",
    "columns": ["total_profit"],
    "rows": [[286397.02]],
    "row_count": 1,
    "truncated": False,
    "trace": [
        {"node": "generate_sql", "status": "ok", "detail": "Sums profit.", "duration_ms": 900.0}
    ],
    "chart_spec": {"type": "metric", "y": ["total_profit"], "title": "Total profit"},
    "chart": None,
    "latency_ms": 95_000.0,
}
ENTRY = {**ITEMS[1], "result": RESULT}


class Backend:
    """Stubs every ApiClient call the page makes and records the history calls."""

    def __init__(self, items: list[dict[str, Any]] | None, entry: dict[str, Any] | None) -> None:
        self.items = items
        self.entry = entry
        self.history_calls = 0
        self.entry_calls: list[int] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        backend = self

        def history(self: ApiClient, limit: int = 20) -> list[dict[str, Any]] | None:
            backend.history_calls += 1
            return backend.items

        def history_entry(self: ApiClient, entry_id: int) -> dict[str, Any] | None:
            backend.entry_calls.append(entry_id)
            return backend.entry

        monkeypatch.setattr(ApiClient, "health", lambda self: None)
        monkeypatch.setattr(ApiClient, "schema", lambda self: None)
        monkeypatch.setattr(ApiClient, "dashboard", lambda self, *a, **k: None)
        monkeypatch.setattr(ApiClient, "history", history)
        monkeypatch.setattr(ApiClient, "history_entry", history_entry)
        st.cache_data.clear()


def open_history(
    monkeypatch: pytest.MonkeyPatch,
    items: list[dict[str, Any]] | None = ITEMS,
    entry: dict[str, Any] | None = ENTRY,
) -> tuple[AppTest, Backend]:
    backend = Backend(items, entry)
    backend.install(monkeypatch)
    at = AppTest.from_file(APP_FILE).run(timeout=30)
    at.session_state[TABS_KEY] = "History"  # what clicking the tab does
    return at.run(timeout=30), backend


def select_row(at: AppTest, row: int) -> AppTest:
    """What clicking a row does (AppTest has no setter for dataframe selections)."""
    at.session_state[f"history_table_{ITEMS[0]['id']}"] = {
        "selection": {"rows": [row], "columns": [], "cells": []}
    }
    return at.run(timeout=30)


def test_history_is_only_loaded_when_its_tab_is_open(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = Backend(ITEMS, ENTRY)
    backend.install(monkeypatch)

    at = AppTest.from_file(APP_FILE).run(timeout=30)

    assert not at.exception
    assert backend.history_calls == 0  # the Overview tab is open by default


def test_history_tab_lists_recent_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    at, backend = open_history(monkeypatch)

    assert not at.exception
    assert backend.history_calls == 1
    table = at.dataframe[0].value
    assert table["Question"].tolist() == ["Top 5 customers by sales", "What is the total profit?"]
    assert table["Status"].tolist() == ["Error", "Answered"]
    assert table["Took"].tolist() == [12.4, 95.0]
    assert any("Select one to see its answer again" in c.value for c in at.caption)


def test_list_is_fetched_again_each_time_the_tab_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    at, backend = open_history(monkeypatch)
    at.session_state[TABS_KEY] = "Overview"
    at.run(timeout=30)

    at.session_state[TABS_KEY] = "History"
    at.run(timeout=30)

    assert backend.history_calls == 2


def test_selecting_a_question_shows_its_full_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    at, backend = open_history(monkeypatch)

    at = select_row(at, 1)

    assert not at.exception
    assert backend.entry_calls == [6]
    markdown = [m.value for m in at.markdown]
    assert "**What is the total profit?**" in markdown
    assert r"Total profit was \$286,397.02." in markdown
    assert any(c.value == SQL for c in at.code)
    assert (at.metric[0].label, at.metric[0].value) == ("Total profit", "286,397.02")
    assert at.status[0].label == "1 step completed · 95.0 s"


def test_entry_that_cannot_be_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = open_history(monkeypatch, entry=None)

    at = select_row(at, 0)

    assert at.warning[0].value == "This question could not be loaded."


def test_empty_history(monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = open_history(monkeypatch, items=[])

    assert at.info[0].value.startswith("No questions yet.")
    assert not at.dataframe


def test_backend_down(monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = open_history(monkeypatch, items=None)

    assert not at.exception
    assert "history is unavailable" in at.warning[-1].value


def test_local_time_converts_from_utc() -> None:
    expected = datetime.fromisoformat("2026-12-16T04:30:00+00:00").astimezone()
    assert local_time("2026-12-16T04:30:00+00:00") == expected.strftime("%Y-%m-%d %H:%M")


def test_history_frame_labels_every_status() -> None:
    items = [{**ITEMS[0], "status": status} for status in STATUS_LABELS]

    assert history_frame(items)["Status"].tolist() == [
        "Answered",
        "Asked back",
        "Declined",
        "Error",
    ]
