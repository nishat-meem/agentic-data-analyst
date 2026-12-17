"""Render the Streamlit page headlessly (AppTest) with a stubbed backend."""

from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.tools.schema_tool import get_schema
from frontend.api_client import ApiClient

APP_FILE = str(Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py")
HEALTHY = {"status": "ok", "llm": "ok", "llm_model": "llama3.2"}


def render(
    monkeypatch: pytest.MonkeyPatch,
    health: dict[str, Any] | None,
    schema: dict[str, Any] | None = None,
) -> AppTest:
    monkeypatch.setattr(ApiClient, "health", lambda self: health)
    monkeypatch.setattr(ApiClient, "schema", lambda self: schema)
    monkeypatch.setattr(ApiClient, "dashboard", lambda self, *a, **k: None)
    st.cache_data.clear()
    return AppTest.from_file(APP_FILE).run(timeout=30)


def sidebar_texts(at: AppTest) -> list[str]:
    sidebar = at.sidebar
    return [e.value for e in (*sidebar.success, *sidebar.warning, *sidebar.error)]


def test_backend_down(monkeypatch: pytest.MonkeyPatch) -> None:
    at = render(monkeypatch, None)

    assert not at.exception
    texts = sidebar_texts(at)
    assert any("Backend status: unreachable" in t for t in texts)
    assert not any("LLM status" in t for t in texts)
    assert not at.sidebar.expander  # no schema without a backend


@pytest.mark.parametrize(
    ("llm", "expected"),
    [
        ("ok", "LLM status: llama3.2"),
        ("model_missing", "ollama pull llama3.2"),
        ("unreachable", "Ollama unreachable"),
    ],
)
def test_backend_up_shows_llm_status(
    monkeypatch: pytest.MonkeyPatch, llm: str, expected: str
) -> None:
    at = render(monkeypatch, {**HEALTHY, "llm": llm})

    assert not at.exception
    texts = sidebar_texts(at)
    assert any("Backend status: online" in t for t in texts)
    assert any(expected in t for t in texts)


def test_sidebar_shows_schema_tables_and_columns(
    monkeypatch: pytest.MonkeyPatch, sample_db: Path
) -> None:
    schema = get_schema(sample_db).model_dump(mode="json")

    at = render(monkeypatch, HEALTHY, schema)

    assert not at.exception
    labels = [e.label for e in at.sidebar.expander]
    assert labels == [
        "customers · 4 rows",
        "products · 8 rows",
        "locations · 6 rows",
        "orders · 14 rows",
        "order_items · 30 rows",
    ]
    markdown = "\n".join(m.value for m in at.sidebar.markdown)
    assert "`order_id` text · :material/key: key" in markdown
    assert "`customer_id` text · → customers.customer_id" in markdown
    assert any("2016-01-15 to 2017-12-20" in c.value for c in at.sidebar.caption)
    # The chat panel tells users which period the data covers.
    assert any(c.value == "Data: orders from 2016-01-15 to 2017-12-20" for c in at.caption)


def test_sidebar_explains_missing_database(monkeypatch: pytest.MonkeyPatch) -> None:
    at = render(monkeypatch, HEALTHY, None)

    assert not at.exception
    assert any("scripts.build_database" in w.value for w in at.sidebar.warning)
