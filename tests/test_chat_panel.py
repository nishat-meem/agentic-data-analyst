"""AI Assistant panel (AppTest): asking, rendering the reply, errors, history, examples."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.tools.visualization_tool import build_figure, choose_chart
from frontend.api_client import ApiClient, ApiError
from frontend.components.charts import BACKGROUND, SERIES_COLORS
from frontend.components.chat_panel import (
    CHART_HEIGHT,
    EXAMPLE_QUESTIONS,
    MESSAGES_KEY,
    STEP_NAMES,
    chart_figure,
    data_range_note,
    duration_text,
    escape_markdown,
    facts_markdown,
    format_value,
    step_labels,
    trace_label,
    truncation_note,
)

APP_FILE = str(Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py")
SQL = "SELECT ROUND(SUM(oi.profit), 2) AS total_profit FROM order_items oi"
TRACE = [
    {"node": node, "status": "ok", "detail": f"{node} done", "duration_ms": 10.0}
    for node in ["load_schema", "generate_sql", "validate_sql", "execute_sql", "generate_answer"]
]
SUCCESS = {
    "question": "What is the total profit?",
    "status": "success",
    "answer": "Total profit was $286,397.02 and revenue $2,297,200.86.",
    "sql": SQL,
    "explanation": "Sums profit over all order lines.",
    "columns": ["total_profit"],
    "rows": [[286397.02]],
    "row_count": 1,
    "truncated": False,
    "trace": TRACE,
    "latency_ms": 23456.0,
    "error": None,
}
REGION_ROWS = [["West", 2410.0], ["Central", 950.0], ["South", 645.0], ["East", 630.0]]
REGION_FRAME = pd.DataFrame(REGION_ROWS, columns=["region", "sales"])


def chart_reply(hint: str = "auto") -> dict[str, Any]:
    """A reply carrying a chart exactly as the backend builds it."""
    spec = choose_chart(REGION_FRAME, hint)  # type: ignore[arg-type]
    return {
        **SUCCESS,
        "answer": "West leads with $2,410.00.",
        "columns": ["region", "sales"],
        "rows": REGION_ROWS,
        "row_count": 4,
        "chart_spec": spec.model_dump(),
        "chart": build_figure(REGION_FRAME, spec),
    }


FAILED = {
    **SUCCESS,
    "status": "error",
    "answer": "Sorry, I couldn't answer this question. The generated SQL wasn't valid.",
    "columns": [],
    "rows": [],
    "row_count": 0,
    "trace": [*TRACE[:3], {**TRACE[2], "status": "error", "node": "respond_error"}],
}


def make_app(monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any] | Exception) -> list[str]:
    """Stub every API call the page makes; returns the list of questions asked."""
    asked: list[str] = []

    def ask(self: ApiClient, question: str) -> dict[str, Any]:
        asked.append(question)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(ApiClient, "health", lambda self: None)
    monkeypatch.setattr(ApiClient, "dashboard", lambda self, *a, **k: None)
    monkeypatch.setattr(ApiClient, "ask", ask)
    st.cache_data.clear()
    return asked


def panel(at: AppTest) -> Any:
    """The AI Assistant panel only (the stubbed dashboard shows its own error)."""
    return at.get_by_key("ai_panel")


def ask_question(at: AppTest, question: str) -> AppTest:
    at.chat_input(key="chat_input").set_value(question)
    return at.run(timeout=30)


def test_empty_panel_shows_examples_and_input(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, SUCCESS)

    at = AppTest.from_file(APP_FILE).run(timeout=30)

    assert not at.exception
    assert any("AI Assistant" in s.value for s in at.subheader)
    assert [b.label for b in at.button if b.key and b.key.startswith("example_")] == (
        EXAMPLE_QUESTIONS
    )
    assert at.chat_input(key="chat_input") is not None


def test_question_shows_answer_trace_sql_and_table(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = make_app(monkeypatch, SUCCESS)
    at = AppTest.from_file(APP_FILE).run(timeout=30)

    at = ask_question(at, "What is the total profit?")

    assert not at.exception
    assert asked == ["What is the total profit?"]
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    markdown = [m.value for m in at.markdown]
    assert "What is the total profit?" in markdown
    assert r"Total profit was \$286,397.02 and revenue \$2,297,200.86." in markdown
    assert any(c.value == SQL for c in at.code)
    assert at.dataframe[0].value["total_profit"].tolist() == [286397.02]
    assert at.status[0].label == "5 steps completed · 23.5 s"
    assert at.status[0].state == "complete"
    assert not [b for b in at.button if b.key and b.key.startswith("example_")]


def test_history_survives_reruns(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = make_app(monkeypatch, SUCCESS)
    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "What is the total profit?")

    at.run(timeout=30)  # e.g. a dashboard filter changed

    assert asked == ["What is the total profit?"]  # not asked again
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert at.status[0].label == "5 steps completed · 23.5 s"


def test_agent_error_reply_is_shown_with_an_error_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, FAILED)

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Drop the orders table")

    assert not at.exception
    assert at.status[0].state == "error"
    assert "run, then stopped" in at.status[0].label
    assert "couldn't answer" in panel(at).error[0].value  # a red error box, not plain text
    assert any("Try rephrasing" in c.value for c in at.caption)
    assert "Last SQL tried" in [e.label for e in at.expander]
    assert not at.dataframe


@pytest.mark.parametrize(
    ("status", "answer"),
    [
        ("needs_clarification", "Do you mean revenue or profit?"),
        ("unsupported", "I can only answer questions about the store's sales data."),
    ],
)
def test_clarification_and_decline_are_not_shown_as_errors(
    monkeypatch: pytest.MonkeyPatch, status: str, answer: str
) -> None:
    reply = {
        **FAILED,
        "status": status,
        "answer": answer,
        "sql": None,
        "trace": [{**TRACE[0], "node": "classify_intent"}],
    }
    make_app(monkeypatch, reply)

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "How are we doing?")

    assert at.status[0].state == "complete"
    assert at.status[0].label == "1 step completed · 23.5 s"
    assert answer in panel(at).info[0].value  # a calm info box: not an error
    assert not panel(at).error
    assert not at.dataframe


def test_backend_down_shows_a_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, ApiError("The backend is not reachable at http://localhost:8000."))

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "What is the total profit?")

    assert not at.exception
    assert any("backend is not reachable" in e.value for e in panel(at).error)
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    at.run(timeout=30)
    assert any("backend is not reachable" in e.value for e in panel(at).error)  # kept


def test_example_button_asks_that_question(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = make_app(monkeypatch, SUCCESS)
    at = AppTest.from_file(APP_FILE).run(timeout=30)

    at.button(key="example_1").click().run(timeout=30)

    assert asked == [EXAMPLE_QUESTIONS[1]]
    assert [m.name for m in at.chat_message] == ["user", "assistant"]


def test_escape_markdown_and_trace_label() -> None:
    assert escape_markdown("$5 and $6") == r"\$5 and \$6"
    assert trace_label({"trace": TRACE[:1], "latency_ms": 900, "status": "success"}) == (
        "1 step completed · 900 ms"
    )


def test_analysis_facts_are_shown_as_bullets(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = ["West: 187,480.18 → 250,128.37 (+62,648.19, +33.4%).", "In total: +20.4%."]
    make_app(monkeypatch, {**SUCCESS, "analysis": {"name": "biggest_change", "text_facts": facts}})

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Compare regions")

    assert any(c.value == "Key facts" for c in at.caption)
    assert any(m.value == facts_markdown({"analysis": {"text_facts": facts}}) for m in at.markdown)


def test_facts_markdown() -> None:
    assert facts_markdown({"analysis": None}) is None
    assert facts_markdown({}) is None
    assert facts_markdown({"analysis": {"text_facts": ["Total $5."]}}) == r"- Total \$5."


# --- Charts ---


def plotly_specs(at: AppTest) -> list[dict[str, Any]]:
    return [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]


def test_chart_is_shown_in_the_dashboard_colors(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, chart_reply())

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Sales by region")

    assert not at.exception
    (spec,) = plotly_specs(at)
    (bar,) = spec["data"]
    assert bar["type"] == "bar" and bar["marker"]["color"] == SERIES_COLORS[0]  # sales = blue
    assert spec["layout"]["height"] == CHART_HEIGHT
    assert any(c.value == "Sales by region" for c in at.caption)
    assert "Data" in [e.label for e in at.expander]  # the rows move behind the chart
    assert at.dataframe[0].value["sales"].tolist() == [2410.0, 950.0, 645.0, 630.0]


def test_pie_slices_take_palette_slots_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, chart_reply("pie"))

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Share of sales by region")

    (spec,) = plotly_specs(at)
    (pie,) = spec["data"]
    assert pie["marker"]["colors"] == SERIES_COLORS[:4]
    assert pie["marker"]["line"]["color"] == BACKGROUND


def test_identical_charts_in_the_history_do_not_collide(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, chart_reply())
    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Sales by region")

    at = ask_question(at, "Sales by region")

    assert not at.exception
    assert len(plotly_specs(at)) == 2


def test_single_value_is_a_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {"type": "metric", "y": ["total_profit"], "title": "Total profit"}
    make_app(monkeypatch, {**SUCCESS, "chart_spec": spec, "chart": None})

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "What is the total profit?")

    assert not at.exception
    assert (at.metric[0].label, at.metric[0].value) == ("Total profit", "286,397.02")
    assert not at.get("plotly_chart")


def test_table_reply_keeps_the_table_in_view(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, {**chart_reply(), "chart_spec": {"type": "table"}, "chart": None})

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Sales by region")

    assert not at.get("plotly_chart")
    assert "Data" not in [e.label for e in at.expander]
    assert len(at.dataframe) == 1


def test_chart_figure_without_a_chart() -> None:
    assert chart_figure({"chart": None}) is None
    assert chart_figure({}) is None


@pytest.mark.parametrize(
    ("value", "text"),
    [(286397.02, "286,397.02"), (1820.0, "1,820"), (5009, "5,009"), (0.5, "0.50"), ("A", "A")],
)
def test_format_value(value: Any, text: str) -> None:
    assert format_value(value) == text


# --- Step 18: trace timeline, statuses, header and examples ---

CORRECTED_TRACE = [
    {"node": "generate_sql", "status": "ok", "detail": "First try.", "duration_ms": 31_000.0},
    {"node": "validate_sql", "status": "error", "detail": "Unknown column x.", "duration_ms": 4},
    {"node": "generate_sql", "status": "ok", "detail": "Second try.", "duration_ms": 12_345.0},
    {"node": "validate_sql", "status": "ok", "detail": "Valid SELECT.", "duration_ms": 3.0},
]


def test_step_labels_name_steps_and_number_sql_attempts() -> None:
    assert step_labels(CORRECTED_TRACE) == [
        "Write the SQL · 31.0 s",
        "Check the SQL · 4 ms",
        "Write the SQL (attempt 2) · 12.3 s",
        "Check the SQL (attempt 2) · 3 ms",
    ]


def test_every_pipeline_step_has_a_friendly_name() -> None:
    from app.agents.graph import ERROR_NODE, PIPELINE

    assert set(STEP_NAMES) == {*PIPELINE, ERROR_NODE}


def test_duration_text() -> None:
    assert (duration_text(950), duration_text(1500), duration_text(95_000)) == (
        "950 ms",
        "1.5 s",
        "95.0 s",
    )


def test_trace_label_counts_sql_corrections() -> None:
    base = {"trace": CORRECTED_TRACE, "latency_ms": 43_000, "status": "success"}
    assert trace_label({**base, "attempts": 1}) == "4 steps completed · 43.0 s"
    assert trace_label({**base, "attempts": 2}) == "4 steps completed · 1 SQL correction · 43.0 s"
    assert trace_label({**base, "attempts": 3}) == "4 steps completed · 2 SQL corrections · 43.0 s"


def test_trace_is_a_timeline_of_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, {**SUCCESS, "trace": CORRECTED_TRACE, "attempts": 2})

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "What is the total profit?")

    outer, *steps = at.status
    assert outer.label == "4 steps completed · 1 SQL correction · 23.5 s"
    assert [(s.label, s.state) for s in steps] == [
        ("Write the SQL · 31.0 s", "complete"),
        ("Check the SQL · 4 ms", "error"),
        ("Write the SQL (attempt 2) · 12.3 s", "complete"),
        ("Check the SQL (attempt 2) · 3 ms", "complete"),
    ]
    assert "Unknown column x." in [m.value for m in at.markdown]


def test_capped_result_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, {**chart_reply(), "truncated": True, "row_count": 1000})

    at = ask_question(AppTest.from_file(APP_FILE).run(timeout=30), "Every order line")

    assert any("Only the first 1,000 rows are shown" in c.value for c in at.caption)


def test_truncation_note() -> None:
    assert truncation_note({"truncated": False, "row_count": 5}) is None
    assert "first 1,000 rows" in (truncation_note({"truncated": True, "row_count": 1000}) or "")


def test_clear_button_empties_the_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    make_app(monkeypatch, SUCCESS)
    at = AppTest.from_file(APP_FILE).run(timeout=30)
    assert at.button(key="clear_chat").disabled  # nothing to clear yet
    at = ask_question(at, "What is the total profit?")

    at.button(key="clear_chat").click()
    at = at.run(timeout=30)

    assert at.session_state[MESSAGES_KEY] == []
    assert not at.chat_message
    assert [b.label for b in at.button if b.key and b.key.startswith("example_")] == (
        EXAMPLE_QUESTIONS
    )


def test_example_menu_appears_once_the_chat_has_started(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = make_app(monkeypatch, SUCCESS)
    at = AppTest.from_file(APP_FILE).run(timeout=30)
    assert not at.menu_button  # the empty chat lists the examples as buttons instead
    at = ask_question(at, "What is the total profit?")

    at.menu_button(key="examples_menu").click(EXAMPLE_QUESTIONS[2])
    at = at.run(timeout=30)

    assert asked == ["What is the total profit?", EXAMPLE_QUESTIONS[2]]


def test_data_range_note() -> None:
    assert data_range_note(None) is None
    assert data_range_note({"min": None, "max": None}) is None
    assert data_range_note({"min": "2014-01-03", "max": "2017-12-30"}) == (
        "Data: orders from 2014-01-03 to 2017-12-30"
    )
