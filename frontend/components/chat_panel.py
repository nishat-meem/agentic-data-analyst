"""AI Assistant panel: chat history, a collapsible "N steps completed" trace per answer,
the answer (shown by status), chart, SQL and data, and the question input at the bottom.

No business logic: the backend's agent does everything; this module renders its reply.
"""

import json
from collections import Counter
from typing import Any

import pandas as pd
import plotly.io as pio
import streamlit as st

from frontend.api_client import ApiClient, ApiError
from frontend.components.charts import apply_theme, color_figure, fit_bars

MESSAGES_KEY = "chat_messages"
PENDING_KEY = "chat_pending_question"
PANEL_HEIGHT = 520  # px; the message area scrolls inside; the panel fits a 1080p screen
MAX_QUESTION_CHARS = 500  # = the API's QueryRequest limit
ROW_PX = 35
TABLE_MAX_HEIGHT = 250
CHART_HEIGHT = 260  # px; compact, the panel is narrow
CHART_WIDTH_ESTIMATE = 380  # px; Streamlit sizes the chart to the panel column
PLOT_CONFIG = {"displayModeBar": False}
EXAMPLE_QUESTIONS = [
    "What is the total profit?",
    "Top 5 customers by sales",
    "Monthly revenue trend in 2017",
    "Share of sales by region",
    "Compare sales by region between 2016 and 2017",
]
# Friendly names for the agent's steps, in pipeline order.
STEP_NAMES = {
    "classify_intent": "Understand the question",
    "load_schema": "Read the database schema",
    "generate_sql": "Write the SQL",
    "validate_sql": "Check the SQL",
    "execute_sql": "Run the query",
    "plan_analysis": "Plan the analysis",
    "run_analysis": "Run the analysis",
    "choose_chart": "Choose a chart",
    "generate_answer": "Explain the result",
    "respond_error": "Report the problem",
}
SQL_STEPS = frozenset({"generate_sql", "validate_sql", "execute_sql"})  # repeat on corrections


def escape_markdown(text: str) -> str:
    """Streamlit renders $...$ as LaTeX math, which garbles money amounts like $1,234."""
    return text.replace("$", "\\$")


def node_label(node: str) -> str:
    """'generate_sql' → 'Write the SQL'; unknown nodes → 'Some node'."""
    return STEP_NAMES.get(node, node.replace("_", " ").capitalize())


def duration_text(ms: float) -> str:
    return f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s"


# Statuses where the agent did what it should: answered, asked back, or politely declined.
NORMAL_STATUSES = frozenset({"success", "needs_clarification", "unsupported"})


def status_state(response: dict[str, Any]) -> str:
    """The `st.status` state for an answer: only real failures are shown as errors."""
    return "complete" if response.get("status") in NORMAL_STATUSES else "error"


def trace_label(response: dict[str, Any]) -> str:
    """'8 steps completed · 1 SQL correction · 38.0 s'."""
    steps = len(response.get("trace", []))
    outcome = "completed" if status_state(response) == "complete" else "run, then stopped"
    corrections = max(0, response.get("attempts", 0) - 1)
    fixed = ""
    if corrections:
        fixed = f" · {corrections} SQL correction{'s' if corrections != 1 else ''}"
    took = duration_text(response.get("latency_ms", 0))
    return f"{steps} step{'s' if steps != 1 else ''} {outcome}{fixed} · {took}"


def step_labels(trace: list[dict[str, Any]]) -> list[str]:
    """One label per step: name and duration; repeated SQL steps are numbered attempts."""
    seen: Counter[str] = Counter()
    labels = []
    for event in trace:
        node = event["node"]
        seen[node] += 1
        attempt = f" (attempt {seen[node]})" if node in SQL_STEPS and seen[node] > 1 else ""
        labels.append(f"{node_label(node)}{attempt} · {duration_text(event['duration_ms'])}")
    return labels


def write_trace(trace: list[dict[str, Any]]) -> None:
    """The steps as a timeline: a check or error mark, the step, its time and its detail."""
    for event, label in zip(trace, step_labels(trace), strict=True):
        state = "complete" if event["status"] == "ok" else "error"
        with st.status(label, type="step", state=state, expanded=True):
            st.markdown(escape_markdown(event["detail"]))


def facts_markdown(response: dict[str, Any]) -> str | None:
    """The analysis facts as a Markdown bullet list, or None when there was no analysis."""
    facts = (response.get("analysis") or {}).get("text_facts") or []
    return "\n".join(f"- {escape_markdown(fact)}" for fact in facts) or None


def format_value(value: Any) -> str:
    """A metric value: thousands separators, 2 decimals unless it is a whole number."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    if float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def chart_figure(response: dict[str, Any]) -> Any | None:
    """The answer's Plotly figure, colored and themed; None when there is no chart."""
    if not response.get("chart"):
        return None
    fig = pio.from_json(json.dumps(response["chart"]))
    color_figure(fig)
    apply_theme(fig, height=CHART_HEIGHT)
    return fit_bars(fig, CHART_HEIGHT, CHART_WIDTH_ESTIMATE)


def render_chart(response: dict[str, Any], key: str) -> bool:
    """Show the chart (or the metric) for an answer; True if something was shown.

    `key` keeps two identical charts in the history from colliding."""
    spec = response.get("chart_spec") or {}
    if spec.get("type") == "metric" and response.get("rows") and spec.get("y"):
        column = spec["y"][0]
        value = response["rows"][0][response["columns"].index(column)]
        st.metric(spec.get("title") or column, format_value(value))
        return True
    fig = chart_figure(response)
    if fig is None:
        return False
    if spec.get("title"):
        st.caption(escape_markdown(spec["title"]))
    st.plotly_chart(
        fig, theme=None, config=PLOT_CONFIG, key=key, alt=spec.get("title") or "Result chart"
    )
    return True


def render_table(response: dict[str, Any]) -> None:
    frame = pd.DataFrame(response["rows"], columns=response["columns"])
    height = min(TABLE_MAX_HEIGHT, ROW_PX * (len(frame) + 1) + 3)
    st.dataframe(frame, hide_index=True, height=height, alt="The rows the query returned")
    rows = response["row_count"]
    st.caption(f"{rows:,} row{'s' if rows != 1 else ''}")


def truncation_note(response: dict[str, Any]) -> str | None:
    if not response.get("truncated"):
        return None
    return (
        f":material/warning: Only the first {response['row_count']:,} rows are shown; the full "
        "result is longer. Ask for a top N or a shorter period to see all of it."
    )


def render_text(response: dict[str, Any]) -> None:
    """The answer text, styled by outcome: a plain answer, a question back, a polite
    decline, or a failure (with a hint on what to try next)."""
    answer = escape_markdown(response.get("answer", ""))
    status = response.get("status")
    if status == "needs_clarification":
        st.info(answer, icon=":material/help:", title="Could you be more specific?")
    elif status == "unsupported":
        st.info(answer, icon=":material/block:", title="Outside what I can do")
    elif status == "error":
        st.error(answer, icon=":material/error:")
        st.caption("Try rephrasing the question, or start from one of the example questions.")
    else:
        st.markdown(answer)


def render_answer(response: dict[str, Any], key: str) -> None:
    """Render one answer; `key` is unique per answer on the page (chat or History tab)."""
    render_text(response)
    if facts := facts_markdown(response):
        st.caption("Key facts")
        st.markdown(facts)
    if note := truncation_note(response):
        st.caption(note)
    charted = render_chart(response, key=f"chart_{key}") if response.get("columns") else False
    if response.get("sql"):
        failed = response.get("status") == "error"
        with st.expander("Last SQL tried" if failed else "SQL"):
            st.code(response["sql"], language="sql")
            if response.get("explanation"):
                st.caption(response["explanation"])
    if response.get("columns"):
        if charted:  # the chart is the answer; the rows stay one click away
            with st.expander("Data"):
                render_table(response)
        else:
            render_table(response)


def render_reply(response: dict[str, Any], key: str) -> None:
    """A finished reply: the collapsed "N steps completed" trace, then the answer."""
    label, state = trace_label(response), status_state(response)
    with st.status(label, type="compact", state=state, expanded=False):
        write_trace(response.get("trace", []))
    render_answer(response, key)


def render_message(message: dict[str, Any], index: int) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(escape_markdown(message["content"]))
        elif "error" in message:
            st.error(message["error"], icon=":material/cloud_off:")
        else:
            render_reply(message["response"], f"chat_{index}")


def ask(client: ApiClient, question: str, index: int) -> dict[str, Any]:
    """Ask while showing a live "Thinking…" status; returns the message to store at `index`."""
    with st.chat_message("assistant"):
        thinking = ":shimmer[Thinking… a local model can take a few minutes]"
        with st.status(thinking, type="compact", expanded=False) as status:
            try:
                response = client.ask(question)
            except ApiError as exc:
                status.update(label="Could not get an answer", state="error")
                message: dict[str, Any] = {"role": "assistant", "error": str(exc)}
            else:
                write_trace(response.get("trace", []))
                status.update(label=trace_label(response), state=status_state(response))
                message = {"role": "assistant", "response": response}
        if "error" in message:
            st.error(message["error"], icon=":material/cloud_off:")
        else:
            render_answer(message["response"], f"chat_{index}")
    return message


def _queue_example(question: str) -> None:
    st.session_state[PENDING_KEY] = question


def _clear_chat() -> None:
    st.session_state[MESSAGES_KEY] = []
    st.session_state.pop(PENDING_KEY, None)


def data_range_note(date_range: dict[str, Any] | None) -> str | None:
    """'Data: orders from 2014-01-03 to 2017-12-30' (from the schema), if known."""
    if not date_range or not date_range.get("min") or not date_range.get("max"):
        return None
    return f"Data: orders from {date_range['min']} to {date_range['max']}"


def render_welcome() -> None:
    st.caption(
        "Ask about revenue, profit, orders, customers, products and regions. "
        "Every answer shows its steps, the SQL and the data. Try:"
    )
    for index, question in enumerate(EXAMPLE_QUESTIONS):
        st.button(
            question,
            key=f"example_{index}",
            icon=":material/arrow_outward:",
            type="tertiary",
            on_click=_queue_example,
            args=(question,),
        )


def render_header(has_messages: bool, date_range: dict[str, Any] | None) -> None:
    with st.container(
        horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
    ):
        st.subheader(":material/smart_toy: AI Assistant", anchor=False)
        st.button(
            "Clear",
            key="clear_chat",
            icon=":material/delete_sweep:",
            type="tertiary",
            on_click=_clear_chat,
            disabled=not has_messages,
            help="Clear the conversation (past questions stay in the History tab)",
        )
    if note := data_range_note(date_range):
        st.caption(note)


def render_chat_panel(client: ApiClient, date_range: dict[str, Any] | None = None) -> None:
    history: list[dict[str, Any]] = st.session_state.setdefault(MESSAGES_KEY, [])
    with st.container(border=True, key="ai_panel"):
        render_header(bool(history), date_range)
        # Created first so the input below it stays at the bottom; filled further down.
        messages = st.container(height=PANEL_HEIGHT, border=False)
        picked = None
        if history:  # the empty chat lists the examples itself
            picked = st.menu_button(
                "Example questions",
                EXAMPLE_QUESTIONS,
                key="examples_menu",
                icon=":material/lightbulb:",
                type="tertiary",
            )
        typed = st.chat_input(
            "Ask a question about your sales…",
            key="chat_input",
            max_chars=MAX_QUESTION_CHARS,
            submit_mode="disable",  # a second question would cut off the running one
        )
        question = typed or picked or st.session_state.pop(PENDING_KEY, None)

        with messages:
            if not history and not question:
                render_welcome()
            for index, message in enumerate(history):
                render_message(message, index)
            if question:
                history.append({"role": "user", "content": question})
                render_message(history[-1], len(history) - 1)
                history.append(ask(client, question, len(history)))
        if question:
            # The header and the examples menu were drawn before this question; redraw
            # the page from the history so Clear and the menu reflect the new reply.
            st.rerun()
