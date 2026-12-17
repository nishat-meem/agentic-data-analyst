"""History tab: recent questions in a table; selecting one shows its full reply again.

No business logic: the backend stores and lists the questions; this module renders them.
"""

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from frontend.api_client import ApiClient
from frontend.components.chat_panel import escape_markdown, render_reply

STATUS_LABELS = {
    "success": "Answered",
    "needs_clarification": "Asked back",
    "unsupported": "Declined",
    "error": "Error",
}
TABLE_ROW_PX = 35
TABLE_MAX_HEIGHT = 420


def local_time(created_at: str) -> str:
    """'2026-12-16T04:30:00+00:00' → '2026-12-16 10:30' in this computer's time zone."""
    return datetime.fromisoformat(created_at).astimezone().strftime("%Y-%m-%d %H:%M")


def history_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Time": [local_time(item["created_at"]) for item in items],
            "Question": [item["question"] for item in items],
            "Status": [STATUS_LABELS.get(item["status"], item["status"]) for item in items],
            "Rows": [item["row_count"] for item in items],
            "Took": [item["latency_ms"] / 1000 for item in items],
        }
    )


def render_entry(entry: dict[str, Any]) -> None:
    """One past question with its reply, shown the same way as in the chat panel."""
    with st.container(border=True, key="card_history_entry"):
        st.markdown(f"**{escape_markdown(entry['question'])}**")
        st.caption(f"Asked {local_time(entry['created_at'])}")
        render_reply(entry["result"], key=f"history_{entry['id']}")


def render_history(client: ApiClient, limit: int) -> None:
    items = client.history(limit)
    if items is None:
        st.warning("The history is unavailable: the backend is not reachable.")
        return
    if not items:
        st.info("No questions yet. Ask one in the AI Assistant panel and it will show up here.")
        return

    frame = history_frame(items)
    event = st.dataframe(
        frame,
        hide_index=True,
        height=min(TABLE_MAX_HEIGHT, TABLE_ROW_PX * (len(frame) + 1) + 3),
        column_config={
            "Question": st.column_config.TextColumn(width="large"),
            "Took": st.column_config.NumberColumn(format="%.0f s"),
        },
        on_select="rerun",
        selection_mode="single-row",
        # A new question shifts every row down: a new key clears the old selection.
        key=f"history_table_{items[0]['id']}",
        alt=f"The {len(items)} most recent questions, newest first",
    )
    selected = event.selection.rows
    if not selected:
        st.caption(f"The last {len(items)} questions. Select one to see its answer again.")
        return
    entry = client.history_entry(items[selected[0]]["id"])
    if entry is None:
        st.warning("This question could not be loaded.")
        return
    render_entry(entry)
