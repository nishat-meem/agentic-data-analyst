"""Streamlit entry point: `streamlit run frontend/streamlit_app.py`.

Layout only: sidebar (status, schema) | Overview / History tabs | AI Assistant panel.
"""

import sys
from functools import cache
from pathlib import Path

# Streamlit puts only this file's folder on sys.path; add the project root so that
# `frontend.*` imports work the same way here and in tests.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.api_client import ApiClient  # noqa: E402
from frontend.components.chat_panel import render_chat_panel  # noqa: E402
from frontend.components.dashboard import render_dashboard  # noqa: E402
from frontend.components.history import render_history  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402
from frontend.config import get_frontend_settings  # noqa: E402

STYLES = Path(__file__).resolve().parent / "styles.css"
TABS_KEY = "main_tabs"

st.set_page_config(
    page_title="Agentic AI Data Analyst", page_icon=":material/insights:", layout="wide"
)


@cache
def load_css() -> str:
    return STYLES.read_text(encoding="utf-8")


def main() -> None:
    settings = get_frontend_settings()
    st.html(f"<style>{load_css()}</style>")

    client = ApiClient(
        settings.api_url,
        timeout=settings.api_timeout_seconds,
        query_timeout=settings.query_timeout_seconds,
    )
    schema = render_sidebar(client, settings.api_url)

    st.title(":material/insights: Agentic AI Data Analyst", anchor=False)
    dashboard_col, assistant_col = st.columns([2.2, 1], gap="medium")
    with dashboard_col:
        # Lazy tabs: switching reruns the page and only the open tab is built, so the
        # History list is fresh every time it's opened.
        overview, history = st.tabs(["Overview", "History"], key=TABS_KEY, on_change="rerun")
        with overview:
            if overview.open:
                render_dashboard(settings.api_url)
        with history:
            if history.open:
                render_history(client, settings.history_limit)
    with assistant_col:
        render_chat_panel(client, (schema or {}).get("date_range"))


main()
