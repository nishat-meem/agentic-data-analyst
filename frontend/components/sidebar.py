"""Sidebar: backend and LLM status, plus a schema explorer."""

from typing import Any

import streamlit as st

from frontend.api_client import ApiClient


def render_sidebar(client: ApiClient, api_url: str) -> dict[str, Any] | None:
    """Status and schema; returns the schema (None if unavailable) for the rest of the page."""
    schema = None
    with st.sidebar:
        st.subheader("Status", anchor=False)
        health = client.health()
        backend_up = bool(health) and health.get("status") == "ok"
        if backend_up:
            st.success("Backend status: online", icon=":material/check_circle:")
            render_llm_status(health.get("llm"), health.get("llm_model", "?"))
        else:
            st.error(f"Backend status: unreachable at {api_url}", icon=":material/error:")
        # Any click reruns the script, which checks again.
        st.button("Refresh status", icon=":material/refresh:")

        if backend_up:
            schema = client.schema()
            render_schema(schema)
    return schema


def render_llm_status(llm_status: str | None, model: str) -> None:
    if llm_status == "ok":
        st.success(f"LLM status: {model}", icon=":material/check_circle:")
    elif llm_status == "model_missing":
        st.warning(
            f"LLM status: model `{model}` not found. Run `ollama pull {model}`.",
            icon=":material/warning:",
        )
    else:
        st.error(
            "LLM status: Ollama unreachable. Start it with `ollama serve`.",
            icon=":material/error:",
        )


def render_schema(schema: dict[str, Any] | None) -> None:
    st.subheader("Database schema", anchor=False)
    if not schema:
        st.warning("Schema unavailable. Build the database: `python -m scripts.build_database`")
        return
    dates = schema.get("date_range", {})
    if dates.get("min") and dates.get("max"):
        st.caption(f"Orders from {dates['min']} to {dates['max']}")
    for table in schema.get("tables", []):
        with st.expander(f"{table['name']} · {table['row_count']:,} rows"):
            if table.get("description"):
                st.caption(table["description"])
            st.markdown("\n".join(_column_line(c, table) for c in table["columns"]))


def _column_line(column: dict[str, Any], table: dict[str, Any]) -> str:
    refs = {fk["column"]: f"{fk['ref_table']}.{fk['ref_column']}" for fk in table["foreign_keys"]}
    line = f"- `{column['name']}` {column['type'].lower()}"
    if column.get("primary_key"):
        line += " · :material/key: key"
    if column["name"] in refs:
        line += f" · → {refs[column['name']]}"
    return line
