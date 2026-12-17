"""Overview tab: filter cards, KPI cards and chart cards, each with an "SQL" popover.

No business logic or SQL here: the backend computes every number; this module only
keeps the filter state, calls the API and renders the cards.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import ApiClient
from frontend.components.charts import (
    BACKGROUND,
    MAX_BAR_PX,
    TEXT,
    apply_theme,
    series_color,
)

ALL = "All"
PERIOD_ALL = "All years"
PERIOD_CUSTOM = "Custom"
CHART_HEIGHT = 235  # px; with the card footers the page fits a 1080p screen
PLOTLY_CONFIG = {"displayModeBar": False}


class DashboardUnavailableError(Exception):
    """The backend didn't return dashboard data (down, or the database isn't built)."""


@st.cache_data(ttl=60, show_spinner=False)
def fetch_dashboard(
    api_url: str, start: str | None, end: str | None, region: str, category: str
) -> dict[str, Any]:
    """Cached for 60 s per filter combination. Failures raise, so they're never cached."""
    data = ApiClient(api_url).dashboard(start, end, region, category)
    if data is None:
        raise DashboardUnavailableError
    return data


# --- Filter state ---


def selected_filters() -> tuple[str | None, str | None, str, str]:
    """(start, end, region, category) from the filter widgets' session state."""
    state = st.session_state
    period = state.get("dash_period") or PERIOD_ALL
    start = end = None
    if period == PERIOD_CUSTOM:
        custom = state.get("dash_custom")
        if isinstance(custom, tuple | list) and len(custom) == 2:  # mid-pick it has 1 date
            start, end = custom[0].isoformat(), custom[1].isoformat()
    elif period != PERIOD_ALL:
        start, end = f"{period}-01-01", f"{period}-12-31"
    return start, end, state.get("dash_region", ALL), state.get("dash_category", ALL)


# --- Formatting (display only) ---


def money(value: float | None) -> str:
    if value is None:
        return "—"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{sign}${value / 1_000:.1f}K"
    return f"{sign}${value:,.2f}"


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


# --- Cards ---


@contextmanager
def card(key: str, title: str, data: dict[str, Any] | None = None) -> Iterator[None]:
    """Bordered card with a title; `data` (a dashboard card) adds an SQL popover.

    Cards stretch to the tallest card in their row. The SQL button sits in a footer pinned
    to the bottom right, so titles get the full width and the buttons line up at any width."""
    with st.container(border=True, key=f"card_{key}", height="stretch"):
        st.markdown(f"**{title}**")
        yield
        if data is not None:
            st.space("stretch")
            with st.container(horizontal=True, horizontal_alignment="right"):
                sql_popover(data)


def sql_popover(data: dict[str, Any]) -> None:
    with st.popover("SQL", icon=":material/code:"):
        st.code(data["sql"], language="sql")
        if data["params"]:
            st.caption("Bound parameters: " + ", ".join(repr(p) for p in data["params"]))
        rows = data["row_count"]
        st.caption(f"{rows} row{'s' if rows != 1 else ''} · {data['duration_ms']:.0f} ms")
        st.dataframe(card_frame(data), hide_index=True)


def card_frame(data: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(data["rows"], columns=data["columns"])


def first_row(data: dict[str, Any]) -> dict[str, Any]:
    return dict(zip(data["columns"], data["rows"][0], strict=True)) if data["rows"] else {}


def render_filters(options: dict[str, Any], filters: dict[str, Any]) -> None:
    periods = [PERIOD_ALL, *map(str, options["years"]), PERIOD_CUSTOM]
    dates_col, region_col, category_col = st.columns(3)
    with dates_col, card("filter_dates", "Date range"):
        period = st.selectbox("Period", periods, key="dash_period", label_visibility="collapsed")
        if period == PERIOD_CUSTOM:
            low = date(options["years"][0], 1, 1)
            high = date(options["years"][-1], 12, 31)
            st.date_input(
                "Custom range",
                value=(
                    date.fromisoformat(options["min_date"]),
                    date.fromisoformat(options["max_date"]),
                ),
                min_value=low,
                max_value=high,
                key="dash_custom",
                label_visibility="collapsed",
            )
        st.caption(f"{filters['start']} → {filters['end']}")
    with region_col, card("filter_region", "Region"):
        st.selectbox(
            "Region", [ALL, *options["regions"]], key="dash_region", label_visibility="collapsed"
        )
    with category_col, card("filter_category", "Category"):
        st.selectbox(
            "Category",
            [ALL, *options["categories"]],
            key="dash_category",
            label_visibility="collapsed",
        )


def render_kpis(cards: dict[str, dict[str, Any]]) -> None:
    revenue_col, profit_col, orders_col = st.columns(3)

    data = cards["total_revenue"]
    row = first_row(data)
    with revenue_col, card("kpi_revenue", data["title"], data):
        change = row.get("change_pct")
        st.metric(
            data["title"],
            money(row.get("revenue")),
            delta=None if change is None else f"{change:+.1f}%",
            delta_description=data["note"] if change is not None else None,
            label_visibility="collapsed",
        )
        if change is None:
            st.caption(data["note"] or "")

    data = cards["profitability"]
    row = first_row(data)
    with profit_col, card("kpi_profit", data["title"], data):
        st.metric("Profit", money(row.get("profit")), label_visibility="collapsed")
        st.caption(
            f"Margin {percent(row.get('margin_pct'))} · "
            f"Avg discount {percent(row.get('avg_discount_pct'))}"
        )

    data = cards["orders"]
    row = first_row(data)
    with orders_col, card("kpi_orders", data["title"], data):
        orders = row.get("orders")
        st.metric("Orders", "—" if orders is None else f"{orders:,}", label_visibility="collapsed")
        st.caption(
            f"Revenue {money(row.get('revenue'))} · Avg order {money(row.get('avg_order_value'))}"
        )


# --- Charts ---


def trend_figure(df: pd.DataFrame) -> go.Figure:
    """Monthly revenue and profit on one $ axis; end dot + value label on each line."""
    months = pd.to_datetime(df["month"] + "-01")
    fig = go.Figure()
    for index, measure in enumerate(["revenue", "profit"]):
        color = series_color(measure, index)
        fig.add_scatter(
            x=months,
            y=df[measure],
            name=measure.title(),
            mode="lines" if len(df) > 1 else "markers",
            line={"width": 2, "color": color},
            hovertemplate="%{y:$,.0f}",
        )
        fig.add_scatter(
            x=[months.iloc[-1]],
            y=[df[measure].iloc[-1]],
            mode="markers+text",
            marker={"size": 8, "color": color, "line": {"width": 2, "color": BACKGROUND}},
            text=[money(df[measure].iloc[-1])],
            textposition="middle right",
            textfont={"color": TEXT},
            showlegend=False,
            hoverinfo="skip",
            cliponaxis=False,
        )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    fig.update_xaxes(hoverformat="%b %Y")
    apply_theme(fig, height=CHART_HEIGHT)
    fig.update_layout(margin={"r": 64})  # room for the end labels
    return fig


def category_figure(df: pd.DataFrame) -> go.Figure:
    """Horizontal revenue bars, largest on top, value at each bar's tip (no value axis)."""
    fig = go.Figure(
        go.Bar(
            x=df["revenue"],
            y=df["category"],
            orientation="h",
            marker_color=series_color("revenue"),
            text=[money(v) for v in df["revenue"]],
            textposition="outside",
            textfont={"color": TEXT},
            cliponaxis=False,
            hovertemplate="%{y}: %{x:$,.0f}<extra></extra>",
        )
    )
    apply_theme(fig, height=CHART_HEIGHT)
    band = (CHART_HEIGHT - 16) / max(len(df), 1)  # px per category
    fig.update_layout(bargap=max(0.2, 1 - MAX_BAR_PX / band), margin={"r": 64})
    fig.update_yaxes(autorange="reversed", showgrid=False, zeroline=False)
    fig.update_xaxes(showticklabels=False, ticks="", showline=False, showgrid=False)
    return fig


def render_charts(cards: dict[str, dict[str, Any]]) -> None:
    trend_col, category_col = st.columns([1.5, 1])
    for column, card_id, key, build in (
        (trend_col, "revenue_trend", "chart_trend", trend_figure),
        (category_col, "revenue_by_category", "chart_category", category_figure),
    ):
        data = cards[card_id]
        with column, card(key, data["title"], data):
            df = card_frame(data)
            if df.empty:
                st.info("No orders match these filters.")
            else:
                st.plotly_chart(build(df), theme=None, config=PLOTLY_CONFIG, key=key)


def render_dashboard(api_url: str) -> None:
    start, end, region, category = selected_filters()
    try:
        data = fetch_dashboard(api_url, start, end, region, category)
    except DashboardUnavailableError:
        st.error(
            "Dashboard unavailable. Check that the backend is running and the database is "
            "built (`python -m scripts.build_database`)."
        )
        return
    render_filters(data["options"], data["filters"])
    cards = {c["id"]: c for c in data["cards"]}
    render_kpis(cards)
    render_charts(cards)
