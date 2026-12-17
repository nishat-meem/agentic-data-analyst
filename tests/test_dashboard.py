"""Dashboard: predefined SQL, filters, /dashboard endpoint and the Overview tab.

Expected numbers come from the fixture CSV via pandas (independent of the SQL):
sales 4635, profit 431, 14 orders; 2016: 1820, 2017: 2815; West 2410.
"""

import itertools
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.dashboard.queries import (
    CARDS,
    InvalidFilterError,
    previous_period,
    resolve_filters,
)
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.models import DashboardFilters, FilterOptions
from app.tools.schema_tool import get_schema
from app.tools.sql_validator import validate_sql
from frontend.api_client import ApiClient
from frontend.components.charts import series_color
from frontend.components.dashboard import category_figure, money, percent, trend_figure

APP_FILE = str(Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py")
OPTIONS = FilterOptions(
    min_date=date(2016, 1, 15),
    max_date=date(2017, 12, 20),
    years=[2016, 2017],
    regions=["Central", "East", "South", "West"],
    categories=["Furniture", "Office Supplies", "Technology"],
)


@pytest.fixture(scope="module")
def client(sample_db: Path) -> TestClient:
    return TestClient(create_app(llm=FakeLLM(), sales_db_path=sample_db))


def get_cards(client: TestClient, **params: str) -> dict[str, dict[str, Any]]:
    response = client.get("/dashboard", params=params)
    assert response.status_code == 200, response.text
    return {c["id"]: c for c in response.json()["cards"]}


def first_row(card: dict[str, Any]) -> dict[str, Any]:
    return dict(zip(card["columns"], card["rows"][0], strict=True))


# --- Filters (unit) ---


def test_defaults_are_the_full_data_range() -> None:
    filters = resolve_filters(OPTIONS)

    assert filters == DashboardFilters(start=date(2016, 1, 15), end=date(2017, 12, 20))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"region": "Atlantis"}, "Unknown region 'Atlantis'. Choose one of: All, Central"),
        ({"category": "Food"}, "Unknown category 'Food'"),
        ({"region": "West' OR '1'='1"}, "Unknown region"),
        ({"start": date(2017, 5, 1), "end": date(2017, 1, 1)}, "must be on or before"),
        ({"start": date(2015, 12, 31)}, "between 2016-01-01 and 2017-12-31"),
        ({"end": date(2018, 1, 1)}, "between 2016-01-01 and 2017-12-31"),
    ],
)
def test_invalid_filters_are_refused(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(InvalidFilterError, match=message.replace("(", r"\(")):
        resolve_filters(OPTIONS, **kwargs)


def test_whole_calendar_years_within_the_data_years_are_allowed() -> None:
    filters = resolve_filters(OPTIONS, date(2016, 1, 1), date(2017, 12, 31))

    assert (filters.start, filters.end) == (date(2016, 1, 1), date(2017, 12, 31))


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (date(2017, 1, 1), date(2017, 12, 31), (date(2016, 1, 1), date(2016, 12, 31))),
        (date(2016, 1, 1), date(2016, 12, 31), None),  # 2015 isn't in the data
        (date(2017, 3, 1), date(2017, 3, 31), (date(2017, 1, 29), date(2017, 2, 28))),
        (date(2016, 1, 15), date(2017, 12, 20), None),  # full range: nothing before it
    ],
)
def test_previous_period(start: date, end: date, expected: tuple[date, date] | None) -> None:
    filters = DashboardFilters(start=start, end=end)

    assert previous_period(filters, OPTIONS) == expected


# --- SQL safety ---

FILTER_COMBOS = list(
    itertools.product(
        [
            (None, None),
            (date(2017, 1, 1), date(2017, 12, 31)),
            (date(2016, 3, 1), date(2016, 6, 30)),
        ],
        ["All", "West"],
        ["All", "Technology"],
    )
)


@pytest.mark.parametrize(("dates", "region", "category"), FILTER_COMBOS)
def test_every_dashboard_sql_passes_the_validator(
    sample_db: Path, dates: tuple, region: str, category: str
) -> None:
    schema = get_schema(sample_db)
    filters = resolve_filters(OPTIONS, *dates, region, category)

    for _, _, _, builder in CARDS:
        query = builder(filters, OPTIONS)
        result = validate_sql(query.sql, schema)
        assert result.is_valid, (query.sql, result.errors)
        assert query.sql.count("?") == len(query.params)
        # Filter values are bound, never written into the SQL text.
        assert "West" not in query.sql and "Technology" not in query.sql
        assert "2017-01-01" not in query.sql


# --- /dashboard on the fixture DB ---


def test_full_range_cards_match_hand_calculated_numbers(
    client: TestClient, clean_sample: pd.DataFrame
) -> None:
    cards = get_cards(client)

    assert [c for c in cards] == [card_id for card_id, *_ in CARDS]
    revenue = first_row(cards["total_revenue"])
    assert revenue == {"revenue": 4635.0, "previous_revenue": None, "change_pct": None}
    assert cards["total_revenue"]["note"] == "No earlier period to compare"

    profit = first_row(cards["profitability"])
    assert profit["profit"] == 431.0
    assert profit["margin_pct"] == round(100 * 431 / 4635, 1)
    assert profit["avg_discount_pct"] == round(100 * clean_sample["discount"].mean(), 1)

    orders = first_row(cards["orders"])
    assert orders == {"orders": 14, "revenue": 4635.0, "avg_order_value": round(4635 / 14, 2)}


def test_year_filter_compares_with_the_previous_year(client: TestClient) -> None:
    cards = get_cards(client, start="2017-01-01", end="2017-12-31")

    revenue = first_row(cards["total_revenue"])
    assert revenue["revenue"] == 2815.0
    assert revenue["previous_revenue"] == 1820.0
    assert revenue["change_pct"] == round(100 * (2815 - 1820) / 1820, 1)
    assert cards["total_revenue"]["note"] == "vs 2016"


def test_region_filter(client: TestClient) -> None:
    assert first_row(get_cards(client, region="West")["orders"])["revenue"] == 2410.0


def test_trend_and_category_cards(client: TestClient, clean_sample: pd.DataFrame) -> None:
    cards = get_cards(client)

    trend = pd.DataFrame(cards["revenue_trend"]["rows"], columns=["month", "revenue", "profit"])
    expected_months = sorted(clean_sample["order_date"].str[:7].unique())
    assert trend["month"].tolist() == expected_months
    assert trend["revenue"].sum() == pytest.approx(4635)
    assert trend["profit"].sum() == pytest.approx(431)

    by_category = clean_sample.groupby("category")["sales"].sum().round(2)
    expected = sorted(by_category.items(), key=lambda kv: -kv[1])
    assert [tuple(r) for r in cards["revenue_by_category"]["rows"]] == expected


def test_filters_combine_and_change_every_card(client: TestClient) -> None:
    everything = get_cards(client)
    filtered = get_cards(
        client, start="2017-01-01", end="2017-12-31", region="West", category="Technology"
    )

    for card_id in everything:
        assert filtered[card_id]["rows"] != everything[card_id]["rows"], card_id
    assert [r[0] for r in filtered["revenue_by_category"]["rows"]] == ["Technology"]
    assert filtered["orders"]["params"] == ["2017-01-01", "2017-12-31", "West", "Technology"]


def test_cards_carry_sql_and_timing(client: TestClient) -> None:
    for card in get_cards(client).values():
        assert card["sql"].startswith("SELECT")
        assert card["row_count"] == len(card["rows"])
        assert card["duration_ms"] >= 0


@pytest.mark.parametrize(
    "params",
    [
        {"region": "Atlantis"},
        {"category": "Food"},
        {"region": "West'; DROP TABLE orders; --"},
        {"start": "2017-05-01", "end": "2017-01-01"},
        {"start": "2020-01-01", "end": "2020-12-31"},
        {"start": "not-a-date"},
    ],
)
def test_invalid_filters_return_422(client: TestClient, params: dict[str, str]) -> None:
    assert client.get("/dashboard", params=params).status_code == 422


def test_missing_database_returns_503(tmp_path: Path) -> None:
    client = TestClient(create_app(llm=FakeLLM(), sales_db_path=tmp_path / "missing.db"))

    response = client.get("/dashboard")

    assert response.status_code == 503
    assert "scripts.build_database" in response.json()["detail"]


# --- Formatting and charts (frontend helpers) ---


@pytest.mark.parametrize(
    ("value", "text"),
    [(2297200.86, "$2.30M"), (286397.02, "$286.4K"), (458.61, "$458.61"), (-1234.5, "-$1.2K"),
     (None, "—")],
)  # fmt: skip
def test_money(value: float | None, text: str) -> None:
    assert money(value) == text


def test_percent() -> None:
    assert percent(12.46) == "12.5%"
    assert percent(None) == "—"


def test_trend_figure_has_two_series_on_one_axis(client: TestClient) -> None:
    card = get_cards(client)["revenue_trend"]
    fig = trend_figure(pd.DataFrame(card["rows"], columns=card["columns"]))

    lines = [t for t in fig.data if t.showlegend is not False]
    assert [t.name for t in lines] == ["Revenue", "Profit"]
    assert lines[0].line.color == series_color("revenue")
    assert lines[1].line.color == series_color("profit")
    assert all(t.line.width == 2 for t in lines)
    assert "yaxis2" not in fig.layout.to_plotly_json()  # never a second y-axis


def test_category_figure_uses_the_revenue_color_and_thin_bars(client: TestClient) -> None:
    card = get_cards(client)["revenue_by_category"]
    fig = category_figure(pd.DataFrame(card["rows"], columns=card["columns"]))

    (bar,) = fig.data
    assert bar.marker.color == series_color("revenue")  # color follows the entity
    assert list(bar.text) == [money(v) for _, v in card["rows"]]
    assert fig.layout.bargap >= 0.2
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"


# --- Overview tab (AppTest; API calls go to a TestClient on the fixture DB) ---


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> AppTest:
    def dashboard(
        self: ApiClient,
        start: str | None = None,
        end: str | None = None,
        region: str = "All",
        category: str = "All",
    ) -> dict[str, Any]:
        params = {"region": region, "category": category}
        if start and end:
            params |= {"start": start, "end": end}
        return client.get("/dashboard", params=params).json()

    monkeypatch.setattr(ApiClient, "health", lambda self: None)
    monkeypatch.setattr(ApiClient, "dashboard", dashboard)
    st.cache_data.clear()
    return AppTest.from_file(APP_FILE)


def test_overview_renders_filters_kpis_charts_and_sql(app: AppTest) -> None:
    at = app.run(timeout=30)

    assert not at.exception
    assert [m.value for m in at.metric] == ["$4.6K", "$431.00", "14"]
    assert len(at.get("plotly_chart")) == 2
    assert len(at.get("popover")) == 5  # one SQL popover per data card
    assert any("SELECT" in c.value for c in at.code)
    assert any("No earlier period to compare" in c.value for c in at.caption)
    assert any("AI Assistant" in s.value for s in at.subheader)


def test_changing_filters_updates_the_cards(app: AppTest, clean_sample: pd.DataFrame) -> None:
    west = clean_sample[clean_sample["region"] == "West"]
    in_year = west["order_date"].str[:4]
    expected_2017 = west.loc[in_year == "2017", "sales"].sum()
    expected_2016 = west.loc[in_year == "2016", "sales"].sum()
    at = app.run(timeout=30)

    at.selectbox(key="dash_region").set_value("West")
    at.selectbox(key="dash_period").set_value("2017")
    at.run(timeout=30)

    assert not at.exception
    revenue = at.metric[0]
    assert revenue.value == money(expected_2017)
    change = round(100 * (expected_2017 - expected_2016) / expected_2016, 1)
    assert revenue.delta == f"{change:+.1f}%"
    assert any("2017-01-01 → 2017-12-31" in c.value for c in at.caption)


def test_dashboard_unavailable_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ApiClient, "health", lambda self: None)
    monkeypatch.setattr(ApiClient, "dashboard", lambda self, *a, **k: None)
    st.cache_data.clear()

    at = AppTest.from_file(APP_FILE).run(timeout=30)

    assert not at.exception
    assert any("Dashboard unavailable" in e.value for e in at.error)
