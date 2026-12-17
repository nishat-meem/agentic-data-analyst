"""Chart choice rules, figure JSON, and how the frontend colors the backend's figures."""

import json
from typing import Any

import pandas as pd
import plotly.io as pio
import pytest

from app.schemas.models import ChartSpec
from app.tools.visualization_tool import build_figure, choose_chart, label, share_hint
from frontend.components.charts import (
    BACKGROUND,
    SERIES_COLORS,
    assign_colors,
    color_figure,
)

BLUE, ORANGE, AQUA, YELLOW = SERIES_COLORS[:4]

MONTHS = [f"2017-{m:02d}" for m in range(1, 13)]
MONTHLY = pd.DataFrame({"month": MONTHS, "revenue": [float(100 + m) for m in range(12)]})
CATEGORIES = pd.DataFrame(
    {"category": ["Technology", "Furniture", "Office Supplies"], "sales": [2815.0, 1200.5, 619.5]}
)
REGIONS = pd.DataFrame(
    {"region": ["West", "East", "Central", "South"], "sales": [2410.0, 1100.0, 700.0, 425.0]}
)
STATES = pd.DataFrame(
    {"state": [f"State {i:02d}" for i in range(15)], "sales": [float(i) for i in range(1, 16)]}
)
LONG = pd.DataFrame(
    {
        "year": ["2016", "2016", "2017", "2017"],
        "region": ["West", "East", "West", "East"],
        "revenue": [1000.0, 820.0, 1410.0, 1405.0],
    }
)


def figure(df: pd.DataFrame, spec: ChartSpec) -> Any:
    """The figure JSON as the frontend reads it back."""
    data = build_figure(df, spec)
    assert data is not None
    return pio.from_json(json.dumps(data))


# --- choose_chart: one test per rule ---


def test_no_rows_is_a_table() -> None:
    assert choose_chart(MONTHLY.head(0)).type == "table"


def test_one_value_is_a_metric() -> None:
    spec = choose_chart(pd.DataFrame({"total_profit": [286397.02]}))
    assert (spec.type, spec.y, spec.title) == ("metric", ["total_profit"], "Total profit")


def test_metric_title_names_the_row() -> None:
    spec = choose_chart(pd.DataFrame({"region": ["West"], "sales": [2410.0]}))
    assert (spec.type, spec.title) == ("metric", "Sales · West")


def test_one_row_with_several_values_is_a_table() -> None:
    df = pd.DataFrame({"orders": [12], "sales": [4635.0]})
    assert choose_chart(df).type == "table"


def test_no_numeric_column_is_a_table() -> None:
    df = pd.DataFrame({"customer_name": ["Ann", "Bob"], "segment": ["Consumer", "Corporate"]})
    assert choose_chart(df).type == "table"


def test_table_hint_is_followed() -> None:
    assert choose_chart(CATEGORIES, "table").type == "table"


def test_too_many_numeric_columns_is_a_table() -> None:
    df = pd.DataFrame({"region": ["West", "East"], **{f"m{i}": [1.0, 2.0] for i in range(5)}})
    spec = choose_chart(df)
    assert spec.type == "table"
    assert "5 numeric columns" in spec.reason


def test_months_make_a_line() -> None:
    spec = choose_chart(MONTHLY)
    assert (spec.type, spec.x, spec.y, spec.series) == ("line", "month", ["revenue"], None)
    assert spec.title == "Revenue per month"


def test_period_is_recognized_by_its_values() -> None:
    df = MONTHLY.rename(columns={"month": "order_period_label"})
    assert choose_chart(df).type == "line"


def test_numeric_year_column_is_a_period_not_a_measure() -> None:
    df = pd.DataFrame({"year": [2016, 2017], "revenue": [1820.0, 2815.0]})
    spec = choose_chart(df)
    assert (spec.type, spec.x, spec.y) == ("line", "year", ["revenue"])


def test_bar_hint_on_periods_gives_bars() -> None:
    spec = choose_chart(MONTHLY, "bar")
    assert (spec.type, spec.x) == ("bar", "month")


def test_pie_hint_on_periods_still_gives_a_line() -> None:
    assert choose_chart(MONTHLY, "pie").type == "line"


def test_long_format_second_label_becomes_the_series() -> None:
    spec = choose_chart(LONG)
    assert (spec.type, spec.x, spec.series) == ("line", "year", "region")
    assert spec.title == "Revenue by region per year"


def test_too_many_lines_is_a_table() -> None:
    df = pd.DataFrame(
        {
            "year": ["2016"] * 5 + ["2017"] * 5,
            "state": [f"S{i}" for i in range(5)] * 2,
            "revenue": [float(i) for i in range(10)],
        }
    )
    assert choose_chart(df).type == "table"


def test_year_and_month_columns_put_months_on_x_and_years_as_series() -> None:
    df = pd.DataFrame(
        {
            "year": ["2016"] * 12 + ["2017"] * 12,
            "month": [f"{m:02d}" for m in range(1, 13)] * 2,
            "revenue": [float(m) for m in range(24)],
        }
    )
    spec = choose_chart(df)
    assert (spec.type, spec.x, spec.series) == ("line", "month", "year")


def test_wide_year_columns_are_two_series() -> None:
    df = pd.DataFrame(
        {"month": ["01", "02", "03"], "sales_2016": [1.0, 2.0, 3.0], "sales_2017": [2.0, 3.0, 4.0]}
    )
    spec = choose_chart(df)
    assert (spec.type, spec.y) == ("line", ["sales_2016", "sales_2017"])
    assert spec.title == "Sales 2016 and Sales 2017 per month"


def test_categories_make_vertical_bars() -> None:
    spec = choose_chart(CATEGORIES)
    assert (spec.type, spec.x, spec.orientation) == ("bar", "category", "v")
    assert spec.title == "Sales by category"


def test_many_categories_make_horizontal_bars() -> None:
    spec = choose_chart(STATES)
    assert (spec.type, spec.orientation) == ("bar", "h")


def test_too_many_categories_is_a_table() -> None:
    df = pd.DataFrame({"city": [f"C{i}" for i in range(30)], "sales": [1.0] * 30})
    assert choose_chart(df).type == "table"


def test_ids_are_neither_measures_nor_preferred_labels() -> None:
    df = pd.DataFrame(
        {"customer_id": [7, 8, 9], "customer_name": ["Ann", "Bob", "Cy"], "sales": [3.0, 2.0, 1.0]}
    )
    spec = choose_chart(df)
    assert (spec.type, spec.x, spec.y) == ("bar", "customer_name", ["sales"])


def test_pie_hint_with_three_to_six_positive_parts_is_a_pie() -> None:
    spec = choose_chart(REGIONS, "pie")
    assert (spec.type, spec.x, spec.y) == ("pie", "region", ["sales"])
    assert spec.title == "Share of sales by region"


@pytest.mark.parametrize(
    "df",
    [
        REGIONS.head(2),  # a 2-slice pie is a ratio
        pd.DataFrame({"state": [f"S{i}" for i in range(7)], "sales": [1.0] * 7}),  # too many
        REGIONS.assign(sales=[2410.0, -50.0, 700.0, 425.0]),  # a negative part
        REGIONS.assign(profit=[1.0, 2.0, 3.0, 4.0]),  # two measures
    ],
    ids=["two parts", "seven parts", "negative", "two measures"],
)
def test_pie_hint_that_does_not_fit_gives_bars(df: pd.DataFrame) -> None:
    spec = choose_chart(df, "pie")
    assert spec.type == "bar"
    if len(df) == 4 and len(df.columns) == 2:
        assert "instead of pie" in spec.reason


def test_pie_of_a_share_column_does_not_say_share_twice() -> None:
    df = REGIONS.rename(columns={"sales": "sales_share"})
    assert choose_chart(df, "pie").title == "Sales share by region"


def test_without_a_pie_hint_shares_are_bars() -> None:
    assert choose_chart(REGIONS).type == "bar"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Share of sales by region", True),
        ("What percentage of profit comes from Technology?", True),
        ("Breakdown of orders by segment", True),
        ("Break down total sales by customer segment", True),
        ("Sales by category", False),
        ("Monthly revenue trend in 2017", False),
    ],
)
def test_share_hint(question: str, expected: bool) -> None:
    assert share_hint(question) is expected


def test_label() -> None:
    assert label("sales_2016") == "Sales 2016"
    assert label("total_profit") == "Total profit"


# --- build_figure ---


def test_metric_and_table_have_no_figure() -> None:
    assert build_figure(CATEGORIES, ChartSpec(type="table")) is None
    assert build_figure(CATEGORIES, ChartSpec(type="metric", y=["sales"])) is None


def test_line_figure() -> None:
    fig = figure(MONTHLY.sample(frac=1, random_state=1), choose_chart(MONTHLY))
    (trace,) = fig.data
    assert trace.type == "scatter"
    assert list(trace.x) == MONTHS  # sorted by period whatever the row order
    assert list(trace.y) == [float(100 + m) for m in range(12)]
    assert trace.mode == "lines+markers"
    assert (trace.line.width, trace.marker.size) == (2, 8)
    assert fig.layout.showlegend is False  # one series: no legend
    assert fig.layout.hovermode == "x unified"
    assert fig.layout.xaxis.type == "category"


def test_long_lines_drop_the_markers() -> None:
    days = pd.DataFrame(
        {"order_date": [f"2017-01-{d:02d}" for d in range(1, 21)], "sales": [1.0] * 20}
    )
    (trace,) = figure(days, choose_chart(days)).data
    assert trace.mode == "lines"


def test_series_column_is_pivoted_into_one_trace_per_value() -> None:
    fig = figure(LONG, choose_chart(LONG))
    assert {trace.name: list(trace.y) for trace in fig.data} == {
        "East": [820.0, 1405.0],
        "West": [1000.0, 1410.0],
    }
    assert fig.layout.showlegend is True


def test_wide_columns_are_named_traces() -> None:
    df = pd.DataFrame({"month": ["01", "02"], "sales_2016": [1.0, 2.0], "sales_2017": [3.0, 4.0]})
    fig = figure(df, choose_chart(df))
    assert [trace.name for trace in fig.data] == ["Sales 2016", "Sales 2017"]


def test_repeated_categories_are_summed() -> None:
    df = pd.DataFrame({"segment": ["A", "B", "A"], "sales": [1.0, 2.0, 3.0]})
    (trace,) = figure(df, ChartSpec(type="bar", x="segment", y=["sales"])).data
    assert dict(zip(trace.x, trace.y, strict=True)) == {"A": 4.0, "B": 2.0}


def test_vertical_bar_figure() -> None:
    (trace,) = figure(CATEGORIES, choose_chart(CATEGORIES)).data
    assert trace.type == "bar"
    assert list(trace.x) == ["Technology", "Furniture", "Office Supplies"]  # SQL order kept
    assert list(trace.y) == [2815.0, 1200.5, 619.5]


def test_horizontal_bars_are_ranked_largest_on_top() -> None:
    fig = figure(STATES, choose_chart(STATES))
    (trace,) = fig.data
    assert trace.orientation == "h"
    assert list(trace.x) == sorted(STATES["sales"], reverse=True)
    assert trace.y[0] == "State 14"
    assert fig.layout.yaxis.autorange == "reversed"  # first category at the top


def test_pie_figure() -> None:
    shuffled = REGIONS.iloc[[3, 1, 0, 2]]
    fig = figure(shuffled, choose_chart(shuffled, "pie"))
    (trace,) = fig.data
    assert trace.type == "pie"
    assert list(trace.labels) == ["West", "East", "Central", "South"]  # largest first
    assert (trace.sort, trace.direction, trace.textinfo) == (False, "clockwise", "label+percent")
    assert fig.layout.showlegend is False  # slices are labelled directly


def test_figure_json_carries_no_colors() -> None:
    """The frontend owns the palette: the backend's JSON has no color at all."""
    for df, hint in [(MONTHLY, "auto"), (LONG, "auto"), (STATES, "auto"), (REGIONS, "pie")]:
        text = json.dumps(build_figure(df, choose_chart(df, hint)))
        assert "#" not in text
        assert "rgb" not in text


def test_figure_needs_an_x_column() -> None:
    with pytest.raises(ValueError, match="needs an x column"):
        build_figure(MONTHLY, ChartSpec(type="line", y=["revenue"]))


# --- Frontend coloring of the backend's figures ---


def test_assign_colors_follows_the_entity_then_free_slots_in_order() -> None:
    assert assign_colors(["Revenue"]) == [BLUE]
    assert assign_colors(["Profit"]) == [ORANGE]
    assert assign_colors(["Profit", "Sales"]) == [ORANGE, BLUE]
    assert assign_colors(["East", "West"]) == [BLUE, ORANGE]
    assert assign_colors(["Profit", "West", "East"]) == [ORANGE, BLUE, AQUA]


def test_color_figure_colors_lines_and_their_markers() -> None:
    fig = color_figure(figure(LONG, choose_chart(LONG)))
    assert [(t.line.color, t.marker.color) for t in fig.data] == [(BLUE, BLUE), (ORANGE, ORANGE)]


def test_color_figure_keeps_profit_orange_even_alone() -> None:
    df = CATEGORIES.rename(columns={"sales": "profit"})
    (trace,) = color_figure(figure(df, choose_chart(df))).data
    assert trace.marker.color == ORANGE


def test_color_figure_gives_pie_slices_fixed_slots_and_gaps() -> None:
    (trace,) = color_figure(figure(REGIONS, choose_chart(REGIONS, "pie"))).data
    assert list(trace.marker.colors) == [BLUE, ORANGE, AQUA, YELLOW]
    assert (trace.marker.line.color, trace.marker.line.width) == (BACKGROUND, 2)


def test_missing_combinations_are_gaps_not_zeros() -> None:
    df = pd.DataFrame(
        {
            "year": ["2016", "2017", "2017"],
            "region": ["West", "West", "East"],
            "revenue": [1.0, 2.0, 3.0],
        }
    )
    data = build_figure(df, choose_chart(df))
    assert data is not None
    text = json.dumps(data, allow_nan=False)  # NaN would not be valid JSON for the API
    assert [trace["y"] for trace in json.loads(text)["data"]] == [[None, 3.0], [1.0, 2.0]]
