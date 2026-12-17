"""Chart choice and figure building for agent answers.

`choose_chart(df, hint)` picks a chart by fixed rules; the LLM's hint (from `AnalysisPlan`)
is followed only where it fits the data. `build_figure(df, spec)` returns Plotly figure
JSON with the structure, marks and hover formats, but **no colors**: the frontend owns the
palette (`frontend/components/charts.py`) and colors the figure when it renders it, so
color follows the entity (revenue blue, profit orange) in every chart.

Rules, in order:
- no rows, or more than one row without exactly one number → table; one value → metric
- a period column (year, month, date) with 2+ periods + numbers → line; with two period
  columns (year, month) the finer one is the x axis and the other the series
- a category column + numbers → bar (horizontal above 10 categories); pie only when hinted
  (the agent passes a pie hint only when the question asks for shares),
  for one series of 3 to 6 positive parts, one row each
- anything else (no numbers, too many series or categories) → table
"""

import json
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app.schemas.models import ChartHint, ChartSpec
from app.tools.analysis_tool import is_numeric

MAX_SERIES = 4  # more series than this can't be told apart in the narrow panel
MAX_BAR_CATEGORIES = 25
HORIZONTAL_ABOVE = 10  # more categories than this → horizontal bars
PIE_PARTS = range(3, 7)  # a 2-slice pie is a ratio; more than 6 slices can't be compared
MARKERS_UP_TO = 12  # line points get dots up to this many periods
LINE_WIDTH = 2
MARKER_SIZE = 8
VALUE_FORMAT = ",.2~f"  # 1,234.5 / 1,820 (d3-format; trailing zeros trimmed)

_PERIOD_NAMES = {"year", "month", "quarter", "week", "day", "date", "period"}
_PERIOD_VALUE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")  # 2016 / 2016-03 / 2016-03-15
_SHARE_WORDS = re.compile(
    r"\b(share|shares|proportion|percentage of|percent of|break\s*down|split|composition)\b",
    re.IGNORECASE,
)
_SHARE_COLUMN = re.compile(r"share|pct|percent", re.IGNORECASE)


def share_hint(question: str) -> bool:
    """The question asks for parts of a whole (used when no LLM hint is available)."""
    return bool(_SHARE_WORDS.search(question))


def label(column: str) -> str:
    """'sales_2016' → 'Sales 2016'."""
    return column.replace("_", " ").strip().capitalize()


def _is_id(column: str) -> bool:
    name = column.lower()
    return name == "id" or name.endswith("_id")


def _is_period(column: str, values: pd.Series) -> bool:
    name = column.lower()
    if name in _PERIOD_NAMES or name.endswith(("_date", "_month", "_year", "_period")):
        return True
    present = values.dropna()
    return (
        not is_numeric(values)
        and not present.empty
        and bool(present.astype(str).str.match(_PERIOD_VALUE).all())
    )


def _table(reason: str) -> ChartSpec:
    return ChartSpec(type="table", reason=reason)


def choose_chart(df: pd.DataFrame, hint: ChartHint = "auto") -> ChartSpec:
    if df.empty:
        return _table("no rows")
    columns = [str(c) for c in df.columns]
    periods = [c for c in columns if _is_period(c, df[c]) and df[c].nunique() > 1]
    numbers = [c for c in columns if c not in periods and is_numeric(df[c]) and not _is_id(c)]
    texts = [c for c in columns if c not in periods and c not in numbers]
    labels = [c for c in texts if not _is_id(c)] or texts  # ids only if nothing better

    if len(df) == 1:
        if len(numbers) != 1:
            return _table("one row with several values")
        row_label = f" · {df[labels[0]].iloc[0]}" if labels else ""
        return ChartSpec(
            type="metric", y=numbers, title=label(numbers[0]) + row_label, reason="one value"
        )
    if not numbers:
        return _table("no numeric column")
    if hint == "table":
        return _table("the planner chose a table")
    if len(numbers) > MAX_SERIES:
        return _table(f"{len(numbers)} numeric columns are too many series")

    if periods:  # the finest period is the x axis; a coarser one (year) can be the series
        x, *coarser = sorted(periods, key=lambda c: df[c].nunique(), reverse=True)
        return _period_chart(df, x, numbers, coarser + labels, hint)
    if labels:
        return _category_chart(df, labels, numbers, hint)
    return _table("no label column")


def _series_column(df: pd.DataFrame, candidates: list[str], numbers: list[str]) -> str | None:
    """Long format (e.g. year, region, revenue): a second label column becomes the series."""
    if len(numbers) == 1 and candidates:
        return candidates[0]
    return None


def _period_chart(
    df: pd.DataFrame, x: str, numbers: list[str], labels: list[str], hint: ChartHint
) -> ChartSpec:
    series = _series_column(df, labels, numbers)
    if series and df[series].nunique() > MAX_SERIES:
        return _table(f"{df[series].nunique()} {series} values are too many lines")
    kind = "bar" if hint == "bar" else "line"
    names = " and ".join(label(y) for y in numbers)
    by = f" by {label(series).lower()}" if series else ""
    return ChartSpec(
        type=kind,
        x=x,
        y=numbers,
        series=series,
        title=f"{names}{by} per {label(x).lower()}",
        reason=f"{label(x).lower()} is a period" + (" (bar as hinted)" if kind == "bar" else ""),
    )


def _category_chart(
    df: pd.DataFrame, labels: list[str], numbers: list[str], hint: ChartHint
) -> ChartSpec:
    x = labels[0]
    series = _series_column(df, labels[1:], numbers)
    if series and df[series].nunique() > MAX_SERIES:
        return _table(f"{df[series].nunique()} {series} values are too many series")
    categories = df[x].nunique()
    if categories > MAX_BAR_CATEGORIES:
        return _table(f"{categories} categories are too many to chart")
    names = " and ".join(label(y) for y in numbers)

    if hint == "pie":
        y = numbers[0]
        fits = (
            len(numbers) == 1
            and series is None
            and categories in PIE_PARTS
            and categories == len(df)
            and bool((df[y] > 0).all())
        )
        if fits:
            measure = label(y).lower()
            if not _SHARE_COLUMN.search(y):  # "sales_share" is a share already
                measure = f"share of {measure}"
            return ChartSpec(
                type="pie", x=x, y=[y], title=f"{measure.capitalize()} by {label(x).lower()}",
                reason="shares of one whole",
            )  # fmt: skip
        reason = "bar instead of pie: a pie needs one series of 3 to 6 positive parts"
    else:
        reason = f"compares {categories} {label(x).lower()} values"
    orientation = "h" if categories > HORIZONTAL_ABOVE else "v"
    by = f" and {label(series).lower()}" if series else ""
    return ChartSpec(
        type="bar",
        x=x,
        y=numbers,
        series=series,
        orientation=orientation,
        title=f"{names} by {label(x).lower()}{by}",
        reason=reason,
    )


# --- Figures ---


def _traces(df: pd.DataFrame, spec: ChartSpec) -> list[tuple[str, pd.Series]]:
    """(name, values indexed by x) for each series, repeated x values summed."""
    if spec.x is None:
        raise ValueError(f"A {spec.type} chart needs an x column.")
    if spec.series:
        y = spec.y[0]
        pivot = df.pivot_table(index=spec.x, columns=spec.series, values=y, aggfunc="sum")
        return [(str(name), pivot[name]) for name in pivot.columns]
    grouped = df.groupby(spec.x, sort=False)[spec.y].sum()
    return [(label(y), grouped[y]) for y in spec.y]


def _line(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    fig = go.Figure()
    for name, values in _traces(df, spec):
        values = values.sort_index()
        fig.add_scatter(
            x=[str(x) for x in values.index],
            y=values.tolist(),
            name=name,
            mode="lines+markers" if len(values) <= MARKERS_UP_TO else "lines",
            line={"width": LINE_WIDTH},
            marker={"size": MARKER_SIZE},
            connectgaps=False,
            hovertemplate=f"%{{y:{VALUE_FORMAT}}}",
        )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(type="category", title_text=label(spec.x or ""))
    return fig


def _bar(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    fig = go.Figure()
    traces = _traces(df, spec)
    horizontal = spec.orientation == "h"
    if horizontal and len(traces) == 1:  # ranked: largest on top
        name, values = traces[0]
        traces = [(name, values.sort_values(ascending=False))]
    for name, values in traces:
        categories = [str(c) for c in values.index]
        fig.add_bar(
            x=values.tolist() if horizontal else categories,
            y=categories if horizontal else values.tolist(),
            name=name,
            orientation=spec.orientation,
            hovertemplate=(
                f"%{{y}}: %{{x:{VALUE_FORMAT}}}<extra>{name}</extra>"
                if horizontal
                else f"%{{x}}: %{{y:{VALUE_FORMAT}}}<extra>{name}</extra>"
            ),
        )
    fig.update_layout(barmode="group")
    if horizontal:
        fig.update_yaxes(type="category", autorange="reversed")
    else:
        fig.update_xaxes(type="category")
    return fig


def _pie(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    _, values = _traces(df, spec)[0]
    values = values.sort_values(ascending=False)
    return go.Figure(
        go.Pie(
            labels=[str(c) for c in values.index],
            values=values.tolist(),
            sort=False,  # already largest first
            direction="clockwise",  # from 12 o'clock, largest first
            textinfo="label+percent",
            hovertemplate=f"%{{label}}: %{{value:{VALUE_FORMAT}}} (%{{percent}})<extra></extra>",
            showlegend=False,  # slices are labelled directly
        )
    )


_BUILDERS = {"line": _line, "bar": _bar, "pie": _pie}


def build_figure(df: pd.DataFrame, spec: ChartSpec) -> dict[str, Any] | None:
    """Plotly figure JSON for line, bar and pie; None for metric and table."""
    builder = _BUILDERS.get(spec.type)
    if builder is None:
        return None
    fig = builder(df, spec)
    # One series needs no legend; pie slices are labelled directly.
    fig.update_layout(template="none", showlegend=len(fig.data) > 1 and spec.type != "pie")
    return json.loads(fig.to_json())
