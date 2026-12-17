"""Predefined, parameterized SQL for the dashboard cards and filter options (no LLM).

Safety: each card's SQL is assembled only from the constant fragments in this module;
filter values are always bound parameters (`?`), checked against the allowed options
first. Everything runs through `execute_sql`, which validates the SQL again.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from app.schemas.models import (
    ALL,
    DashboardCard,
    DashboardFilters,
    DashboardResponse,
    DatabaseSchema,
    FilterOptions,
)
from app.tools.sql_executor import execute_sql


class InvalidFilterError(ValueError):
    """A filter value isn't one of the allowed options (the API turns this into a 422)."""


# --- Filter options ---

DATE_RANGE_SQL = "SELECT MIN(order_date) AS min_date, MAX(order_date) AS max_date FROM orders"
REGIONS_SQL = "SELECT DISTINCT region FROM locations ORDER BY region"
CATEGORIES_SQL = "SELECT DISTINCT category FROM products ORDER BY category"


def load_filter_options(conn: sqlite3.Connection, schema: DatabaseSchema) -> FilterOptions:
    ((low, high),) = execute_sql(DATE_RANGE_SQL, conn, schema).rows
    if low is None:
        raise InvalidFilterError("The database has no orders.")
    min_date, max_date = date.fromisoformat(low), date.fromisoformat(high)
    return FilterOptions(
        min_date=min_date,
        max_date=max_date,
        years=list(range(min_date.year, max_date.year + 1)),
        regions=[r[0] for r in execute_sql(REGIONS_SQL, conn, schema).rows],
        categories=[r[0] for r in execute_sql(CATEGORIES_SQL, conn, schema).rows],
    )


def _date_bounds(options: FilterOptions) -> tuple[date, date]:
    """Allowed dates: whole calendar years of the data (so year presets are full years)."""
    return date(options.min_date.year, 1, 1), date(options.max_date.year, 12, 31)


def resolve_filters(
    options: FilterOptions,
    start: date | None = None,
    end: date | None = None,
    region: str | None = None,
    category: str | None = None,
) -> DashboardFilters:
    """Fill defaults (the full data range, All) and reject values outside the options."""
    start = start or options.min_date
    end = end or options.max_date
    low, high = _date_bounds(options)
    if start > end:
        raise InvalidFilterError(f"start ({start}) must be on or before end ({end}).")
    if start < low or end > high:
        raise InvalidFilterError(f"Dates must be between {low} and {high}.")
    region = region or ALL
    category = category or ALL
    for label, value, allowed in (
        ("region", region, options.regions),
        ("category", category, options.categories),
    ):
        if value != ALL and value not in allowed:
            choices = ", ".join([ALL, *allowed])
            raise InvalidFilterError(f"Unknown {label} '{value}'. Choose one of: {choices}.")
    return DashboardFilters(start=start, end=end, region=region, category=category)


# --- Comparison period for the revenue card ---


def _is_whole_years(start: date, end: date) -> bool:
    return (start.month, start.day) == (1, 1) and (end.month, end.day) == (12, 31)


def previous_period(filters: DashboardFilters, options: FilterOptions) -> tuple[date, date] | None:
    """The period of the same length just before the filter range, if the data covers it.

    Whole calendar years compare with the previous calendar years (2017 → 2016); any other
    range compares with the same number of days immediately before it.
    """
    start, end = filters.start, filters.end
    if _is_whole_years(start, end):
        years = end.year - start.year + 1
        previous = (date(start.year - years, 1, 1), date(end.year - years, 12, 31))
    else:
        days = (end - start).days + 1
        previous = (start - timedelta(days=days), start - timedelta(days=1))
    return previous if previous[0] >= _date_bounds(options)[0] else None


def _period_label(start: date, end: date) -> str:
    if _is_whole_years(start, end):
        return str(start.year) if start.year == end.year else f"{start.year}–{end.year}"
    return f"{start} to {end}"


# --- Card SQL (constant fragments only) ---


def _scope(filters: DashboardFilters, *, products: bool = False) -> str:
    """FROM + WHERE shared by every card. Placeholders only, values come from `_params`."""
    lines = ["FROM order_items oi", "JOIN orders o ON o.order_id = oi.order_id"]
    where = ["o.order_date BETWEEN ? AND ?"]
    if filters.region != ALL:
        lines.append("JOIN locations l ON l.location_id = o.location_id")
        where.append("l.region = ?")
    if products or filters.category != ALL:
        lines.append("JOIN products p ON p.product_id = oi.product_id")
    if filters.category != ALL:
        where.append("p.category = ?")
    return "\n".join(lines) + "\nWHERE " + "\n  AND ".join(where)


def _params(filters: DashboardFilters, *, from_date: date) -> list[Any]:
    """Bound values in the same order as the placeholders `_scope` writes."""
    params: list[Any] = [from_date.isoformat(), filters.end.isoformat()]
    if filters.region != ALL:
        params.append(filters.region)
    if filters.category != ALL:
        params.append(filters.category)
    return params


@dataclass(frozen=True)
class CardQuery:
    sql: str
    params: list[Any]
    note: str | None = None


def total_revenue_query(filters: DashboardFilters, options: FilterOptions) -> CardQuery:
    previous = previous_period(filters, options)
    # Without an earlier period, "before start" matches no rows → previous_revenue is NULL.
    from_date = previous[0] if previous else filters.start
    start = filters.start.isoformat()
    sql = (
        "SELECT revenue, previous_revenue,\n"
        "  ROUND(100.0 * (revenue - previous_revenue) / previous_revenue, 1) AS change_pct\n"
        "FROM (\n"
        "SELECT\n"
        "  ROUND(SUM(CASE WHEN o.order_date >= ? THEN oi.sales ELSE 0 END), 2) AS revenue,\n"
        "  ROUND(SUM(CASE WHEN o.order_date < ? THEN oi.sales END), 2) AS previous_revenue\n"
        f"{_scope(filters)}\n"
        ") AS t"
    )
    note = f"vs {_period_label(*previous)}" if previous else "No earlier period to compare"
    return CardQuery(sql, [start, start, *_params(filters, from_date=from_date)], note)


def profitability_query(filters: DashboardFilters, _options: FilterOptions) -> CardQuery:
    sql = (
        "SELECT ROUND(SUM(oi.profit), 2) AS profit,\n"
        "  ROUND(100.0 * SUM(oi.profit) / SUM(oi.sales), 1) AS margin_pct,\n"
        "  ROUND(100.0 * AVG(oi.discount), 1) AS avg_discount_pct\n"
        f"{_scope(filters)}"
    )
    return CardQuery(sql, _params(filters, from_date=filters.start))


def orders_query(filters: DashboardFilters, _options: FilterOptions) -> CardQuery:
    sql = (
        "SELECT COUNT(DISTINCT o.order_id) AS orders,\n"
        "  ROUND(SUM(oi.sales), 2) AS revenue,\n"
        "  ROUND(SUM(oi.sales) / COUNT(DISTINCT o.order_id), 2) AS avg_order_value\n"
        f"{_scope(filters)}"
    )
    return CardQuery(sql, _params(filters, from_date=filters.start))


def revenue_trend_query(filters: DashboardFilters, _options: FilterOptions) -> CardQuery:
    sql = (
        "SELECT strftime('%Y-%m', o.order_date) AS month,\n"
        "  ROUND(SUM(oi.sales), 2) AS revenue,\n"
        "  ROUND(SUM(oi.profit), 2) AS profit\n"
        f"{_scope(filters)}\n"
        "GROUP BY month\nORDER BY month"
    )
    return CardQuery(sql, _params(filters, from_date=filters.start))


def revenue_by_category_query(filters: DashboardFilters, _options: FilterOptions) -> CardQuery:
    sql = (
        "SELECT p.category, ROUND(SUM(oi.sales), 2) AS revenue\n"
        f"{_scope(filters, products=True)}\n"
        "GROUP BY p.category\nORDER BY revenue DESC"
    )
    return CardQuery(sql, _params(filters, from_date=filters.start))


QueryBuilder = Callable[[DashboardFilters, FilterOptions], CardQuery]
CARDS: list[tuple[str, str, str, QueryBuilder]] = [
    ("total_revenue", "Total revenue", "kpi", total_revenue_query),
    ("profitability", "Profitability", "kpi", profitability_query),
    ("orders", "Orders summary", "kpi", orders_query),
    ("revenue_trend", "Revenue trend", "line", revenue_trend_query),
    ("revenue_by_category", "Revenue by category", "bar", revenue_by_category_query),
]


def build_dashboard(
    conn: sqlite3.Connection,
    schema: DatabaseSchema,
    filters: DashboardFilters,
    options: FilterOptions,
) -> DashboardResponse:
    cards = []
    for card_id, title, kind, builder in CARDS:
        query = builder(filters, options)
        result = execute_sql(query.sql, conn, schema, query.params)
        cards.append(
            DashboardCard(
                id=card_id,
                title=title,
                kind=kind,
                columns=result.columns,
                rows=result.rows,
                sql=query.sql,
                params=query.params,
                row_count=result.row_count,
                duration_ms=result.duration_ms,
                note=query.note,
            )
        )
    return DashboardResponse(filters=filters, options=options, cards=cards)
