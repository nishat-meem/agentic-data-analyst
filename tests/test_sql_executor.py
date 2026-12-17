"""SQL executor on the fixture DB (sales 4635; 2016: 1820, 2017: 2815; West 2410;
30 order lines, 14 orders; see tests/test_build_database.py)."""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from app.database.connection import get_readonly_connection
from app.schemas.models import DatabaseSchema, QueryResult, ValidationResult
from app.tools import sql_executor
from app.tools.schema_tool import get_schema
from app.tools.sql_executor import SQLExecutionError, execute_sql

ENDLESS = (
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) AS c FROM n"
)
REVENUE_BY_YEAR = (
    "SELECT strftime('%Y', o.order_date) AS year, SUM(oi.sales) AS revenue "
    "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
    "GROUP BY year ORDER BY year"
)


@pytest.fixture(scope="module")
def schema(sample_db: Path) -> DatabaseSchema:
    return get_schema(sample_db)


@pytest.fixture
def conn(sample_db: Path) -> Iterator[sqlite3.Connection]:
    with closing(get_readonly_connection(sample_db)) as connection:
        yield connection


def run(
    sql: str, conn: sqlite3.Connection, schema: DatabaseSchema, *params, **kwargs
) -> QueryResult:
    return execute_sql(sql, conn, schema, list(params) or None, **kwargs)


# --- Results ---


def test_returns_columns_rows_and_timing(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    result = run(REVENUE_BY_YEAR, conn, schema)

    assert result.columns == ["year", "revenue"]
    assert result.rows == [["2016", 1820.0], ["2017", 2815.0]]
    assert result.row_count == 2
    assert result.truncated is False
    assert result.duration_ms >= 0


def test_to_dataframe(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    df = run(REVENUE_BY_YEAR, conn, schema).to_dataframe()

    assert list(df.columns) == ["year", "revenue"]
    assert df["revenue"].sum() == 4635.0
    assert df.loc[df["year"] == "2017", "revenue"].item() == 2815.0


def test_empty_result_keeps_column_names(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    result = run("SELECT order_id FROM orders WHERE order_date < '2000-01-01'", conn, schema)

    assert result.columns == ["order_id"]
    assert result.rows == [] and result.row_count == 0
    assert result.to_dataframe().empty


def test_duplicate_column_names_are_made_unique(
    conn: sqlite3.Connection, schema: DatabaseSchema
) -> None:
    result = run(
        "SELECT o.order_id, oi.order_id FROM orders o "
        "JOIN order_items oi ON oi.order_id = o.order_id LIMIT 1",
        conn,
        schema,
    )

    assert result.columns == ["order_id", "order_id_2"]


def test_result_is_json_serializable(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    result = run("SELECT X'CAFE' AS blob, NULL AS missing, 1.5 AS num", conn, schema)

    assert result.rows == [["cafe", None, 1.5]]
    assert '"rows":[["cafe",null,1.5]]' in result.model_dump_json()


# --- Bound parameters ---


def test_bound_parameters(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    result = run(
        "SELECT SUM(oi.sales) AS revenue FROM order_items oi "
        "JOIN orders o ON o.order_id = oi.order_id "
        "JOIN locations l ON l.location_id = o.location_id WHERE l.region = ?",
        conn,
        schema,
        "West",
    )

    assert result.rows == [[2410.0]]


def test_parameters_are_data_not_sql(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    sql = "SELECT COUNT(*) AS n FROM customers WHERE customer_id = ?"

    assert run(sql, conn, schema, "AA-10001").rows == [[1]]
    assert run(sql, conn, schema, "AA-10001' OR '1'='1").rows == [[0]]


def test_wrong_number_of_parameters(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    with pytest.raises(SQLExecutionError) as info:
        run("SELECT * FROM orders WHERE order_id = ? AND customer_id = ?", conn, schema, "x")

    assert info.value.kind == "parameters"
    assert "bindings" in info.value.message


def test_a_bare_string_is_not_accepted_as_params(
    conn: sqlite3.Connection, schema: DatabaseSchema
) -> None:
    with pytest.raises(TypeError):
        execute_sql("SELECT * FROM orders WHERE order_id = ?", conn, schema, "CA-2016-100001")


# --- Row cap ---


@pytest.mark.parametrize(
    ("max_rows", "returned", "truncated"),
    [(5, 5, True), (29, 29, True), (30, 30, False), (1000, 30, False)],
)
def test_row_cap_and_truncation_flag(
    conn: sqlite3.Connection, schema: DatabaseSchema, max_rows: int, returned: int, truncated: bool
) -> None:
    result = run("SELECT row_id FROM order_items ORDER BY row_id", conn, schema, max_rows=max_rows)

    assert result.row_count == returned == len(result.rows)
    assert result.truncated is truncated
    assert result.rows[0] == [1]


def test_row_cap_defaults_to_settings(
    conn: sqlite3.Connection, schema: DatabaseSchema, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = sql_executor.get_settings()
    monkeypatch.setattr(settings, "sql_max_rows", 3)

    result = run("SELECT row_id FROM order_items", conn, schema)

    assert result.row_count == 3 and result.truncated


# --- Timeout ---


def test_slow_query_hits_the_timeout(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    started = time.perf_counter()
    with pytest.raises(SQLExecutionError) as info:
        run(ENDLESS, conn, schema, timeout_seconds=0.2)

    assert info.value.kind == "timeout"
    assert "longer than 0.2 s" in info.value.message
    assert time.perf_counter() - started < 3


def test_connection_is_usable_after_a_timeout(
    conn: sqlite3.Connection, schema: DatabaseSchema
) -> None:
    with pytest.raises(SQLExecutionError):
        run(ENDLESS, conn, schema, timeout_seconds=0.05)

    assert run(REVENUE_BY_YEAR, conn, schema).row_count == 2
    # The progress handler is removed afterwards: a slower direct query isn't interrupted.
    (count,) = conn.execute(
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 300000) "
        "SELECT COUNT(*) FROM n"
    ).fetchone()
    assert count == 300000


# --- Validation and safety ---


@pytest.mark.parametrize(
    "sql",
    ["DROP TABLE orders", "SELECT 1; DELETE FROM orders", "SELECT * FROM sqlite_master"],
)
def test_sql_is_validated_again(conn: sqlite3.Connection, schema: DatabaseSchema, sql: str) -> None:
    with pytest.raises(SQLExecutionError) as info:
        run(sql, conn, schema)

    assert info.value.kind == "validation"


def test_validation_errors_reach_the_caller(
    conn: sqlite3.Connection, schema: DatabaseSchema
) -> None:
    with pytest.raises(SQLExecutionError) as info:
        run("SELECT SUM(revenue) FROM order_items", conn, schema)

    assert "Unknown column `revenue`" in info.value.message


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "DROP TABLE customers",
        "INSERT INTO customers VALUES ('ZZ-1', 'Mallory', 'Consumer')",
        "SELECT name FROM sqlite_master",
        "PRAGMA query_only = OFF",
    ],
)
def test_writes_are_blocked_even_when_the_validator_is_bypassed(
    conn: sqlite3.Connection,
    schema: DatabaseSchema,
    sample_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    sql: str,
) -> None:
    before = sample_db.read_bytes()
    monkeypatch.setattr(sql_executor, "validate_sql", lambda *_: ValidationResult(is_valid=True))

    with pytest.raises(SQLExecutionError) as info:
        run(sql, conn, schema)

    assert info.value.kind == "blocked"
    assert sample_db.read_bytes() == before


def test_runtime_sqlite_errors_get_a_hint(conn: sqlite3.Connection, schema: DatabaseSchema) -> None:
    with pytest.raises(SQLExecutionError) as info:
        run("SELECT SUM(sales) AS r FROM order_items WHERE SUM(sales) > 1", conn, schema)

    assert info.value.kind == "sqlite"
    assert "misuse of aggregate" in info.value.message
    assert "use HAVING" in info.value.message


@pytest.mark.parametrize(
    ("function", "replacement"),
    [
        ("DATEDIFF(o.ship_date, o.order_date)", "julianday(end_date) - julianday(start_date)"),
        ("YEAR(o.order_date)", "strftime('%Y', date_column)"),
    ],
)
def test_unknown_functions_get_the_sqlite_replacement(
    function: str, replacement: str, conn: sqlite3.Connection, schema: DatabaseSchema
) -> None:
    """The correction loop only works if the error says exactly what to write instead."""
    with pytest.raises(SQLExecutionError) as info:
        run(f"SELECT {function} AS x FROM orders o", conn, schema)

    assert info.value.kind == "sqlite"
    assert "no such function" in info.value.message
    assert replacement in info.value.message
