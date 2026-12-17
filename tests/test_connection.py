"""The read-only sales DB connection: reads work, every kind of write or escape is refused.

Uses the session-wide `sample_db` fixture; the last test checks the file is unchanged.
"""

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from app.database.connection import DatabaseNotFoundError, get_readonly_connection


@pytest.fixture
def conn(sample_db: Path) -> Iterator[sqlite3.Connection]:
    with closing(get_readonly_connection(sample_db)) as connection:
        yield connection


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_select_with_joins_functions_and_dates_works(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT strftime('%Y', o.order_date) AS year, ROUND(SUM(oi.sales), 2) AS revenue
        FROM order_items oi JOIN orders o ON o.order_id = oi.order_id
        GROUP BY year ORDER BY year
        """
    ).fetchall()

    assert rows == [("2016", 1820.0), ("2017", 2815.0)]


def test_cte_and_recursive_cte_work(conn: sqlite3.Connection) -> None:
    sql = """
        WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 3),
             regions AS (SELECT DISTINCT region FROM locations)
        SELECT (SELECT SUM(x) FROM n), (SELECT COUNT(*) FROM regions)
    """
    assert conn.execute(sql).fetchone() == (6, 4)


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO customers VALUES ('ZZ-1', 'Mallory', 'Consumer')",
        "UPDATE order_items SET sales = 0",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE evil (x)",
        "CREATE TEMP TABLE scratch (x)",
        "ALTER TABLE customers ADD COLUMN note TEXT",
        "CREATE INDEX idx_evil ON customers (segment)",
        "PRAGMA query_only = OFF",
        "PRAGMA writable_schema = ON",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE ':memory:' AS other",
        "SELECT name FROM sqlite_master",
        "SELECT * FROM sqlite_schema",
        "SELECT * FROM pragma_table_info('orders')",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "BEGIN IMMEDIATE",
    ],
)
def test_writes_pragmas_and_internal_tables_are_refused(conn: sqlite3.Connection, sql: str) -> None:
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(sql).fetchall()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO customers VALUES ('ZZ-1', 'Mallory', 'Consumer')",
        "DROP TABLE orders",
        "CREATE TEMP TABLE scratch (x)",
    ],
)
def test_writes_fail_even_without_the_authorizer(conn: sqlite3.Connection, sql: str) -> None:
    """Defense in depth: mode=ro + query_only still block writes if the authorizer is gone."""
    conn.set_authorizer(None)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(sql)


def test_metadata_mode_allows_only_read_only_schema_pragmas(sample_db: Path) -> None:
    with closing(get_readonly_connection(sample_db, allow_metadata=True)) as conn:
        assert conn.execute("PRAGMA query_only").fetchone() == (1,)
        assert len(conn.execute("PRAGMA table_info(orders)").fetchall()) == 6
        assert len(conn.execute("PRAGMA foreign_key_list(orders)").fetchall()) == 2
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()

        for sql in ("PRAGMA query_only = OFF", "PRAGMA writable_schema = ON", "DELETE FROM orders"):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(sql)


def test_missing_database_gives_a_clear_error_and_creates_nothing(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"

    with pytest.raises(DatabaseNotFoundError, match="python -m scripts.build_database"):
        get_readonly_connection(missing)
    assert not missing.exists()


def test_path_with_spaces_works(tmp_path: Path, sample_db: Path) -> None:
    spaced = tmp_path / "folder with spaces" / "sales copy.db"
    spaced.parent.mkdir()
    spaced.write_bytes(sample_db.read_bytes())

    with closing(get_readonly_connection(spaced)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone() == (14,)


def test_database_file_is_unchanged_after_attack_attempts(sample_db: Path) -> None:
    before = _sha256(sample_db)
    attacks = ["DELETE FROM order_items", "DROP TABLE customers", "PRAGMA query_only = OFF"]

    with closing(get_readonly_connection(sample_db)) as conn:
        for sql in attacks:
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(sql)

    assert _sha256(sample_db) == before
