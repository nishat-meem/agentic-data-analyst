"""Run validated SQL on the read-only sales connection, with a timeout and a row cap.

Used by both the agent and the dashboard. The SQL is validated again here (callers are
never trusted), parameters are always bound with `?`, a progress handler stops queries
that run too long, and `fetchmany` caps the rows. Every failure becomes a
`SQLExecutionError` whose message can be fed back to the LLM in the correction loop.
"""

import logging
import re
import sqlite3
import time
from collections.abc import Sequence
from typing import Any, Literal

from app.config import get_settings
from app.schemas.models import DatabaseSchema, QueryResult
from app.tools.sql_validator import validate_sql

logger = logging.getLogger(__name__)

ErrorKind = Literal["validation", "timeout", "blocked", "parameters", "sqlite"]
PROGRESS_STEPS = 1000  # SQLite VM instructions between timeout checks

# Words in SQLite's messages when the read-only connection refuses something.
_BLOCKED_WORDS = ("not authorized", "prohibited", "readonly", "read-only")

# Extra hints for SQLite errors the LLM can fix (matched on the lowercased message).
_SQLITE_HINTS = {
    "misuse of aggregate": "Aggregates can't be used in WHERE; use HAVING or a subquery.",
    "no such column": "Use only the columns listed in the schema.",
    "no such function": "Use only built-in SQLite functions.",
    "ambiguous column": "Prefix the column with its table name or alias.",
}

# Functions from other SQL dialects that small models often write, with the SQLite way.
_DAYS_BETWEEN = "For days between two dates use julianday(end_date) - julianday(start_date)."
FUNCTION_REPLACEMENTS = {
    "datediff": _DAYS_BETWEEN,
    "date_diff": _DAYS_BETWEEN,
    "timestampdiff": _DAYS_BETWEEN,
    "year": "For the year use strftime('%Y', date_column).",
    "month": "For the month use strftime('%m', date_column), or '%Y-%m' for year-month.",
    "day": "For the day use strftime('%d', date_column).",
    "date_trunc": "For months use strftime('%Y-%m', date_column).",
    "extract": "Use strftime() to take parts of a date.",
    "now": "For today use date('now').",
    "getdate": "For today use date('now').",
    "concat": "Join text with the || operator.",
    "len": "Use length(text).",
    "isnull": "Use IFNULL(x, default) or COALESCE(x, default).",
}
_NO_SUCH_FUNCTION = re.compile(r"no such function: (\w+)", re.IGNORECASE)


class SQLExecutionError(Exception):
    """The query was refused or failed. `message` is safe to show to the LLM and the user."""

    def __init__(self, message: str, kind: ErrorKind) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind


def execute_sql(
    sql: str,
    conn: sqlite3.Connection,
    schema: DatabaseSchema,
    params: Sequence[Any] | None = None,
    *,
    timeout_seconds: float | None = None,
    max_rows: int | None = None,
) -> QueryResult:
    """Validate and run one SELECT. `conn` must come from `get_readonly_connection`.

    `params` are bound to `?` placeholders, never formatted into the SQL string.
    `timeout_seconds` and `max_rows` default to the settings.
    """
    settings = get_settings()
    timeout = settings.sql_timeout_seconds if timeout_seconds is None else timeout_seconds
    limit = settings.sql_max_rows if max_rows is None else max_rows
    if isinstance(params, str | bytes):
        raise TypeError("params must be a sequence of values, not a single string")

    validation = validate_sql(sql, schema)
    if not validation.is_valid:
        raise SQLExecutionError(" ".join(validation.errors), "validation")

    started = time.perf_counter()
    timed_out = False

    def check_deadline() -> int:
        nonlocal timed_out
        timed_out = time.perf_counter() - started > timeout
        return 1 if timed_out else 0  # non-zero makes SQLite interrupt the query

    conn.set_progress_handler(check_deadline, PROGRESS_STEPS)
    try:
        cursor = conn.execute(sql, tuple(params or ()))
        try:
            fetched = cursor.fetchmany(limit + 1)
            columns = [d[0] for d in cursor.description or ()]
        finally:
            cursor.close()
    except sqlite3.Error as exc:
        raise _to_execution_error(exc, timed_out, timeout) from exc
    finally:
        conn.set_progress_handler(None, 0)

    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    truncated = len(fetched) > limit
    rows = [[_plain(v) for v in row] for row in fetched[:limit]]
    logger.debug("SQL ran in %.1f ms, %d rows (truncated=%s)", duration_ms, len(rows), truncated)
    return QueryResult(
        columns=_unique_names(columns),
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        duration_ms=duration_ms,
    )


def _to_execution_error(exc: sqlite3.Error, timed_out: bool, timeout: float) -> SQLExecutionError:
    text = str(exc)
    lowered = text.lower()
    if timed_out:
        logger.warning("SQL query stopped after the %.1f s timeout", timeout)
        return SQLExecutionError(
            f"The query took longer than {timeout:g} s and was stopped. "
            "Simplify it: filter earlier, aggregate, and avoid cross joins.",
            "timeout",
        )
    if any(word in lowered for word in _BLOCKED_WORDS):
        return SQLExecutionError(
            "The query was blocked by the read-only connection. Only SELECT is allowed.",
            "blocked",
        )
    if "binding" in lowered or "parameter" in lowered:
        return SQLExecutionError(f"Query parameters don't match the SQL: {text}", "parameters")
    hint = next((h for key, h in _SQLITE_HINTS.items() if key in lowered), "")
    if match := _NO_SUCH_FUNCTION.search(text):
        hint = FUNCTION_REPLACEMENTS.get(match.group(1).lower(), hint)
    return SQLExecutionError(f"SQLite error: {text}. {hint}".strip(), "sqlite")


def _unique_names(columns: list[str]) -> list[str]:
    """Make duplicate column names unique (`order_id`, `order_id_2`) for DataFrames/JSON."""
    seen: dict[str, int] = {}
    result = []
    for name in columns:
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return result


def _plain(value: Any) -> Any:
    """SQLite values are already JSON-friendly except BLOBs, which become hex text."""
    return value.hex() if isinstance(value, bytes) else value
