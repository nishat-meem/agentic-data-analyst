"""Query history in `data/app.db`: every question the API answered, newest first.

This is the app's own writable database, separate from the read-only sales database
(safety rule 7). Each row keeps a few columns for the list view and the full reply as JSON
(`result_json`), so a past answer can be shown again with its SQL, rows, chart and trace.
"""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from app.schemas.models import AnalystResult, HistoryEntry, HistoryItem

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,          -- ISO 8601, UTC
    question TEXT NOT NULL,
    status TEXT NOT NULL,
    sql TEXT,
    answer TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    result_json TEXT NOT NULL          -- the full AnalystResult
)
"""
LIST_COLUMNS = "id, created_at, question, status, row_count, latency_ms"
BUSY_TIMEOUT_SECONDS = 5.0  # wait this long for another writer before failing


class QueryHistory:
    """Read and write `query_history`. The table is created on first use (and at startup)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._ready = False

    def init(self) -> None:
        """Create the folder and the table if they don't exist yet."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=BUSY_TIMEOUT_SECONDS)) as conn:
            conn.execute(SCHEMA)
        self._ready = True

    def _connect(self) -> sqlite3.Connection:
        if not self._ready:
            self.init()
        conn = sqlite3.connect(self.db_path, timeout=BUSY_TIMEOUT_SECONDS)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, result: AnalystResult, created_at: datetime | None = None) -> int:
        """Save one reply; returns its id."""
        when = (created_at or datetime.now(UTC)).astimezone(UTC)
        with closing(self._connect()) as conn, conn:  # `with conn` commits
            cursor = conn.execute(
                "INSERT INTO query_history "
                "(created_at, question, status, sql, answer, row_count, latency_ms, result_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    when.isoformat(timespec="seconds"),
                    result.question,
                    result.status,
                    result.sql,
                    result.answer,
                    result.row_count,
                    result.latency_ms,
                    result.model_dump_json(),
                ),
            )
            return int(cursor.lastrowid or 0)

    def list_recent(self, limit: int) -> list[HistoryItem]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {LIST_COLUMNS} FROM query_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [HistoryItem.model_validate(dict(row)) for row in rows]

    def get(self, entry_id: int) -> HistoryEntry | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                f"SELECT {LIST_COLUMNS}, result_json FROM query_history WHERE id = ?",
                (entry_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        result = AnalystResult.model_validate_json(data.pop("result_json"))
        return HistoryEntry(**data, result=result)
