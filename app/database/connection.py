"""The only way to open the sales database: read-only, enforced three times over.

1. URI `mode=ro`: SQLite opens the file read-only (and never creates it).
2. `PRAGMA query_only=ON`: SQLite refuses any statement that would change the database.
3. An authorizer that allows only read actions (SELECT, reading columns, functions,
   recursive CTEs). PRAGMA, ATTACH, writes and reads of internal `sqlite_*` tables are
   denied. `allow_metadata=True` additionally allows reading `sqlite_master` and a few
   read-only PRAGMAs; only the schema tool uses it, never the agent's SQL.
"""

import sqlite3
from collections.abc import Callable
from pathlib import Path

READ_ACTIONS = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)
METADATA_PRAGMAS = frozenset({"table_info", "foreign_key_list", "query_only"})
INTERNAL_TABLE_PREFIXES = ("sqlite_", "pragma_")


class DatabaseNotFoundError(FileNotFoundError):
    """The sales database file doesn't exist yet."""


def require_database(db_path: Path) -> Path:
    """Return the absolute path of the sales DB, or raise a clear error if it's missing."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise DatabaseNotFoundError(
            f"Sales database not found at {path}. Build it with: python -m scripts.build_database"
        )
    return path


Authorizer = Callable[[int, str | None, str | None, str | None, str | None], int]


def _read_only_authorizer(allow_metadata: bool) -> Authorizer:
    def authorize(
        action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None
    ) -> int:
        if action == sqlite3.SQLITE_READ and (arg1 or "").lower().startswith(
            INTERNAL_TABLE_PREFIXES
        ):
            return sqlite3.SQLITE_OK if allow_metadata else sqlite3.SQLITE_DENY
        if action in READ_ACTIONS:
            return sqlite3.SQLITE_OK
        if (
            allow_metadata
            and action == sqlite3.SQLITE_PRAGMA
            and (arg1 or "").lower() in METADATA_PRAGMAS
            and (arg1 != "query_only" or arg2 is None)  # reading query_only, never setting it
        ):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return authorize


def get_readonly_connection(db_path: Path, *, allow_metadata: bool = False) -> sqlite3.Connection:
    """Open the sales DB read-only. The caller closes it (or uses `contextlib.closing`)."""
    path = require_database(db_path)
    # as_uri() percent-encodes spaces and handles Windows drive letters.
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")  # before the authorizer, which denies PRAGMA
        conn.set_authorizer(_read_only_authorizer(allow_metadata))
    except sqlite3.Error:
        conn.close()
        raise
    return conn
