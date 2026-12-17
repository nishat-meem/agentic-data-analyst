"""Describe the sales database for the LLM prompt, the SQL validator and the UI.

`get_schema` reads tables, columns, keys, row counts, example values and the order-date
range from the database itself, adds hand-written descriptions and a glossary, and caches
the result until the database file changes (e.g. after a rebuild).
"""

import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from app.database.connection import get_readonly_connection, require_database
from app.schemas.models import ColumnInfo, DatabaseSchema, DateRange, ForeignKey, TableInfo

SAMPLE_VALUES = 3  # example values shown for text columns with many distinct values
MAX_LISTED_VALUES = 10  # text columns with at most this many distinct values list them all
MAX_PROMPT_VALUE_CHARS = 40  # longer example values are shortened in the prompt text
DATE_RANGE_COLUMN = ("orders", "order_date")

TABLE_DESCRIPTIONS: dict[str, str] = {
    "customers": "one row per customer",
    "products": "one row per product",
    "locations": "one row per shipping location",
    "orders": "one row per order: dates, customer, location",
    "order_items": "one row per order line: product, sales, quantity, discount, profit",
}

_ISO_DATE = "ISO date text 'YYYY-MM-DD'; use strftime() for years and months"
COLUMN_DESCRIPTIONS: dict[tuple[str, str], str] = {
    ("orders", "order_date"): _ISO_DATE,
    ("orders", "ship_date"): _ISO_DATE,
    ("order_items", "sales"): "revenue of the line in USD",
    ("order_items", "profit"): "profit of the line in USD, can be negative",
    ("order_items", "quantity"): "units sold",
    ("order_items", "discount"): "fraction from 0 to 1 (0.2 = 20%)",
    ("locations", "postal_code"): "5-digit text, may be NULL",
}

GLOSSARY: dict[str, str] = {
    "revenue (sales)": "SUM(order_items.sales)",
    "profit": "SUM(order_items.profit)",
    "profit margin": "SUM(order_items.profit) / SUM(order_items.sales)",
    "number of orders": "COUNT(DISTINCT orders.order_id)",
    "average order value": "SUM(order_items.sales) / COUNT(DISTINCT orders.order_id)",
    "units sold": "SUM(order_items.quantity)",
}


# The aliases and join conditions the SQL prompt teaches (rule 3 in prompts.SQL_RULES; a
# test keeps them in sync). The validator uses them to name the exact missing join.
STANDARD_JOINS: dict[str, tuple[str, str]] = {
    "o": ("orders", "o.order_id = oi.order_id"),
    "c": ("customers", "c.customer_id = o.customer_id"),
    "l": ("locations", "l.location_id = o.location_id"),
    "p": ("products", "p.product_id = oi.product_id"),
}


def get_schema(db_path: Path) -> DatabaseSchema:
    """Schema of the sales DB, cached per file version (path, modification time, size)."""
    path = require_database(db_path)
    stat = path.stat()
    return _load_schema(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_schema(path: str, _mtime_ns: int, _size: int) -> DatabaseSchema:
    with closing(get_readonly_connection(Path(path), allow_metadata=True)) as conn:
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            )
        ]
        tables = [_table_info(conn, name) for name in names]
        date_range = _date_range(conn, names)
    return DatabaseSchema(tables=tables, date_range=date_range, glossary=dict(GLOSSARY))


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _table_info(conn: sqlite3.Connection, table: str) -> TableInfo:
    # PRAGMA table_info rows: cid, name, type, notnull, default, pk
    columns = [
        ColumnInfo(
            name=name,
            type=col_type.upper(),
            nullable=not notnull and not pk,
            primary_key=bool(pk),
            description=COLUMN_DESCRIPTIONS.get((table, name)),
            **_sample_values(conn, table, name) if col_type.upper() == "TEXT" else {},
        )
        for _, name, col_type, notnull, _, pk in conn.execute(f"PRAGMA table_info({_quote(table)})")
    ]
    # PRAGMA foreign_key_list rows: id, seq, table, from, to, on_update, on_delete, match
    foreign_keys = [
        ForeignKey(column=row[3], ref_table=row[2], ref_column=row[4])
        for row in conn.execute(f"PRAGMA foreign_key_list({_quote(table)})")
    ]
    (row_count,) = conn.execute(f"SELECT COUNT(*) FROM {_quote(table)}").fetchone()
    return TableInfo(
        name=table,
        description=TABLE_DESCRIPTIONS.get(table),
        row_count=row_count,
        columns=columns,
        foreign_keys=foreign_keys,
    )


def _sample_values(conn: sqlite3.Connection, table: str, column: str) -> dict:
    """All distinct values of a low-cardinality column, else the most common few."""
    col, tbl = _quote(column), _quote(table)
    (distinct,) = conn.execute(f"SELECT COUNT(DISTINCT {col}) FROM {tbl}").fetchone()
    if distinct <= MAX_LISTED_VALUES:
        sql = f"SELECT DISTINCT {col} FROM {tbl} WHERE {col} IS NOT NULL ORDER BY {col}"
    else:
        sql = (
            f"SELECT {col} FROM {tbl} WHERE {col} IS NOT NULL "
            f"GROUP BY {col} ORDER BY COUNT(*) DESC, {col} LIMIT {SAMPLE_VALUES}"
        )
    values = [str(row[0]) for row in conn.execute(sql)]
    return {"sample_values": values, "all_values_listed": distinct <= MAX_LISTED_VALUES}


def _date_range(conn: sqlite3.Connection, tables: list[str]) -> DateRange:
    table, column = DATE_RANGE_COLUMN
    low = high = None
    if table in tables:
        low, high = conn.execute(
            f"SELECT MIN({_quote(column)}), MAX({_quote(column)}) FROM {_quote(table)}"
        ).fetchone()
    return DateRange(column=f"{table}.{column}", min=low, max=high)


# --- Prompt text ---


def _literal(value: str) -> str:
    """Show a DB value as a quoted SQL string literal (data, never instructions)."""
    if len(value) > MAX_PROMPT_VALUE_CHARS:
        value = value[: MAX_PROMPT_VALUE_CHARS - 1] + "…"
    return "'" + value.replace("'", "''") + "'"


def _column_line(column: ColumnInfo, fk: ForeignKey | None) -> str:
    parts = [f"- {column.name} {column.type}"]
    if column.primary_key:
        parts.append("primary key")
    if fk:
        parts.append(f"references {fk.ref_table}.{fk.ref_column}")
    if column.description:
        parts.append(column.description)
    line = ", ".join(parts)
    if column.sample_values and not fk:  # the referenced table already shows examples
        label = "values:" if column.all_values_listed else "e.g."
        line += f"; {label} " + ", ".join(_literal(v) for v in column.sample_values)
    return line


def schema_as_prompt_text(schema: DatabaseSchema) -> str:
    """Compact schema description for LLM prompts (exact table and column names)."""
    lines = ["SQLite database tables:"]
    for table in schema.tables:
        header = f"\n{table.name} ({table.row_count} rows)"
        if table.description:
            header += f": {table.description}"
        lines.append(header)
        fks = {fk.column: fk for fk in table.foreign_keys}
        lines.extend(_column_line(c, fks.get(c.name)) for c in table.columns)

    dates = schema.date_range
    if dates.min and dates.max:
        lines.append(f"\nData covers {dates.column} from {dates.min} to {dates.max}.")
    lines.append("\nGlossary:")
    lines.extend(f"- {term} = {definition}" for term, definition in schema.glossary.items())
    return "\n".join(lines)
