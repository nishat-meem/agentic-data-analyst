"""Build data/sales.db from the raw CSV: clean → normalize → write → verify → swap in.

The database is written to a temporary file first and only replaces the existing one if
every integrity check passes, so a failed build never leaves a broken database behind.
"""

import logging
import math
import os
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.data_prep.cleaning import load_clean_superstore
from app.data_prep.normalize import NormalizedTables, normalize

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
FLOAT_TOLERANCE = 1e-6


class BuildError(RuntimeError):
    """The database could not be built or failed its integrity checks."""


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class BuildReport:
    db_path: Path
    table_counts: dict[str, int]
    checks: list[CheckResult]
    split_product_ids: int
    seconds: float
    totals: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]


def _insert(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    columns = list(frame.columns)
    placeholders = ", ".join("?" for _ in columns)
    # NaN → NULL; numpy scalars → Python types.
    records = frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None)
    conn.executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
        (tuple(v.item() if hasattr(v, "item") else v for v in row) for row in records),
    )


def _scalar(conn: sqlite3.Connection, sql: str) -> object:
    return conn.execute(sql).fetchone()[0]


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=FLOAT_TOLERANCE)


def run_integrity_checks(
    conn: sqlite3.Connection, clean: pd.DataFrame, tables: NormalizedTables
) -> list[CheckResult]:
    checks: list[CheckResult] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append(CheckResult(name, bool(passed), detail))

    for table, frame in tables.as_dict().items():
        n = _scalar(conn, f"SELECT COUNT(*) FROM {table}")
        check(f"row count {table}", n == len(frame), f"{n} rows (expected {len(frame)})")

    check(
        "one order_items row per CSV row",
        len(tables.order_items) == len(clean),
        f"{len(tables.order_items)} vs {len(clean)}",
    )

    for column in ["sales", "profit", "quantity", "discount"]:
        db_total = float(_scalar(conn, f"SELECT TOTAL({column}) FROM order_items"))
        csv_total = float(clean[column].sum())
        check(
            f"total {column}",
            _close(db_total, csv_total),
            f"db {db_total:.4f} / csv {csv_total:.4f}",
        )

    fk_problems = conn.execute("PRAGMA foreign_key_check").fetchall()
    check("foreign keys", not fk_problems, f"{len(fk_problems)} violation(s)")

    integrity = _scalar(conn, "PRAGMA integrity_check")
    check("sqlite integrity", integrity == "ok", str(integrity))

    empty_orders = _scalar(
        conn,
        "SELECT COUNT(*) FROM orders o WHERE NOT EXISTS "
        "(SELECT 1 FROM order_items i WHERE i.order_id = o.order_id)",
    )
    check("every order has items", empty_orders == 0, f"{empty_orders} empty order(s)")

    joined = _scalar(
        conn,
        "SELECT COUNT(*) FROM order_items i "
        "JOIN orders o ON o.order_id = i.order_id "
        "JOIN customers c ON c.customer_id = o.customer_id "
        "JOIN products p ON p.product_id = i.product_id "
        "JOIN locations l ON l.location_id = o.location_id",
    )
    check("full join keeps every line", joined == len(clean), f"{joined} vs {len(clean)}")

    # Revenue by year and by product name through the joins must match the flat CSV:
    # catches wrong date conversion and products merged into each other.
    db_by_year = dict(
        conn.execute(
            "SELECT strftime('%Y', o.order_date), TOTAL(i.sales) FROM order_items i "
            "JOIN orders o ON o.order_id = i.order_id GROUP BY 1"
        ).fetchall()
    )
    csv_by_year = clean.groupby(clean["order_date"].str[:4])["sales"].sum().to_dict()
    check(
        "revenue by year",
        db_by_year.keys() == csv_by_year.keys()
        and all(_close(db_by_year[y], csv_by_year[y]) for y in csv_by_year),
        f"years {sorted(db_by_year)}",
    )

    db_by_name = dict(
        conn.execute(
            "SELECT p.product_name, TOTAL(i.sales) FROM order_items i "
            "JOIN products p ON p.product_id = i.product_id GROUP BY 1"
        ).fetchall()
    )
    csv_by_name = clean.groupby("product_name")["sales"].sum().to_dict()
    mismatched = [n for n in csv_by_name if not _close(db_by_name.get(n, math.nan), csv_by_name[n])]
    check(
        "revenue by product name",
        not mismatched and db_by_name.keys() == csv_by_name.keys(),
        f"{len(mismatched)} mismatched product name(s)",
    )
    return checks


def build_database(
    csv_path: Path,
    db_path: Path,
    normalizer: Callable[[pd.DataFrame], NormalizedTables] = normalize,
) -> BuildReport:
    """Build `db_path` from `csv_path`. Raises BuildError if any check fails."""
    start = time.perf_counter()
    clean = load_clean_superstore(csv_path)
    tables = normalizer(clean)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)

    try:
        with closing(sqlite3.connect(tmp_path)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            for table, frame in tables.as_dict().items():
                _insert(conn, table, frame)
            conn.commit()
            checks = run_integrity_checks(conn, clean, tables)
            conn.execute("ANALYZE")  # statistics for the query planner
            conn.commit()
    except sqlite3.Error as exc:
        tmp_path.unlink(missing_ok=True)
        raise BuildError(f"SQLite error while building the database: {exc}") from exc

    report = BuildReport(
        db_path=db_path,
        table_counts={name: len(frame) for name, frame in tables.as_dict().items()},
        checks=checks,
        split_product_ids=len(tables.product_id_remap),
        seconds=time.perf_counter() - start,
        totals={
            "sales": round(float(clean["sales"].sum()), 4),
            "profit": round(float(clean["profit"].sum()), 4),
        },
    )
    if not report.passed:
        tmp_path.unlink(missing_ok=True)
        details = "; ".join(f"{c.name}: {c.detail}" for c in report.failures)
        raise BuildError(f"Integrity checks failed, database not replaced: {details}")

    try:
        os.replace(tmp_path, db_path)
    except PermissionError as exc:
        tmp_path.unlink(missing_ok=True)
        raise BuildError(
            f"Could not replace {db_path}: it is probably open in another program "
            "(stop the backend / close DB viewers and retry)."
        ) from exc
    logger.info("Built %s in %.1fs", db_path, report.seconds)
    return report
