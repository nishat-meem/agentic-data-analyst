"""Normalization + database build, checked against hand-calculated fixture values.

Fixture: 30 lines, 14 orders, 4 customers, 6 locations, 7 raw product IDs of which
TEC-AC-3002 is shared by 2 names → 8 products. Sales 4635 (2016: 1820, 2017: 2815).
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from app.data_prep.build import BuildError, build_database
from app.data_prep.normalize import NormalizationError, normalize, split_shared_product_ids


def query(db: Path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchall()


# --- normalize ---------------------------------------------------------------------------


def test_normalize_table_sizes(clean_sample: pd.DataFrame) -> None:
    tables = normalize(clean_sample)

    sizes = {name: len(frame) for name, frame in tables.as_dict().items()}
    assert sizes == {
        "customers": 4,
        "products": 8,
        "locations": 6,
        "orders": 14,
        "order_items": 30,
    }


def test_shared_product_id_is_split_not_merged(clean_sample: pd.DataFrame) -> None:
    tables = normalize(clean_sample)

    products = tables.products.set_index("product_id")["product_name"]
    assert products["TEC-AC-3002"] == "USB Flash Drive 8GB"  # 4 lines: keeps the ID
    assert products["TEC-AC-3002-2"] == "USB Flash Drive 8 GB"  # 1 line: suffixed
    assert tables.product_id_remap == {("TEC-AC-3002", "USB Flash Drive 8 GB"): "TEC-AC-3002-2"}


def test_split_tie_is_broken_alphabetically() -> None:
    df = pd.DataFrame({"product_id": ["P1", "P1"], "product_name": ["Zebra", "Apple"]})

    new_ids, _ = split_shared_product_ids(df)

    assert new_ids.tolist() == ["P1-2", "P1"]


def test_split_refuses_id_clash() -> None:
    df = pd.DataFrame({"product_id": ["P1", "P1", "P1-2"], "product_name": ["A", "B", "C"]})

    with pytest.raises(NormalizationError, match="clash"):
        split_shared_product_ids(df)


def test_normalize_refuses_inconsistent_data(clean_sample: pd.DataFrame) -> None:
    first_line = clean_sample.index[clean_sample["order_id"] == "CA-2016-100002"][0]
    clean_sample.loc[first_line, "ship_mode"] = "First Class"

    with pytest.raises(NormalizationError, match=r"order\.ship_mode"):
        normalize(clean_sample)


def test_missing_postal_code_still_maps_to_one_location(clean_sample: pd.DataFrame) -> None:
    clean_sample.loc[clean_sample["city"] == "Providence", "postal_code"] = None

    tables = normalize(clean_sample)

    providence = tables.locations[tables.locations["city"] == "Providence"]
    assert len(providence) == 1 and providence["postal_code"].isna().all()
    pvd_id = providence["location_id"].iloc[0]
    assert set(tables.orders.loc[tables.orders["location_id"] == pvd_id, "order_id"]) == {
        "CA-2016-100003",
        "CA-2017-100011",
    }


# --- build_database ---------------------------------------------------------------------


def test_build_creates_verified_database(sample_csv: Path, tmp_path: Path) -> None:
    db = tmp_path / "sales.db"

    report = build_database(sample_csv, db)

    assert report.passed
    assert db.is_file()
    assert not (tmp_path / "sales.db.tmp").exists()
    assert report.split_product_ids == 1
    assert {c.name for c in report.checks} >= {"foreign keys", "total sales", "revenue by year"}


def test_built_data_answers_questions_correctly(sample_db: Path) -> None:
    assert query(
        sample_db, "SELECT ROUND(SUM(sales), 2), ROUND(SUM(profit), 2) FROM order_items"
    ) == [(4635.0, 431.0)]
    assert query(
        sample_db,
        "SELECT strftime('%Y', o.order_date) AS y, SUM(i.sales) FROM order_items i "
        "JOIN orders o USING (order_id) GROUP BY y ORDER BY y",
    ) == [("2016", 1820.0), ("2017", 2815.0)]
    assert query(
        sample_db,
        "SELECT l.region, SUM(i.sales) FROM order_items i JOIN orders o USING (order_id) "
        "JOIN locations l USING (location_id) GROUP BY l.region ORDER BY l.region",
    ) == [("Central", 950.0), ("East", 630.0), ("South", 645.0), ("West", 2410.0)]
    assert query(sample_db, "SELECT postal_code FROM locations WHERE city = 'Providence'") == [
        ("02908",)
    ]


def test_built_schema_enforces_foreign_keys_and_checks(sample_db: Path) -> None:
    with closing(sqlite3.connect(sample_db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO order_items VALUES (999, 'NO-SUCH-ORDER', 'FUR-CH-1001', 1, 1, 0, 0)"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO orders VALUES ('X', '15/01/2016', '2016-01-20', 'Same Day', "
                "'AA-10001', 1)"
            )
        conn.rollback()


def test_rebuild_replaces_existing_database(sample_csv: Path, tmp_path: Path) -> None:
    db = tmp_path / "sales.db"
    build_database(sample_csv, db)

    build_database(sample_csv, db)

    assert query(db, "SELECT COUNT(*) FROM order_items") == [(30,)]


def test_failed_check_keeps_old_database(sample_csv: Path, tmp_path: Path) -> None:
    db = tmp_path / "sales.db"
    build_database(sample_csv, db)
    before = db.read_bytes()

    def lossy_normalize(clean: pd.DataFrame):
        tables = normalize(clean)
        object.__setattr__(tables, "order_items", tables.order_items.iloc[1:])  # drop a line
        return tables

    with pytest.raises(BuildError, match="total sales"):
        build_database(sample_csv, db, normalizer=lossy_normalize)

    assert db.read_bytes() == before
    assert not (tmp_path / "sales.db.tmp").exists()
