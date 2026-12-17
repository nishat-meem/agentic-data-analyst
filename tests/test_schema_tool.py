"""Schema tool and GET /database/schema, against the fixture DB (facts: see
tests/test_build_database.py: 4 customers, 8 products, 6 locations, 14 orders, 30 lines,
orders from 2016-01-15 to 2017-12-20)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.data_prep.build import build_database
from app.database.connection import DatabaseNotFoundError
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.models import DatabaseSchema
from app.tools import schema_tool
from app.tools.schema_tool import get_schema, schema_as_prompt_text

EXPECTED_ROWS = {"customers": 4, "products": 8, "locations": 6, "orders": 14, "order_items": 30}


@pytest.fixture(scope="module")
def schema(sample_db: Path) -> DatabaseSchema:
    return get_schema(sample_db)


def test_tables_and_row_counts(schema: DatabaseSchema) -> None:
    assert {t.name: t.row_count for t in schema.tables} == EXPECTED_ROWS
    assert schema.table_names == list(EXPECTED_ROWS)  # creation order, sqlite_stat1 excluded


def test_columns_types_and_keys(schema: DatabaseSchema) -> None:
    items = schema.table("ORDER_ITEMS")  # lookup is case-insensitive
    assert items is not None
    assert items.column_names == [
        "row_id", "order_id", "product_id", "sales", "quantity", "discount", "profit",
    ]  # fmt: skip
    types = {c.name: c.type for c in items.columns}
    assert types["sales"] == "REAL" and types["quantity"] == "INTEGER"
    assert [c.name for c in items.columns if c.primary_key] == ["row_id"]
    assert schema.table("nope") is None


def test_nullable_flags(schema: DatabaseSchema) -> None:
    locations = schema.table("locations")
    nullable = {c.name: c.nullable for c in locations.columns}
    assert nullable["postal_code"] is True
    assert nullable["region"] is False
    assert nullable["location_id"] is False  # INTEGER PRIMARY KEY


def test_foreign_keys(schema: DatabaseSchema) -> None:
    fks = {
        (t.name, fk.column): (fk.ref_table, fk.ref_column)
        for t in schema.tables
        for fk in t.foreign_keys
    }
    assert fks == {
        ("orders", "customer_id"): ("customers", "customer_id"),
        ("orders", "location_id"): ("locations", "location_id"),
        ("order_items", "order_id"): ("orders", "order_id"),
        ("order_items", "product_id"): ("products", "product_id"),
    }


def test_sample_values(schema: DatabaseSchema) -> None:
    columns = {(t.name, c.name): c for t in schema.tables for c in t.columns}

    region = columns[("locations", "region")]
    assert region.all_values_listed
    assert region.sample_values == ["Central", "East", "South", "West"]

    order_ids = columns[("orders", "order_id")]  # 14 distinct > 10: only a few examples
    assert not order_ids.all_values_listed
    assert len(order_ids.sample_values) == schema_tool.SAMPLE_VALUES

    assert columns[("order_items", "sales")].sample_values == []  # only text columns
    assert "NULL" in (columns[("locations", "postal_code")].description or "")


def test_date_range_and_glossary(schema: DatabaseSchema) -> None:
    assert schema.date_range.column == "orders.order_date"
    assert (schema.date_range.min, schema.date_range.max) == ("2016-01-15", "2017-12-20")
    assert schema.glossary["revenue (sales)"] == "SUM(order_items.sales)"


def test_prompt_text_has_exact_names_values_and_range(schema: DatabaseSchema) -> None:
    text = schema_as_prompt_text(schema)

    assert "order_items (30 rows)" in text
    assert "- sales REAL, revenue of the line in USD" in text
    assert "- customer_id TEXT, references customers.customer_id" in text
    assert "values: 'Central', 'East', 'South', 'West'" in text
    assert "from 2016-01-15 to 2017-12-20" in text
    assert "- revenue (sales) = SUM(order_items.sales)" in text
    # DB values are quoted SQL literals; embedded quotes are doubled, not left raw
    assert "'Easy-Open \"Heavy Duty\" Binder'" in text


def test_prompt_text_quotes_and_shortens_values() -> None:
    assert schema_tool._literal("O'Brien") == "'O''Brien'"
    long_value = "x" * 100
    shortened = schema_tool._literal(long_value)
    assert len(shortened) == schema_tool.MAX_PROMPT_VALUE_CHARS + 2
    assert shortened.endswith("…'")


def test_schema_is_cached_until_the_file_changes(tmp_path: Path, sample_csv: Path) -> None:
    db = tmp_path / "sales.db"
    build_database(sample_csv, db)
    first = get_schema(db)
    assert get_schema(db) is first

    build_database(sample_csv, db)  # rebuild replaces the file → new mtime
    assert get_schema(db) is not first
    assert get_schema(db) == first


def test_missing_database_raises(tmp_path: Path) -> None:
    with pytest.raises(DatabaseNotFoundError):
        get_schema(tmp_path / "missing.db")


# --- GET /database/schema ---


def test_schema_endpoint_returns_five_tables(sample_db: Path) -> None:
    client = TestClient(create_app(llm=FakeLLM(), sales_db_path=sample_db))

    response = client.get("/database/schema")

    assert response.status_code == 200
    body = response.json()
    assert [t["name"] for t in body["tables"]] == list(EXPECTED_ROWS)
    assert body["date_range"] == {
        "column": "orders.order_date",
        "min": "2016-01-15",
        "max": "2017-12-20",
    }
    assert DatabaseSchema.model_validate(body) == get_schema(sample_db)


def test_schema_endpoint_without_database_returns_503(tmp_path: Path) -> None:
    client = TestClient(create_app(llm=FakeLLM(), sales_db_path=tmp_path / "missing.db"))

    response = client.get("/database/schema")

    assert response.status_code == 503
    assert "scripts.build_database" in response.json()["detail"]
