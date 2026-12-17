"""Cleaning of the raw Superstore CSV, checked against the handmade fixture.

Fixture facts (tests/fixtures/superstore_sample.csv): 30 rows, 14 orders, 4 customers,
2016-01-15 → 2017-12-20, sales 4635.00, profit 431.00, quantity 62.
"""

from pathlib import Path

import pandas as pd
import pytest

from app.data_prep.cleaning import (
    CLEAN_COLUMNS,
    DatasetError,
    clean_superstore,
    detect_encoding,
    load_clean_superstore,
    load_raw_csv,
    normalize_text,
)


def test_clean_has_expected_shape_and_columns(clean_sample: pd.DataFrame) -> None:
    assert clean_sample.shape == (30, 21)
    assert list(clean_sample.columns) == CLEAN_COLUMNS


def test_numeric_types_and_totals(clean_sample: pd.DataFrame) -> None:
    assert clean_sample["row_id"].dtype == "int64"
    assert clean_sample["quantity"].dtype == "int64"
    assert clean_sample["sales"].dtype == "float64"
    assert clean_sample["sales"].sum() == pytest.approx(4635.00)
    assert clean_sample["profit"].sum() == pytest.approx(431.00)
    assert clean_sample["quantity"].sum() == 62


def test_dates_are_iso_text(clean_sample: pd.DataFrame) -> None:
    assert clean_sample["order_date"].min() == "2016-01-15"
    assert clean_sample["order_date"].max() == "2017-12-20"
    assert clean_sample["order_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    # order shipped in the next year
    row = clean_sample.loc[clean_sample["order_id"] == "CA-2016-100006"].iloc[0]
    assert (row["order_date"], row["ship_date"]) == ("2016-12-28", "2017-01-02")


def test_postal_codes_are_zero_padded(clean_sample: pd.DataFrame) -> None:
    providence = clean_sample.loc[clean_sample["city"] == "Providence", "postal_code"]
    assert set(providence) == {"02908"}
    assert clean_sample["postal_code"].str.len().eq(5).all()


def test_text_is_normalized(clean_sample: pd.DataFrame) -> None:
    names = set(clean_sample["product_name"])
    assert "Conference Phone - Black" in names  # non-breaking space
    assert 'Easy-Open "Heavy Duty" Binder' in names  # curly quotes
    assert "LED Desk Lamp" in names  # double + trailing spaces
    assert "Oak Meeting Table, 6ft" in names  # quoted comma survives
    assert "Chloé Carter" in set(clean_sample["customer_name"])  # real accents are kept


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  a b  ", "a b"),
        ("“quoted” ‘x’", "\"quoted\" 'x'"),
        ("en–dash", "en-dash"),
        ("many   inner\tspaces", "many inner spaces"),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_reads_cp1252_files(tmp_path: Path, sample_csv: Path) -> None:
    cp1252_file = tmp_path / "cp1252.csv"
    cp1252_file.write_bytes(sample_csv.read_text(encoding="utf-8").encode("cp1252"))

    assert detect_encoding(cp1252_file) == "cp1252"
    clean = load_clean_superstore(cp1252_file)
    assert "Chloé Carter" in set(clean["customer_name"])
    assert "Conference Phone - Black" in set(clean["product_name"])


def test_missing_file_gives_download_hint(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Download the Kaggle"):
        load_raw_csv(tmp_path / "nope.csv")


def test_wrong_dataset_variant_is_rejected(tmp_path: Path, raw_sample: pd.DataFrame) -> None:
    variant = tmp_path / "SampleSuperstore.csv"
    raw_sample.drop(columns=["Row ID", "Order ID", "Order Date"]).to_csv(variant, index=False)

    with pytest.raises(DatasetError, match=r"missing required columns.*Order Date"):
        load_raw_csv(variant)


def test_invalid_date_is_rejected(raw_sample: pd.DataFrame) -> None:
    raw_sample.loc[0, "Order Date"] = "2016-01-15"  # wrong format

    with pytest.raises(DatasetError, match="invalid order_date"):
        clean_superstore(raw_sample)


def test_ship_before_order_is_rejected(raw_sample: pd.DataFrame) -> None:
    raw_sample.loc[0, "Ship Date"] = "1/1/2016"

    with pytest.raises(DatasetError, match="ship_date before order_date"):
        clean_superstore(raw_sample)


def test_missing_required_value_is_rejected(raw_sample: pd.DataFrame) -> None:
    raw_sample.loc[3, "Customer ID"] = None

    with pytest.raises(DatasetError, match="customer_id"):
        clean_superstore(raw_sample)


def test_missing_postal_code_is_allowed(raw_sample: pd.DataFrame) -> None:
    raw_sample.loc[0, "Postal Code"] = None

    clean = clean_superstore(raw_sample)

    assert clean.loc[0, "postal_code"] is None


def test_non_numeric_sales_is_rejected(raw_sample: pd.DataFrame) -> None:
    raw_sample.loc[0, "Sales"] = "12,5"

    with pytest.raises(DatasetError, match="non-numeric sales"):
        clean_superstore(raw_sample)


def test_out_of_range_discount_is_rejected(raw_sample: pd.DataFrame) -> None:
    raw_sample.loc[0, "Discount"] = "1.5"

    with pytest.raises(DatasetError, match="discount"):
        clean_superstore(raw_sample)
