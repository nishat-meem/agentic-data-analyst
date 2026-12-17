"""Load the raw Kaggle Superstore CSV and return a clean, typed DataFrame.

The output has one row per order line, snake_case columns (see `CLEAN_COLUMNS`), ISO dates
(`YYYY-MM-DD` text), 5-digit postal codes, normalized text, and numeric types.
"""

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Raw header → clean column name. The order here is the order of the clean DataFrame.
COLUMN_MAP: dict[str, str] = {
    "Row ID": "row_id",
    "Order ID": "order_id",
    "Order Date": "order_date",
    "Ship Date": "ship_date",
    "Ship Mode": "ship_mode",
    "Customer ID": "customer_id",
    "Customer Name": "customer_name",
    "Segment": "segment",
    "Country": "country",
    "City": "city",
    "State": "state",
    "Postal Code": "postal_code",
    "Region": "region",
    "Product ID": "product_id",
    "Category": "category",
    "Sub-Category": "sub_category",
    "Product Name": "product_name",
    "Sales": "sales",
    "Quantity": "quantity",
    "Discount": "discount",
    "Profit": "profit",
}
CLEAN_COLUMNS: list[str] = list(COLUMN_MAP.values())

DATE_COLUMNS = ["order_date", "ship_date"]
INT_COLUMNS = ["row_id", "quantity"]
FLOAT_COLUMNS = ["sales", "discount", "profit"]
TEXT_COLUMNS = [c for c in CLEAN_COLUMNS if c not in {*DATE_COLUMNS, *INT_COLUMNS, *FLOAT_COLUMNS}]
OPTIONAL_COLUMNS = {"postal_code"}  # may be empty in some dataset versions

RAW_DATE_FORMAT = "%m/%d/%Y"
ENCODINGS = ("utf-8-sig", "cp1252")  # Kaggle file is cp1252; accept UTF-8 re-saves too

_TEXT_REPLACEMENTS = str.maketrans(
    {
        " ": " ",  # non-breaking space
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
    }
)
_WHITESPACE = re.compile(r"\s+")


class DatasetError(ValueError):
    """The CSV is not the expected Superstore dataset or contains invalid data."""


def detect_encoding(path: Path) -> str:
    """Return the first encoding in `ENCODINGS` that decodes the whole file."""
    raw = path.read_bytes()
    for encoding in ENCODINGS:
        try:
            raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        return encoding
    raise DatasetError(f"{path.name}: could not decode as any of {ENCODINGS}")


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Read the CSV as text columns and check that it is the expected dataset."""
    if not path.is_file():
        raise DatasetError(
            f"Dataset not found at {path}. Download the Kaggle 'Superstore Dataset' "
            "(Sample - Superstore.csv) into data/raw/ or set RAW_CSV_PATH."
        )
    encoding = detect_encoding(path)
    raw = pd.read_csv(path, encoding=encoding, dtype=str)
    missing = [c for c in COLUMN_MAP if c not in raw.columns]
    if missing:
        raise DatasetError(
            f"{path.name} is missing required columns {missing}. Use the 21-column "
            "'Sample - Superstore.csv' (with Row ID, Order ID, Order Date, Customer ID, "
            "Product ID); some 'SampleSuperstore' variants lack these and cannot be used."
        )
    logger.info("Loaded %s (%d rows, encoding=%s)", path.name, len(raw), encoding)
    return raw


def normalize_text(value: str) -> str:
    """Replace typographic characters with ASCII equivalents and collapse whitespace."""
    return _WHITESPACE.sub(" ", value.translate(_TEXT_REPLACEMENTS)).strip()


def _normalize_postal_code(value: str | None) -> str | None:
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    digits = str(value).strip()
    if digits.endswith(".0"):  # in case a spreadsheet turned it into a float
        digits = digits[:-2]
    if not digits.isdigit() or len(digits) > 5:
        raise DatasetError(f"Invalid postal code: {value!r}")
    return digits.zfill(5)  # leading zeros were lost in the raw file (e.g. 2908 → 02908)


def _parse_dates(df: pd.DataFrame, column: str) -> pd.Series:
    parsed = pd.to_datetime(df[column], format=RAW_DATE_FORMAT, errors="coerce")
    bad = df.loc[parsed.isna(), ["row_id", column]]
    if not bad.empty:
        raise DatasetError(
            f"{len(bad)} invalid {column} value(s) (expected M/D/YYYY), "
            f"e.g. {bad.head(3).to_dict('records')}"
        )
    return parsed


def _to_number(df: pd.DataFrame, column: str) -> pd.Series:
    numbers = pd.to_numeric(df[column], errors="coerce")
    bad = df.loc[numbers.isna(), ["row_id", column]]
    if not bad.empty:
        raise DatasetError(
            f"{len(bad)} non-numeric {column} value(s), e.g. {bad.head(3).to_dict('records')}"
        )
    return numbers


def clean_superstore(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename, normalize, type and validate the raw Superstore rows."""
    df = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).copy()

    for column in TEXT_COLUMNS:
        df[column] = df[column].map(lambda v: normalize_text(v) if isinstance(v, str) else None)

    missing = {
        c: int((df[c].isna() | (df[c] == "")).sum())
        for c in CLEAN_COLUMNS
        if c not in OPTIONAL_COLUMNS
    }
    missing = {c: n for c, n in missing.items() if n}
    if missing:
        raise DatasetError(f"Missing values in required columns: {missing}")

    # Build as an object Series so a missing code stays None (Series.map would give NaN).
    df["postal_code"] = pd.Series(
        [_normalize_postal_code(v) for v in df["postal_code"]], index=df.index, dtype=object
    )

    for column in INT_COLUMNS:
        df[column] = _to_number(df, column).astype("int64")
    for column in FLOAT_COLUMNS:
        df[column] = _to_number(df, column).astype("float64")

    order_dates = _parse_dates(df, "order_date")
    ship_dates = _parse_dates(df, "ship_date")
    shipped_early = df.loc[ship_dates < order_dates, "row_id"]
    if not shipped_early.empty:
        raise DatasetError(f"ship_date before order_date in rows {shipped_early.head(5).tolist()}")
    df["order_date"] = order_dates.dt.strftime("%Y-%m-%d")
    df["ship_date"] = ship_dates.dt.strftime("%Y-%m-%d")

    if not df["row_id"].is_unique:
        raise DatasetError("row_id values are not unique")
    if (df["quantity"] <= 0).any():
        raise DatasetError("quantity must be positive")
    if not df["discount"].between(0, 1).all():
        raise DatasetError("discount must be between 0 and 1")

    return df[CLEAN_COLUMNS].reset_index(drop=True)


def load_clean_superstore(path: Path) -> pd.DataFrame:
    return clean_superstore(load_raw_csv(path))
