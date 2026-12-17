"""Split the clean, flat Superstore rows into the 5 normalized tables (see schema.sql)."""

import logging
from dataclasses import dataclass, field

import pandas as pd

from app.data_prep.profiling import consistency_report

logger = logging.getLogger(__name__)

CUSTOMER_COLUMNS = ["customer_id", "customer_name", "segment"]
PRODUCT_COLUMNS = ["product_id", "product_name", "category", "sub_category"]
LOCATION_COLUMNS = ["country", "city", "state", "postal_code", "region"]
ORDER_COLUMNS = ["order_id", "order_date", "ship_date", "ship_mode", "customer_id", "location_id"]
ORDER_ITEM_COLUMNS = ["row_id", "order_id", "product_id", "sales", "quantity", "discount", "profit"]

# Insert order respects foreign keys.
TABLE_ORDER = ["customers", "products", "locations", "orders", "order_items"]


class NormalizationError(ValueError):
    """The flat data cannot be split into consistent tables."""


@dataclass(frozen=True)
class NormalizedTables:
    customers: pd.DataFrame
    products: pd.DataFrame
    locations: pd.DataFrame
    orders: pd.DataFrame
    order_items: pd.DataFrame
    # (raw product_id, product_name) -> new product_id, only for split IDs
    product_id_remap: dict[tuple[str, str], str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {name: getattr(self, name) for name in TABLE_ORDER}


def split_shared_product_ids(df: pd.DataFrame) -> tuple[pd.Series, dict[tuple[str, str], str]]:
    """Give every (product_id, product_name) pair its own ID.

    Some raw product IDs are shared by different products. The most frequent name keeps
    the original ID (ties: alphabetical); the others become '<id>-2', '<id>-3', ...
    Returns the new product_id per row and the remap of the changed pairs.
    """
    pairs = (
        df.groupby(["product_id", "product_name"])
        .size()
        .reset_index(name="rows")
        .sort_values(["product_id", "rows", "product_name"], ascending=[True, False, True])
    )
    rank = pairs.groupby("product_id").cumcount()
    pairs["new_id"] = [
        pid if r == 0 else f"{pid}-{r + 1}"
        for pid, r in zip(pairs["product_id"], rank, strict=True)
    ]

    clashes = set(pairs.loc[rank > 0, "new_id"]) & set(df["product_id"])
    if clashes:
        raise NormalizationError(f"Suffixed product IDs clash with existing IDs: {sorted(clashes)}")

    lookup = dict(
        zip(
            zip(pairs["product_id"], pairs["product_name"], strict=True),
            pairs["new_id"],
            strict=True,
        )
    )
    new_ids = pd.Series(
        [lookup[(p, n)] for p, n in zip(df["product_id"], df["product_name"], strict=True)],
        index=df.index,
        dtype=object,
    )
    remap = {key: new for key, new in lookup.items() if key[0] != new}
    return new_ids, remap


def _check_unique(table: pd.DataFrame, key: str, name: str) -> None:
    if not table[key].is_unique:
        dupes = table.loc[table[key].duplicated(), key].head(5).tolist()
        raise NormalizationError(f"{name}.{key} is not unique, e.g. {dupes}")


def normalize(clean: pd.DataFrame) -> NormalizedTables:
    report = consistency_report(clean)
    if not report.is_normalizable:
        raise NormalizationError(f"Inconsistent data, cannot normalize: {report.blocking_issues}")

    df = clean.copy()
    df["product_id"], remap = split_shared_product_ids(df)
    if remap:
        logger.info("Split %d shared product IDs into separate products", len(remap))

    customers = df[CUSTOMER_COLUMNS].drop_duplicates().sort_values("customer_id")
    products = df[PRODUCT_COLUMNS].drop_duplicates().sort_values("product_id")

    locations = (
        df[LOCATION_COLUMNS]
        .drop_duplicates()
        .sort_values(["country", "state", "city", "postal_code"], na_position="last")
        .reset_index(drop=True)
    )
    locations.insert(0, "location_id", range(1, len(locations) + 1))
    # pandas matches missing postal codes (None/NaN) with each other in merges.
    df = df.merge(locations, on=LOCATION_COLUMNS, how="left", validate="many_to_one")
    if df["location_id"].isna().any():
        raise NormalizationError("Some rows could not be matched to a location")
    df["location_id"] = df["location_id"].astype("int64")

    orders = df[ORDER_COLUMNS].drop_duplicates().sort_values("order_id")
    order_items = df[ORDER_ITEM_COLUMNS].sort_values("row_id")

    tables = NormalizedTables(
        customers=customers.reset_index(drop=True),
        products=products.reset_index(drop=True),
        locations=locations,
        orders=orders.reset_index(drop=True),
        order_items=order_items.reset_index(drop=True),
        product_id_remap=remap,
    )
    for name, key in [
        ("customers", "customer_id"),
        ("products", "product_id"),
        ("locations", "location_id"),
        ("orders", "order_id"),
        ("order_items", "row_id"),
    ]:
        _check_unique(getattr(tables, name), key, name)
    return tables
