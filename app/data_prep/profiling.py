"""Summaries and consistency checks on the clean Superstore DataFrame.

Used by `scripts/inspect_dataset.py` now and by the database build (Step 4) to decide
whether the flat rows can be split safely into normalized tables.
"""

from dataclasses import dataclass, field

import pandas as pd

# Attributes that must have exactly one value per order / customer / product / state.
ORDER_ATTRIBUTES = [
    "order_date",
    "ship_date",
    "ship_mode",
    "customer_id",
    "country",
    "city",
    "state",
    "postal_code",
    "region",
]
CUSTOMER_ATTRIBUTES = ["customer_name", "segment"]
PRODUCT_CATEGORY_ATTRIBUTES = ["category", "sub_category"]


def _count_conflicts(df: pd.DataFrame, key: str, attributes: list[str]) -> dict[str, int]:
    """For each attribute: how many `key` values have more than one distinct value."""
    counts = df.groupby(key)[attributes].nunique(dropna=False)
    return {attr: int((counts[attr] > 1).sum()) for attr in attributes}


@dataclass(frozen=True)
class ConsistencyReport:
    order_conflicts: dict[str, int]
    customer_conflicts: dict[str, int]
    product_category_conflicts: dict[str, int]
    states_with_multiple_regions: int
    # Tolerated issues (resolved or kept during normalization):
    product_ids_with_multiple_names: dict[str, list[str]] = field(default_factory=dict)
    duplicate_line_items: int = 0

    @property
    def blocking_issues(self) -> dict[str, int]:
        """Conflicts that would make the normalized tables wrong. Must all be zero."""
        issues = {
            **{f"order.{k}": v for k, v in self.order_conflicts.items()},
            **{f"customer.{k}": v for k, v in self.customer_conflicts.items()},
            **{f"product.{k}": v for k, v in self.product_category_conflicts.items()},
            "state.region": self.states_with_multiple_regions,
        }
        return {k: v for k, v in issues.items() if v}

    @property
    def is_normalizable(self) -> bool:
        return not self.blocking_issues


def consistency_report(df: pd.DataFrame) -> ConsistencyReport:
    names = df.groupby("product_id")["product_name"].agg(lambda s: sorted(s.unique()))
    multi_named = {pid: list(n) for pid, n in names.items() if len(n) > 1}
    return ConsistencyReport(
        order_conflicts=_count_conflicts(df, "order_id", ORDER_ATTRIBUTES),
        customer_conflicts=_count_conflicts(df, "customer_id", CUSTOMER_ATTRIBUTES),
        product_category_conflicts=_count_conflicts(df, "product_id", PRODUCT_CATEGORY_ATTRIBUTES),
        states_with_multiple_regions=int((df.groupby("state")["region"].nunique() > 1).sum()),
        product_ids_with_multiple_names=multi_named,
        duplicate_line_items=int(df.drop(columns="row_id").duplicated().sum()),
    )


def dataset_summary(df: pd.DataFrame) -> dict[str, object]:
    years = pd.to_datetime(df["order_date"]).dt.year.value_counts().sort_index()
    return {
        "rows": len(df),
        "order_date_range": (df["order_date"].min(), df["order_date"].max()),
        "ship_date_range": (df["ship_date"].min(), df["ship_date"].max()),
        "rows_per_year": {int(y): int(n) for y, n in years.items()},
        "unique": {
            c: int(df[c].nunique())
            for c in [
                "order_id",
                "customer_id",
                "product_id",
                "city",
                "state",
                "region",
                "segment",
                "ship_mode",
                "category",
                "sub_category",
            ]
        },
        "totals": {
            "sales": round(float(df["sales"].sum()), 4),
            "profit": round(float(df["profit"].sum()), 4),
            "quantity": int(df["quantity"].sum()),
        },
        "missing_postal_codes": int(df["postal_code"].isna().sum()),
    }
