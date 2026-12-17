"""Profile the raw Superstore CSV: `python -m scripts.inspect_dataset [path/to.csv]`.

Prints the raw shape and types, the cleaning result, and the consistency checks that
decide whether the data can be split into normalized tables (Step 4).
Exits with code 1 if the file cannot be loaded or has blocking inconsistencies.
"""

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.data_prep.cleaning import DatasetError, clean_superstore, detect_encoding, load_raw_csv
from app.data_prep.profiling import consistency_report, dataset_summary


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=get_settings().raw_csv_path)
    args = parser.parse_args(argv)

    try:
        raw = load_raw_csv(args.csv)
        section("Raw file")
        print(f"Path      : {args.csv}")
        print(f"Encoding  : {detect_encoding(args.csv)}")
        print(f"Shape     : {raw.shape[0]} rows x {raw.shape[1]} columns")
        nulls = raw.isna().sum()
        print(f"Nulls     : {nulls[nulls > 0].to_dict() or 'none'}")
        short_zips = raw["Postal Code"].dropna().str.len().lt(5).sum()
        print(f"4-digit postal codes (lost leading zero): {short_zips}")
        messy = (raw["Product Name"] != raw["Product Name"].str.strip()).sum()
        non_ascii = raw["Product Name"].str.contains(r"[^\x00-\x7f]", regex=True).sum()
        print(f"Product names with edge whitespace: {messy}, with non-ASCII chars: {non_ascii}")

        clean = clean_superstore(raw)
    except DatasetError as exc:
        print(f"FAIL: {exc}")
        return 1

    section("Clean data")
    print(clean.dtypes.to_string())
    for key, value in dataset_summary(clean).items():
        print(f"{key:22}: {value}")

    section("Consistency checks")
    report = consistency_report(clean)
    print(f"Order attribute conflicts   : {report.order_conflicts}")
    print(f"Customer attribute conflicts: {report.customer_conflicts}")
    print(f"Product category conflicts  : {report.product_category_conflicts}")
    print(f"States with >1 region       : {report.states_with_multiple_regions}")
    print(f"Duplicate line items        : {report.duplicate_line_items} (kept: may be real)")
    multi = report.product_ids_with_multiple_names
    print(f"Product IDs with >1 name    : {len(multi)} (resolved in Step 4: most frequent name)")
    for pid, names in list(multi.items())[:5]:
        print(f"  {pid}: {names}")
    if len(multi) > 5:
        print(f"  ... and {len(multi) - 5} more")

    if not report.is_normalizable:
        print(f"\nFAIL: blocking inconsistencies: {report.blocking_issues}")
        return 1
    print("\nOK: data is clean and can be normalized.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
