"""Build the SQLite sales database: `python -m scripts.build_database [--csv PATH] [--db PATH]`.

Exits with code 1 if the CSV is invalid or any integrity check fails (the existing
database is then left untouched).
"""

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.data_prep.build import BuildError, build_database
from app.data_prep.cleaning import DatasetError
from app.data_prep.normalize import NormalizationError


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=settings.raw_csv_path)
    parser.add_argument("--db", type=Path, default=settings.sales_db_path)
    args = parser.parse_args(argv)

    print(f"CSV : {args.csv}\nDB  : {args.db}")
    try:
        report = build_database(args.csv, args.db)
    except (DatasetError, NormalizationError, BuildError) as exc:
        print(f"FAIL: {exc}")
        return 1

    print("\nTables:")
    for table, count in report.table_counts.items():
        print(f"  {table:12} {count:>6} rows")
    print(f"\nShared product IDs split into separate products: {report.split_product_ids}")
    print(f"Totals: sales {report.totals['sales']:,.2f} | profit {report.totals['profit']:,.2f}")
    print("\nChecks:")
    for check in report.checks:
        print(f"  [{'ok' if check.passed else 'FAIL'}] {check.name}: {check.detail}")
    print(f"\nall checks passed ({report.seconds:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
