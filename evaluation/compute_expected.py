"""Fill `expected_result` for every evaluation case: `python -m evaluation.compute_expected`.

Runs each case's `expected_sql` on the real sales database through the same validator and
read-only executor as the agent, writes the results back into `test_cases.json`, and prints
them for a review by hand. Also cross-checks a few numbers against the known dataset facts
(the dashboard cards show the same totals) and flags cases whose `expected_chart` differs
from what the chart rules pick. Exits with code 1 if any case fails.
"""

import argparse
import sys
from contextlib import closing
from pathlib import Path

from app.config import get_settings
from app.database.connection import DatabaseNotFoundError, get_readonly_connection
from app.tools.schema_tool import get_schema
from app.tools.sql_executor import SQLExecutionError
from evaluation.cases import (
    CASES_PATH,
    EvalCaseError,
    compute_result,
    load_cases,
    rule_chart,
    save_cases,
)

# Facts about the raw dataset (checked by scripts/build_database.py), independent of the
# expected SQL.
CROSS_CHECKS = {
    "agg_total_revenue": 2_297_200.86,  # raw CSV sales total; dashboard "Total revenue"
    "agg_order_count": 5_009,  # orders table; dashboard "Orders summary"
    "agg_customer_count": 793,  # customers table
}
PREVIEW_ROWS = 3


def preview(rows: list[list[object]]) -> str:
    shown = "; ".join(", ".join(str(v) for v in row) for row in rows[:PREVIEW_ROWS])
    return shown + (" ..." if len(rows) > PREVIEW_ROWS else "")


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=settings.sales_db_path)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    try:
        schema = get_schema(args.db)
    except DatabaseNotFoundError as exc:
        print(f"FAIL: {exc}")
        return 1

    failures: list[str] = []
    warnings: list[str] = []
    with closing(get_readonly_connection(args.db)) as conn:
        for index, case in enumerate(cases):
            if case.expected_status != "success":
                print(f"  {case.id:38} {case.expected_status} (no SQL)")
                continue
            try:
                result = compute_result(case, conn, schema)
            except (EvalCaseError, SQLExecutionError) as exc:
                failures.append(f"{case.id}: {getattr(exc, 'message', exc)}")
                continue
            cases[index] = case = case.model_copy(update={"expected_result": result})
            print(f"  {case.id:38} {result.row_count:>3} rows  {preview(result.rows)}")
            if (chart := rule_chart(case)) != case.expected_chart:
                warnings.append(f"{case.id}: expected_chart {case.expected_chart}, rules: {chart}")

    by_id = {case.id: case for case in cases}
    print("\nCross-checks:")
    for case_id, expected in CROSS_CHECKS.items():
        result = by_id[case_id].expected_result
        actual = result.rows[0][0] if result else None
        ok = actual is not None and abs(float(actual) - expected) < 0.01
        print(f"  [{'ok' if ok else 'FAIL'}] {case_id}: {actual} (known: {expected:,})")
        if not ok:
            failures.append(f"{case_id}: cross-check failed ({actual} vs {expected})")

    for warning in warnings:
        print(f"WARN: {warning}")
    if failures:
        print("\n" + "\n".join(f"FAIL: {failure}" for failure in failures))
        return 1
    save_cases(cases, args.cases)
    answerable = sum(case.expected_status == "success" for case in cases)
    print(f"\nWrote {answerable} expected results ({len(cases)} cases) to {args.cases}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
