"""Load, check and save the evaluation cases (`evaluation/test_cases.json`)."""

import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

from app.schemas.models import ChartType, DatabaseSchema, EvalCase, ExpectedResult
from app.tools.sql_executor import execute_sql
from app.tools.sql_validator import validate_sql
from app.tools.visualization_tool import choose_chart, share_hint

CASES_PATH = Path(__file__).parent / "test_cases.json"
MAX_EXPECTED_ROWS = 100  # ground truth must be complete and small enough to review by hand
# An innermost JSON array (no nested arrays or objects), as json.dumps(indent=2) writes it.
_FLAT_ARRAY = re.compile(r"\[\n\s*([^\[\]{}]*?)\n\s*\]")


class EvalCaseError(Exception):
    """A case's expected SQL is invalid, fails, or returns an incomplete result."""


def load_cases(path: Path = CASES_PATH) -> list[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in data]


def dump_cases(cases: list[EvalCase]) -> str:
    """JSON with each innermost list (columns, one result row) on a single line."""
    data = [case.model_dump(mode="json", exclude_defaults=True) for case in cases]
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return _FLAT_ARRAY.sub(lambda m: "[" + re.sub(r",\n\s*", ", ", m.group(1)) + "]", text) + "\n"


def save_cases(cases: list[EvalCase], path: Path = CASES_PATH) -> None:
    path.write_text(dump_cases(cases), encoding="utf-8")


def compute_result(
    case: EvalCase, conn: sqlite3.Connection, schema: DatabaseSchema
) -> ExpectedResult:
    """Run the case's expected SQL through the same validator and executor as the agent."""
    if case.expected_sql is None:
        raise EvalCaseError(f"{case.id}: no expected_sql")
    validation = validate_sql(case.expected_sql, schema)
    if not validation.is_valid:
        raise EvalCaseError(f"{case.id}: invalid SQL: {' '.join(validation.errors)}")
    result = execute_sql(case.expected_sql, conn, schema, max_rows=MAX_EXPECTED_ROWS)
    if result.truncated:
        raise EvalCaseError(f"{case.id}: more than {MAX_EXPECTED_ROWS} rows; narrow the SQL")
    if result.row_count == 0:
        raise EvalCaseError(f"{case.id}: no rows; ground truth must not be empty")
    return ExpectedResult(columns=result.columns, rows=result.rows, row_count=result.row_count)


def rule_chart(case: EvalCase) -> ChartType | None:
    """The chart the agent's rules pick for the expected result (with a share hint when the
    question asks for shares, as the agent does)."""
    if case.expected_result is None:
        return None
    expected = case.expected_result
    df = pd.DataFrame(expected.rows, columns=expected.columns)
    return choose_chart(df, "pie" if share_hint(case.question) else "auto").type
