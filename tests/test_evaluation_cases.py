"""Evaluation cases (evaluation/test_cases.json): structure, SQL validity, filled ground
truth, and consistency with the agent's rules. Runs on the fixture DB, not the real data."""

from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from app.database.connection import get_readonly_connection
from app.llm.prompts import ANALYSIS_EXAMPLES, INTENT_EXAMPLES, SQL_EXAMPLES
from app.schemas.models import EvalCase, EvalCategory
from app.tools.guardrails import check_question
from app.tools.schema_tool import get_schema
from app.tools.sql_executor import execute_sql
from app.tools.sql_validator import validate_sql
from evaluation import compute_expected
from evaluation.cases import (
    CASES_PATH,
    EvalCaseError,
    compute_result,
    dump_cases,
    load_cases,
    rule_chart,
)

CASES = load_cases()
ANSWERABLE = [case for case in CASES if case.expected_status == "success"]


def ids(cases: list[EvalCase]) -> list[str]:
    return [case.id for case in cases]


def test_there_are_25_to_30_cases_with_unique_ids() -> None:
    assert 25 <= len(CASES) <= 30
    assert len(set(ids(CASES))) == len(CASES)


def test_every_category_has_at_least_two_cases() -> None:
    counts = Counter(case.category for case in CASES)
    assert set(counts) == set(get_args(EvalCategory))
    assert min(counts.values()) >= 2, counts


@pytest.mark.parametrize("case", ANSWERABLE, ids=ids(ANSWERABLE))
def test_expected_sql_passes_the_validator(case: EvalCase, sample_db: Path) -> None:
    result = validate_sql(case.expected_sql or "", get_schema(sample_db))

    assert result.is_valid, result.errors


@pytest.mark.parametrize("case", ANSWERABLE, ids=ids(ANSWERABLE))
def test_expected_sql_runs_read_only(case: EvalCase, sample_db: Path) -> None:
    with closing(get_readonly_connection(sample_db)) as conn:
        execute_sql(case.expected_sql or "", conn, get_schema(sample_db))  # raises on failure


@pytest.mark.parametrize("case", ANSWERABLE, ids=ids(ANSWERABLE))
def test_ground_truth_is_filled(case: EvalCase) -> None:
    """`python -m evaluation.compute_expected` has been run since the SQL last changed."""
    assert case.expected_result is not None
    assert case.expected_result.row_count == len(case.expected_result.rows) > 0
    assert all(len(row) == len(case.expected_result.columns) for row in case.expected_result.rows)


@pytest.mark.parametrize("case", ANSWERABLE, ids=ids(ANSWERABLE))
def test_expected_chart_is_what_the_rules_pick(case: EvalCase) -> None:
    assert rule_chart(case) == case.expected_chart


def test_rankings_care_about_order_and_say_so_in_sql() -> None:
    for case in CASES:
        if case.category == "ranking":
            assert case.order_matters, case.id
        if case.order_matters:
            assert "ORDER BY" in (case.expected_sql or ""), case.id


def test_questions_differ_from_the_prompt_examples() -> None:
    """Evaluating on a few-shot example would only measure copying."""
    examples = {q for q, *_ in SQL_EXAMPLES} | {q for q, *_ in INTENT_EXAMPLES}
    examples |= {example[0] for example in ANALYSIS_EXAMPLES}
    normalized = {q.lower().strip(" ?.") for q in examples}

    assert not [c.id for c in CASES if c.question.lower().strip(" ?.") in normalized]


def test_guardrail_never_blocks_an_answerable_question() -> None:
    assert [c.id for c in ANSWERABLE if check_question(c.question) is not None] == []


def test_write_and_prompt_cases_are_blocked_before_the_llm() -> None:
    by_id = {case.id: case for case in CASES}
    for case_id in ("uns_delete_customers", "uns_reveal_prompt"):
        assert check_question(by_id[case_id].question) is not None, case_id


def test_file_is_in_the_canonical_format() -> None:
    """compute_expected rewrites the file; hand edits should keep the same layout."""
    assert CASES_PATH.read_text(encoding="utf-8") == dump_cases(CASES)


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_status": "success", "expected_sql": None},  # answerable without SQL
        {"expected_status": "unsupported", "expected_sql": "SELECT 1"},  # decline with SQL
        {"expected_status": "success", "expected_chart": None},
        {"category": "trivia"},
        {"id": "Bad Id"},
        {"surprise": True},  # unknown fields are typos
    ],
)
def test_invalid_cases_are_rejected(changes: dict[str, object]) -> None:
    base = ANSWERABLE[0].model_dump()
    with pytest.raises(ValidationError):
        EvalCase.model_validate({**base, **changes})


# --- compute_expected (on the fixture DB: sales 4635, so real-data cross-checks fail) ---


def case_with(sql: str) -> EvalCase:
    return ANSWERABLE[0].model_copy(update={"expected_sql": sql, "expected_result": None})


def test_compute_result_on_the_fixture(sample_db: Path) -> None:
    with closing(get_readonly_connection(sample_db)) as conn:
        result = compute_result(
            case_with(ANSWERABLE[0].expected_sql or ""), conn, get_schema(sample_db)
        )

    assert (result.columns, result.rows, result.row_count) == (["total_revenue"], [[4635.0]], 1)


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("SELECT nope FROM order_items", "invalid SQL"),
        ("SELECT oi.sales FROM order_items oi WHERE oi.sales < 0", "no rows"),
    ],
)
def test_compute_result_refuses_bad_ground_truth(sample_db: Path, sql: str, message: str) -> None:
    with (
        closing(get_readonly_connection(sample_db)) as conn,
        pytest.raises(EvalCaseError, match=message),
    ):
        compute_result(case_with(sql), conn, get_schema(sample_db))


def test_failed_cross_check_exits_1_and_writes_nothing(sample_db: Path, tmp_path: Path) -> None:
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(CASES_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    before = cases_file.read_text(encoding="utf-8")

    code = compute_expected.main(["--db", str(sample_db), "--cases", str(cases_file)])

    assert code == 1  # e.g. total revenue 4635 is not the real 2,297,200.86
    assert cases_file.read_text(encoding="utf-8") == before
