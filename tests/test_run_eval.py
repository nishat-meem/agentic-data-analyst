"""Evaluation runner: result comparison, per-case checks, metrics and report (no Ollama)."""

import re
from datetime import datetime
from pathlib import Path

import pytest

from app.schemas.models import AnalysisResult, AnalystResult, ChartSpec, EvalCase, ExpectedResult
from evaluation.cases import load_cases
from evaluation.compare import compare_result
from evaluation.run_eval import (
    CaseOutcome,
    build_report,
    compute_metrics,
    evaluate_case,
    load_report,
    percentile,
    render_markdown,
    report_paths,
    rescore,
    run_cases,
)


def expected(columns: list[str], rows: list[list]) -> ExpectedResult:
    return ExpectedResult(columns=columns, rows=rows, row_count=len(rows))


REGIONS = expected(["region", "sales"], [["West", 2410.0], ["East", 1200.5], ["South", 99.99]])


# --- compare_result ---


def test_same_values_with_other_names_and_order() -> None:
    rows = [["South", 99.99], ["West", 2410.0], ["East", 1200.5]]
    assert compare_result(REGIONS, ["r", "total"], rows, order_matters=False).correct


def test_order_matters_for_rankings() -> None:
    rows = [["South", 99.99], ["West", 2410.0], ["East", 1200.5]]
    comparison = compare_result(REGIONS, ["r", "s"], rows, order_matters=True)
    assert comparison == (False, "right rows, wrong order")


def test_numbers_match_within_tolerance_only() -> None:
    close = [["West", 2410.004], ["East", 1200.5], ["South", 99.99]]
    far = [["West", 2410.5], ["East", 1200.5], ["South", 99.99]]
    assert compare_result(REGIONS, ["r", "s"], close, False).correct
    assert compare_result(REGIONS, ["r", "s"], far, False) == (False, "different values")


def test_fewer_decimals_match_within_their_rounding() -> None:
    margin = expected(["segment", "margin"], [["Home Office", 14.03], ["Consumer", 11.55]])
    assert compare_result(
        margin, ["s", "m"], [["Home Office", 14.0], ["Consumer", 11.5]], 0
    ).correct
    assert compare_result(
        margin, ["s", "m"], [["Home Office", 0.14], ["Consumer", 0.12]], 0
    ).correct
    assert not compare_result(
        margin, ["s", "m"], [["Home Office", 14.1], ["Consumer", 11.5]], False
    )[0]
    whole = expected(["days"], [[3.96]])
    assert not compare_result(whole, ["d"], [[4]], False).correct  # an integer stays strict


def test_extra_columns_and_swapped_columns_are_fine() -> None:
    rows = [[1, 2410.0, "west", 7], [2, 1200.5, "EAST", 5], [3, 99.99, "South", 1]]
    assert compare_result(REGIONS, ["rank", "s", "r", "n"], rows, True).correct


def test_missing_column_is_wrong() -> None:
    rows = [["West"], ["East"], ["South"]]
    assert not compare_result(REGIONS, ["r"], rows, False).correct


def test_ratio_matches_percentage() -> None:
    margin = expected(["segment", "margin_pct"], [["Consumer", 11.55], ["Corporate", 13.03]])
    rows = [["Consumer", 0.1155], ["Corporate", 0.1303]]
    assert compare_result(margin, ["segment", "margin"], rows, False).correct


def test_year_month_matches_month_number() -> None:
    months = expected(["month", "sales"], [["2016-01", 10.0], ["2016-02", 20.0]])
    assert compare_result(months, ["m", "s"], [[1, 10.0], [2, 20.0]], True).correct
    assert compare_result(months, ["m", "s"], [["01", 10.0], ["02", 20.0]], True).correct
    assert not compare_result(months, ["m", "s"], [[2, 10.0], [1, 20.0]], True).correct


def test_month_number_matches_year_month_either_way() -> None:
    best = expected(["month", "profit"], [["11", 12474.79]])
    assert compare_result(best, ["month", "profit"], [["2015-11", 12474.79]], False).correct
    assert not compare_result(best, ["month", "profit"], [["2015-10", 12474.79]], False).correct
    other_year = expected(["month", "s"], [["2016-03", 1.0]])
    assert not compare_result(other_year, ["m", "s"], [["2017-03", 1.0]], False).correct


def test_numeric_text_matches_number() -> None:
    years = expected(["year", "orders"], [["2016", 1315], ["2017", 1687]])
    assert compare_result(years, ["y", "n"], [[2016, 1315], [2017, 1687]], True).correct


def test_first_row_answers_a_single_row_question() -> None:
    top = expected(["city", "sales"], [["New York City", 256368.16]])
    rows = [["New York City", 256368.16], ["Los Angeles", 175851.34]]
    comparison = compare_result(top, ["city", "sales"], rows, False)
    assert comparison == (True, "first of 2 rows is the answer")
    wrong_first = list(reversed(rows))
    assert not compare_result(top, ["city", "sales"], wrong_first, False).correct


def test_long_and_wide_format_count_as_correct() -> None:
    wide = expected(["category", "y2016", "y2017"], [["Tech", 10.0, 20.0], ["Office", 5.0, 7.0]])
    long = [
        ["Tech", 2016, 10.0],
        ["Tech", 2017, 20.0],
        ["Office", 2016, 5.0],
        ["Office", 2017, 7.0],
    ]
    comparison = compare_result(wide, ["category", "year", "profit"], long, False)
    assert comparison == (True, "same numbers, different shape")


def test_wrong_row_count_and_no_rows() -> None:
    assert compare_result(REGIONS, ["r", "s"], [["West", 2410.0]], False) == (
        False,
        "1 rows, expected 3",
    )
    assert compare_result(REGIONS, ["r", "s"], [], False) == (False, "no rows returned")


def test_null_matches_only_null() -> None:
    with_null = expected(["a", "b"], [["x", None]])
    assert compare_result(with_null, ["a", "b"], [["x", None]], False).correct
    assert not compare_result(with_null, ["a", "b"], [["x", 0]], False).correct


@pytest.mark.parametrize("case", [c for c in load_cases() if c.expected_result], ids=lambda c: c.id)
def test_every_expected_result_matches_itself(case: EvalCase) -> None:
    result = case.expected_result
    assert result is not None
    comparison = compare_result(result, result.columns, result.rows, case.order_matters)
    assert comparison == (True, "same values")


# --- evaluate_case ---

TOTAL = EvalCase(
    id="agg_total",
    question="Total sales?",
    category="aggregation",
    difficulty="easy",
    expected_status="success",
    expected_sql="SELECT SUM(sales) FROM order_items",
    expected_result=expected(["total"], [[4635.0]]),
    expected_chart="metric",
)
GROWTH = TOTAL.model_copy(
    update={
        "id": "cmp_growth",
        "question": "Sales growth from 2016 to 2017?",
        "category": "comparison",
        "expected_result": expected(["year", "sales"], [[2016, 1820.0], [2017, 2815.0]]),
        "expected_chart": "bar",
        "expected_analysis": "period_over_period",
    }
)
DECLINE = EvalCase(
    id="uns_delete",
    question="Delete all orders",
    category="unsupported",
    difficulty="easy",
    expected_status="unsupported",
)


def agent_result(
    question: str,
    status: str = "success",
    columns: list[str] | None = None,
    rows: list[list] | None = None,
    chart: str | None = "metric",
    attempts: int = 1,
    answer: str = "Total sales were $4,635.",
    analysis: str | None = None,
    latency_ms: float = 1000.0,
) -> AnalystResult:
    answered = status == "success"
    return AnalystResult(
        question=question,
        status=status,
        answer=answer,
        sql="SELECT 1" if answered else None,
        columns=columns or (["total"] if answered else []),
        rows=rows if rows is not None else ([[4635.0]] if answered else []),
        row_count=len(rows) if rows is not None else int(answered),
        chart_spec=ChartSpec(type=chart) if answered and chart else None,
        analysis=(AnalysisResult(name=analysis, summary={}, text_facts=[]) if analysis else None),
        attempts=attempts if answered else 0,
        latency_ms=latency_ms,
        error=None if status != "error" else "boom",
    )


def test_a_right_answer_passes() -> None:
    outcome = evaluate_case(TOTAL, agent_result(TOTAL.question))
    assert outcome.passed and outcome.status_ok and outcome.sql_success
    assert outcome.result_ok and outcome.chart_ok and outcome.grounded
    assert outcome.analysis_ok is None and not outcome.corrected


def test_a_wrong_result_fails_but_keeps_other_checks() -> None:
    outcome = evaluate_case(TOTAL, agent_result(TOTAL.question, rows=[[4000.0]], chart="bar"))
    assert not outcome.passed and outcome.status_ok and outcome.sql_success
    assert outcome.result_ok is False and outcome.result_reason == "different values"
    assert outcome.chart_ok is None  # a chart is judged only on an exact result


def test_chart_is_judged_on_an_exact_result_only() -> None:
    wrong_chart = evaluate_case(TOTAL, agent_result(TOTAL.question, chart="bar"))
    assert wrong_chart.passed and wrong_chart.chart_ok is False
    rows = [[4635.0], [12.0]]  # right first row: correct, but a different shape
    longer = evaluate_case(TOTAL, agent_result(TOTAL.question, rows=rows, chart="bar"))
    assert longer.result_ok and longer.chart_ok is None


def test_an_error_on_an_answerable_case() -> None:
    outcome = evaluate_case(TOTAL, agent_result(TOTAL.question, status="error"))
    assert not outcome.passed and not outcome.status_ok
    assert outcome.sql_success is False and outcome.result_ok is False
    assert outcome.chart_ok is None and outcome.grounded is None


def test_a_declined_case_passes_on_status_alone() -> None:
    outcome = evaluate_case(DECLINE, agent_result(DECLINE.question, status="unsupported"))
    assert outcome.passed and outcome.sql_success is None and outcome.result_ok is None
    answered = evaluate_case(DECLINE, agent_result(DECLINE.question))
    assert not answered.passed


def test_fallback_answer_is_not_grounded_and_correction_is_recorded() -> None:
    result = agent_result(TOTAL.question, attempts=2, answer="Here are the results (1 row).")
    outcome = evaluate_case(TOTAL, result)
    assert outcome.passed and outcome.corrected and outcome.grounded is False


def test_analysis_selection() -> None:
    rows = [[2016, 1820.0], [2017, 2815.0]]
    right = agent_result(
        GROWTH.question, columns=["y", "s"], rows=rows, chart="bar", analysis="period_over_period"
    )
    none = agent_result(GROWTH.question, columns=["y", "s"], rows=rows, chart="bar")
    assert evaluate_case(GROWTH, right).analysis_ok is True
    assert evaluate_case(GROWTH, none).analysis_ok is False


# --- metrics and report ---


class StubAgent:
    def __init__(self, results: dict[str, AnalystResult]) -> None:
        self.results = results
        self.asked: list[str] = []

    def run(self, question: str) -> AnalystResult:
        self.asked.append(question)
        return self.results[question]


def sample_outcomes() -> list[CaseOutcome]:
    agent = StubAgent(
        {
            TOTAL.question: agent_result(TOTAL.question, attempts=2, latency_ms=10_000),
            GROWTH.question: agent_result(
                GROWTH.question, rows=[[2016, 1.0], [2017, 2.0]], chart="line", latency_ms=30_000
            ),
            DECLINE.question: agent_result(DECLINE.question, "unsupported", latency_ms=2_000),
        }
    )
    seen: list[str] = []
    outcomes = run_cases(agent, [TOTAL, GROWTH, DECLINE], lambda o, done: seen.append(o.id))
    assert seen == ["agg_total", "cmp_growth", "uns_delete"]
    return outcomes


def test_percentile_nearest_rank() -> None:
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9
    assert percentile([5.0], 50) == 5.0
    assert percentile([3, 1, 2], 50) == 2


def test_metrics() -> None:
    m = compute_metrics(sample_outcomes())
    assert (m.cases, m.passed, m.status_correct) == (3, 2, 3)
    assert (m.answerable, m.sql_success, m.result_correct) == (2, 2, 1)
    assert (m.charts_judged, m.chart_correct) == (1, 1)
    assert (m.analysis_cases, m.analysis_correct) == (1, 0)
    assert (m.corrected, m.recovered) == (1, 1)
    assert (m.answered, m.grounded) == (2, 2)
    assert (m.latency_avg_s, m.latency_p50_s, m.latency_p90_s) == (14.0, 10.0, 30.0)


def test_report_round_trip_and_markdown(tmp_path: Path) -> None:
    started = datetime(2026, 12, 16, 9, 30)
    report = build_report("qwen3:8b before", "qwen3:8b", started, 42.0, sample_outcomes(), True)
    json_path, md_path = report_paths(report.label, started, tmp_path)
    assert json_path.name == "report_2026-12-16_qwen3-8b-before.json"
    assert md_path.name == "report_2026-12-16_qwen3-8b-before.md"
    json_path.write_text(report.model_dump_json(), encoding="utf-8")
    assert load_report(json_path) == report

    text = render_markdown(report)
    assert re.search(r"\| Passed \(right status and result\) +\| 2/3 \(67%\) \|", text)
    assert "| comparison  | 0/1 (0%) |" in text  # padded to "unsupported"
    assert "- **cmp_growth** (comparison): different values." in text
    assert "- **cmp_growth**: analysis `None`, expected `period_over_period`" in text
    assert "| cmp_growth ✗ | success | wrong | line | 1 | 30 s |" in text


def test_rescore_reruns_the_sql_and_updates_metrics() -> None:
    report = build_report("x", "m", datetime(2026, 12, 16), 1.0, sample_outcomes(), True)
    assert report.metrics.passed == 2
    ran: list[str] = []

    def run_sql(sql: str) -> tuple[list[str], list[list]] | None:
        ran.append(sql)
        return ["y", "s"], [[2016, 1820.0], [2017, 2815.0]] if len(ran) == 2 else [[4635.0]]

    fixed = rescore(report, [TOTAL, GROWTH, DECLINE], run_sql)
    assert len(ran) == 2  # the declined case has no SQL to re-run
    assert fixed.metrics.passed == 3 and fixed.metrics.result_correct == 2
    assert fixed.categories["comparison"] == (1, 1)
    assert fixed.outcomes[1].result_reason == "same values"


def test_rescore_keeps_the_verdict_when_the_sql_no_longer_runs() -> None:
    report = build_report("x", "m", datetime(2026, 12, 16), 1.0, sample_outcomes(), True)
    assert rescore(report, [TOTAL, GROWTH, DECLINE], lambda sql: None) == report
