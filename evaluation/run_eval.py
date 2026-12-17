"""Run the real agent on every evaluation case and write a report.

python -m evaluation.run_eval                          # all cases, model from .env
python -m evaluation.run_eval --model llama3.2 --label llama
python -m evaluation.run_eval --ids agg_order_count rank_top5_products_by_sales

Writes `evaluation/reports/report_<date>_<label>.json` (after every case, so a long run
can be inspected or survives a crash) and a `.md` report at the end, then prints the
metrics table. Takes about 1 to 1.5 hours with qwen3:8b on CPU.
"""

import argparse
import json
import re
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from app.config import get_settings
from app.schemas.models import AnalystResult, EvalCase
from evaluation.cases import CASES_PATH, load_cases
from evaluation.compare import compare_result
from evaluation.performance import (
    Performance,
    Timing,
    compute_performance,
    measure_dashboard,
    node_times,
    percentile,
    render_performance,
)

REPORTS_DIR = Path(__file__).parent / "reports"
FALLBACK_PREFIX = "Here are the results"  # generate_answer's text when the LLM's isn't grounded
SAME_SHAPE = "same values"  # compare_result's reason for an exact match
WARMUP_QUESTION = "How many products are there?"  # loads the model; not an evaluation case


class Agent(Protocol):
    def run(self, question: str) -> AnalystResult: ...


class CaseOutcome(BaseModel):
    """One case's result. Checks that don't apply to the case are None."""

    id: str
    category: str
    difficulty: str
    question: str
    expected_status: str
    status: str
    status_ok: bool
    sql: str | None
    sql_success: bool | None  # answerable cases: the agent ran SQL and answered
    result_ok: bool | None
    result_reason: str
    expected_chart: str | None
    chart: str | None
    chart_ok: bool | None  # judged only when the result has the expected shape and values
    expected_analysis: str | None
    analysis: str | None
    analysis_ok: bool | None
    attempts: int
    corrected: bool  # needed at least one SQL correction
    grounded: bool | None  # answered in the LLM's words, not the fallback text
    answer: str
    error: str | None
    latency_ms: float
    passed: bool  # right status, and for answerable cases the right result
    node_ms: dict[str, float] = {}  # time per agent step (corrections summed)
    peak_memory_mb: float | None = None  # Python memory peak while answering


class Metrics(BaseModel):
    cases: int
    passed: int
    status_correct: int
    answerable: int
    sql_success: int
    result_correct: int
    charts_judged: int
    chart_correct: int
    analysis_cases: int
    analysis_correct: int
    corrected: int
    recovered: int  # corrected and still answered correctly
    answered: int
    grounded: int
    latency_avg_s: float
    latency_p50_s: float
    latency_p90_s: float


class Report(BaseModel):
    label: str
    model: str
    started_at: str
    finished: bool
    duration_s: float
    metrics: Metrics
    categories: dict[str, tuple[int, int]]  # category -> (passed, cases)
    outcomes: list[CaseOutcome]
    performance: Performance | None = None  # absent in reports from before Step 21


def evaluate_case(
    case: EvalCase, result: AnalystResult, peak_memory_mb: float | None = None
) -> CaseOutcome:
    answerable = case.expected_status == "success"
    answered = result.status == "success"
    status_ok = result.status == case.expected_status

    result_ok: bool | None = None
    reason = ""
    if answerable and case.expected_result is not None:
        if answered:
            comparison = compare_result(
                case.expected_result, result.columns, result.rows, case.order_matters
            )
            result_ok, reason = comparison.correct, comparison.reason
        else:
            result_ok, reason = False, f"status {result.status}"

    chart = result.chart_spec.type if result.chart_spec else None
    analysis = result.analysis.name if result.analysis else None
    return CaseOutcome(
        id=case.id,
        category=case.category,
        difficulty=case.difficulty,
        question=case.question,
        expected_status=case.expected_status,
        status=result.status,
        status_ok=status_ok,
        sql=result.sql,
        sql_success=(answered and result.sql is not None) if answerable else None,
        result_ok=result_ok,
        result_reason=reason,
        expected_chart=case.expected_chart,
        chart=chart,
        chart_ok=(chart == case.expected_chart) if reason == SAME_SHAPE else None,
        expected_analysis=case.expected_analysis,
        analysis=analysis,
        analysis_ok=(analysis == case.expected_analysis) if case.expected_analysis else None,
        attempts=result.attempts,
        corrected=result.attempts >= 2,
        grounded=not result.answer.startswith(FALLBACK_PREFIX) if answered else None,
        answer=result.answer,
        error=result.error,
        latency_ms=result.latency_ms,
        passed=status_ok and result_ok is not False,
        node_ms=node_times(result.trace),
        peak_memory_mb=peak_memory_mb,
    )


def compute_metrics(outcomes: list[CaseOutcome]) -> Metrics:
    def count(flag: Callable[[CaseOutcome], bool | None]) -> int:
        return sum(1 for o in outcomes if flag(o))

    seconds = [o.latency_ms / 1000 for o in outcomes] or [0.0]
    return Metrics(
        cases=len(outcomes),
        passed=count(lambda o: o.passed),
        status_correct=count(lambda o: o.status_ok),
        answerable=count(lambda o: o.expected_status == "success"),
        sql_success=count(lambda o: o.sql_success),
        result_correct=count(lambda o: o.result_ok),
        charts_judged=count(lambda o: o.chart_ok is not None),
        chart_correct=count(lambda o: o.chart_ok),
        analysis_cases=count(lambda o: o.analysis_ok is not None),
        analysis_correct=count(lambda o: o.analysis_ok),
        corrected=count(lambda o: o.corrected),
        recovered=count(lambda o: o.corrected and o.passed and o.status == "success"),
        answered=count(lambda o: o.grounded is not None),
        grounded=count(lambda o: o.grounded),
        latency_avg_s=round(statistics.fmean(seconds), 1),
        latency_p50_s=round(statistics.median(seconds), 1),
        latency_p90_s=round(percentile(seconds, 90), 1),
    )


def category_scores(outcomes: list[CaseOutcome]) -> dict[str, tuple[int, int]]:
    scores: dict[str, tuple[int, int]] = {}
    for o in outcomes:
        passed, total = scores.get(o.category, (0, 0))
        scores[o.category] = (passed + o.passed, total + 1)
    return scores


def build_report(
    label: str,
    model: str,
    started: datetime,
    duration_s: float,
    outcomes: list[CaseOutcome],
    finished: bool,
    dashboard: Timing | None = None,
) -> Report:
    performance = compute_performance(
        [o.latency_ms for o in outcomes],
        [o.node_ms for o in outcomes],
        [o.peak_memory_mb for o in outcomes],
        dashboard,
    )
    return Report(
        label=label,
        model=model,
        started_at=started.isoformat(timespec="seconds"),
        finished=finished,
        duration_s=round(duration_s, 1),
        metrics=compute_metrics(outcomes),
        categories=category_scores(outcomes),
        outcomes=outcomes,
        performance=performance,
    )


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def metrics_rows(m: Metrics) -> list[tuple[str, str]]:
    return [
        ("Passed (right status and result)", _share(m.passed, m.cases)),
        ("Status correct", _share(m.status_correct, m.cases)),
        ("SQL success (answerable)", _share(m.sql_success, m.answerable)),
        ("Result correct (answerable)", _share(m.result_correct, m.answerable)),
        ("Chart as expected (exact results)", _share(m.chart_correct, m.charts_judged)),
        ("Analysis as expected", _share(m.analysis_correct, m.analysis_cases)),
        ("Recovered after a SQL correction", _share(m.recovered, m.corrected)),
        ("Answer in the LLM's words", _share(m.grounded, m.answered)),
        ("Latency avg / p50 / p90", f"{m.latency_avg_s} / {m.latency_p50_s} / {m.latency_p90_s} s"),
    ]


def format_table(rows: list[tuple[str, str]], headers: tuple[str, str]) -> str:
    """A markdown table (also readable as plain text in the console)."""
    width = max(len(headers[0]), *(len(r[0]) for r in rows))
    lines = [f"| {headers[0]:<{width}} | {headers[1]} |", f"|{'-' * (width + 2)}|---|"]
    lines += [f"| {name:<{width}} | {value} |" for name, value in rows]
    return "\n".join(lines)


def _failure_line(o: CaseOutcome) -> str:
    if not o.status_ok:
        why = f"status `{o.status}`, expected `{o.expected_status}`"
        if o.error:
            why += f": {o.error}"
    else:
        why = o.result_reason
    return f"- **{o.id}** ({o.category}): {why}. Q: {o.question}"


def render_markdown(report: Report) -> str:
    m = report.metrics
    lines = [
        f"# Evaluation report: {report.label}",
        "",
        f"Model `{report.model}` · started {report.started_at} · "
        f"{m.cases} cases in {report.duration_s / 60:.0f} min",
        "",
        "## Metrics",
        "",
        format_table(metrics_rows(m), ("Metric", "Value")),
        "",
        "## By category",
        "",
        format_table(
            [(c, _share(p, t)) for c, (p, t) in sorted(report.categories.items())],
            ("Category", "Passed"),
        ),
        "",
    ]
    if report.performance:
        lines += [*render_performance(report.performance, m.cases, report.duration_s), ""]
    lines += ["## Failures", ""]
    failures = [o for o in report.outcomes if not o.passed]
    lines += [_failure_line(o) for o in failures] or ["None."]
    lines += ["", "## Notes", ""]
    notes = (
        [
            f"- **{o.id}**: chart `{o.chart}`, expected `{o.expected_chart}`"
            for o in report.outcomes
            if o.chart_ok is False
        ]
        + [
            f"- **{o.id}**: analysis `{o.analysis}`, expected `{o.expected_analysis}`"
            for o in report.outcomes
            if o.analysis_ok is False
        ]
        + [
            f"- **{o.id}**: correct, {o.result_reason}"
            for o in report.outcomes
            if o.result_ok and o.result_reason != SAME_SHAPE
        ]
    )
    lines += notes or ["None."]
    lines += ["", "## Per case", ""]
    lines += [
        "| Case | Status | Result | Chart | Attempts | Time |",
        "|---|---|---|---|---|---|",
    ]
    for o in report.outcomes:
        result = {True: "ok", False: "wrong", None: "-"}[o.result_ok]
        chart = o.chart or "-"
        mark = "" if o.passed else " ✗"
        lines.append(
            f"| {o.id}{mark} | {o.status} | {result} | {chart} | {o.attempts} | "
            f"{o.latency_ms / 1000:.0f} s |"
        )
    return "\n".join(lines) + "\n"


def report_paths(label: str, started: datetime, directory: Path) -> tuple[Path, Path]:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-") or "run"
    stem = f"report_{started:%Y-%m-%d}_{safe}"
    return directory / f"{stem}.json", directory / f"{stem}.md"


def run_cases(
    agent: Agent,
    cases: list[EvalCase],
    on_outcome: Callable[[CaseOutcome, list[CaseOutcome]], None] | None = None,
    measure_memory: bool = False,
) -> list[CaseOutcome]:
    """Ask every case. With `measure_memory`, tracemalloc records each question's peak
    Python memory (it slows Python code a little; the LLM's time is unaffected)."""
    outcomes: list[CaseOutcome] = []
    started_tracing = measure_memory and not tracemalloc.is_tracing()
    if started_tracing:
        tracemalloc.start()
    try:
        for case in cases:
            outcome = _run_case(agent, case, measure_memory)
            outcomes.append(outcome)
            if on_outcome:
                on_outcome(outcome, outcomes)
    finally:
        if started_tracing:
            tracemalloc.stop()
    return outcomes


def _run_case(agent: Agent, case: EvalCase, measure_memory: bool) -> CaseOutcome:
    if not measure_memory:
        return evaluate_case(case, agent.run(case.question))
    tracemalloc.reset_peak()
    baseline = tracemalloc.get_traced_memory()[0]
    result = agent.run(case.question)
    peak = tracemalloc.get_traced_memory()[1]
    return evaluate_case(case, result, round((peak - baseline) / 2**20, 1))


def rescore(
    report: Report,
    cases: list[EvalCase],
    run_sql: Callable[[str], tuple[list[str], list[list[Any]]] | None],
) -> Report:
    """Re-check every answered case's result with the current comparator and expected
    results, by running its recorded SQL again (read-only, deterministic: no LLM). SQL that
    no longer runs (`run_sql` gives None, e.g. a newer validator rule) keeps its verdict."""
    by_id = {case.id: case for case in cases}
    outcomes = []
    for outcome in report.outcomes:
        case = by_id.get(outcome.id)
        if case and case.expected_result and outcome.status == "success" and outcome.sql:
            ran = run_sql(outcome.sql)
            if ran is None:
                if outcome.result_reason != SAME_SHAPE:
                    outcome = outcome.model_copy(update={"chart_ok": None})
                outcomes.append(outcome)
                continue
            columns, rows = ran
            comparison = compare_result(case.expected_result, columns, rows, case.order_matters)
            chart_ok = None
            if comparison.reason == SAME_SHAPE:
                chart_ok = outcome.chart == case.expected_chart
            outcome = outcome.model_copy(
                update={
                    "chart_ok": chart_ok,
                    "expected_chart": case.expected_chart,
                    "result_ok": comparison.correct,
                    "result_reason": comparison.reason,
                    "passed": outcome.status_ok and comparison.correct,
                }
            )
        outcomes.append(outcome)
    return report.model_copy(
        update={
            "outcomes": outcomes,
            "metrics": compute_metrics(outcomes),
            "categories": category_scores(outcomes),
        }
    )


def _rescore_file(path: Path, cases: list[EvalCase]) -> int:
    from contextlib import closing

    from app.database.connection import get_readonly_connection
    from app.tools.schema_tool import get_schema
    from app.tools.sql_executor import SQLExecutionError, execute_sql

    db_path = get_settings().sales_db_path
    schema = get_schema(db_path)
    with closing(get_readonly_connection(db_path)) as conn:

        def run_sql(sql: str) -> tuple[list[str], list[list[Any]]] | None:
            try:
                result = execute_sql(sql, conn, schema)
            except SQLExecutionError as exc:
                print(f"Kept the recorded verdict, the SQL no longer runs: {exc}")
                return None
            return result.columns, result.rows

        report = rescore(load_report(path), cases, run_sql)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    path.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(format_table(metrics_rows(report.metrics), ("Metric", "Value")))
    print(f"\nRescored: {path.with_suffix('.md')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the agent on the test cases.")
    parser.add_argument("--model", help="Ollama model (default: OLLAMA_MODEL from .env)")
    parser.add_argument("--label", help="Report name suffix (default: the model name)")
    parser.add_argument("--ids", nargs="+", help="Only these case ids")
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR)
    parser.add_argument("--no-warmup", action="store_true", help="Skip the model warm-up")
    parser.add_argument("--no-memory", action="store_true", help="Skip tracemalloc")
    parser.add_argument(
        "--rescore", type=Path, help="Re-check a report's results (no LLM) and rewrite it"
    )
    args = parser.parse_args(argv)
    if args.rescore:
        return _rescore_file(args.rescore, load_cases(args.cases))

    from app.agents.analyst import AnalystAgent  # heavy imports only for a real run
    from app.llm.client import OllamaClient

    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"ollama_model": args.model})
    cases = load_cases(args.cases)
    if args.ids:
        unknown = set(args.ids) - {c.id for c in cases}
        if unknown:
            print(f"Unknown case ids: {', '.join(sorted(unknown))}")
            return 2
        cases = [c for c in cases if c.id in set(args.ids)]

    label = args.label or settings.ollama_model
    llm = OllamaClient(settings)
    agent = AnalystAgent(llm, settings=settings)
    started = datetime.now()
    json_path, md_path = report_paths(label, started, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Model {settings.ollama_model}, {len(cases)} cases -> {json_path}", flush=True)

    if not args.no_warmup:
        warm = agent.run(WARMUP_QUESTION)
        print(f"Warm-up: {warm.status} in {warm.latency_ms / 1000:.0f} s", flush=True)
    clock = time.perf_counter()

    def save(outcome: CaseOutcome, done: list[CaseOutcome]) -> None:
        mark = "PASS" if outcome.passed else "FAIL"
        detail = outcome.result_reason or outcome.status
        print(
            f"[{len(done):>2}/{len(cases)}] {mark} {outcome.id:<36} "
            f"{outcome.latency_ms / 1000:>5.0f} s  {detail}",
            flush=True,
        )
        partial = build_report(
            label, settings.ollama_model, started, time.perf_counter() - clock, done, False
        )
        json_path.write_text(partial.model_dump_json(indent=2), encoding="utf-8")

    outcomes = run_cases(agent, cases, save, measure_memory=not args.no_memory)
    duration = time.perf_counter() - clock
    dashboard = _time_dashboard(llm, agent, settings.sales_db_path)
    report = build_report(
        label, settings.ollama_model, started, duration, outcomes, True, dashboard
    )
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print()
    print(format_table(metrics_rows(report.metrics), ("Metric", "Value")))
    print(f"\nReport: {md_path}")
    return 0


def _time_dashboard(llm: Any, agent: Any, db_path: Path) -> Timing | None:
    """`/dashboard` response times through the real API stack, in this process."""
    from fastapi.testclient import TestClient

    from app.main import create_app

    client = TestClient(create_app(llm=llm, sales_db_path=db_path, agent=agent))
    return measure_dashboard(lambda params: client.get("/dashboard", params=params))


def load_report(path: Path) -> Report:
    return Report.model_validate(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    sys.exit(main())
