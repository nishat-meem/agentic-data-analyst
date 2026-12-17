"""Performance figures in the evaluation report: step times, memory, /dashboard timing."""

import json
import tracemalloc
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.models import AnalystResult, EvalCase, ExpectedResult, TraceEvent
from evaluation.performance import (
    DASHBOARD_FILTERS,
    Timing,
    compute_performance,
    measure_dashboard,
    node_times,
    render_performance,
)
from evaluation.run_eval import build_report, load_report, render_markdown, run_cases


def event(node: str, ms: float, status: str = "ok") -> TraceEvent:
    return TraceEvent(node=node, status=status, detail="", duration_ms=ms)


def test_node_times_sum_repeated_steps() -> None:
    trace = [
        event("generate_sql", 30_000),
        event("validate_sql", 2, "error"),
        event("generate_sql", 20_000),
        event("validate_sql", 3),
        event("execute_sql", 15.5),
    ]
    assert node_times(trace) == {"generate_sql": 50_000, "validate_sql": 5, "execute_sql": 15.5}


def test_compute_performance() -> None:
    perf = compute_performance(
        latencies_ms=[40_000, 60_000, 500],
        node_ms=[
            {"generate_sql": 30_000, "generate_answer": 9_000},
            {"generate_sql": 50_000, "generate_answer": 10_000},
            {"classify_intent": 500},
        ],
        memory_mb=[2.0, 4.0, None],
    )
    assert perf.total_latency_s == 100.5
    assert [n.node for n in perf.nodes] == ["generate_sql", "generate_answer", "classify_intent"]
    sql = perf.nodes[0]
    assert (sql.count, sql.avg_ms, sql.max_ms) == (2, 40_000, 50_000)
    assert sql.share_pct == round(100 * 80_000 / 99_500, 1)
    assert sum(n.share_pct for n in perf.nodes) == 100.0
    assert (perf.memory_avg_mb, perf.memory_max_mb) == (3.0, 4.0)
    assert perf.dashboard is None


def test_memory_is_none_when_not_measured() -> None:
    perf = compute_performance([1.0], [{}], [None])
    assert perf.memory_avg_mb is None and perf.nodes == []


class Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


def test_measure_dashboard_times_every_filter_set_after_a_warm_up() -> None:
    calls: list[dict[str, str]] = []

    def get(params: dict[str, str]) -> Response:
        calls.append(params)
        return Response(422 if params.get("region") == "West" else 200)

    result = measure_dashboard(get, repeats=2)

    assert len(calls) == 1 + 2 * len(DASHBOARD_FILTERS)
    assert result is not None and result.count == 2 * (len(DASHBOARD_FILTERS) - 1)
    assert measure_dashboard(lambda params: Response(503)) is None


def test_measure_dashboard_through_the_real_api(sample_db: Path) -> None:
    """The fixture DB covers 2016-2017, East/West and Technology: every filter set works."""
    client = TestClient(create_app(llm=FakeLLM(), sales_db_path=sample_db))

    result = measure_dashboard(lambda p: client.get("/dashboard", params=p), repeats=1)

    assert result is not None and result.count == len(DASHBOARD_FILTERS)
    assert 0 < result.avg_ms < 5_000


CASE = EvalCase(
    id="agg_total",
    question="Total sales?",
    category="aggregation",
    difficulty="easy",
    expected_status="success",
    expected_sql="SELECT SUM(sales) FROM order_items",
    expected_result=ExpectedResult(columns=["total"], rows=[[4635.0]], row_count=1),
    expected_chart="metric",
)


class AllocatingAgent:
    """Answers correctly and allocates `mb` megabytes while doing so."""

    def __init__(self, mb: int) -> None:
        self.mb = mb

    def run(self, question: str) -> AnalystResult:
        scratch = bytearray(self.mb * 2**20)
        del scratch
        return AnalystResult(
            question=question,
            status="success",
            answer="Total sales were $4,635.",
            sql="SELECT 1",
            columns=["total"],
            rows=[[4635.0]],
            row_count=1,
            trace=[event("generate_sql", 1200), event("generate_answer", 300)],
            latency_ms=1600,
        )


def test_run_cases_measures_peak_memory_and_stops_tracing() -> None:
    outcomes = run_cases(AllocatingAgent(8), [CASE], measure_memory=True)

    assert outcomes[0].peak_memory_mb is not None and outcomes[0].peak_memory_mb >= 8
    assert outcomes[0].node_ms == {"generate_sql": 1200, "generate_answer": 300}
    assert not tracemalloc.is_tracing()
    assert run_cases(AllocatingAgent(1), [CASE])[0].peak_memory_mb is None


def test_report_has_a_performance_section(tmp_path: Path) -> None:
    outcomes = run_cases(AllocatingAgent(1), [CASE, CASE], measure_memory=True)
    dashboard = Timing(count=20, avg_ms=45.2, p50_ms=40.0, p90_ms=80.0, max_ms=95.0)
    report = build_report("perf", "m", datetime(2026, 12, 16), 60.0, outcomes, True, dashboard)

    perf = report.performance
    assert perf is not None and perf.dashboard == dashboard
    assert perf.total_latency_s == 3.2 and perf.nodes[0].node == "generate_sql"

    text = render_markdown(report)
    assert "## Performance" in text
    assert "| generate_sql | 2 | 1.2 s | 1.2 s | 1.2 s | 80.0% |" in text
    assert "`/dashboard` (20 requests, 4 filter sets): avg 45 ms" in text
    assert "Peak Python memory per question" in text
    assert text.index("## Performance") < text.index("## Failures")


def test_render_skips_what_was_not_measured() -> None:
    perf = compute_performance([1000.0], [{"generate_sql": 900.0}], [None])
    lines = "\n".join(render_performance(perf, 1, 60.0))
    assert "memory" not in lines and "/dashboard" not in lines
    assert "| generate_sql | 1 | 900 ms |" in lines


def test_reports_from_before_step_21_still_load(tmp_path: Path) -> None:
    outcomes = run_cases(AllocatingAgent(1), [CASE])
    report = build_report("old", "m", datetime(2026, 12, 16), 1.0, outcomes, True)
    data = json.loads(report.model_dump_json())
    del data["performance"]
    for outcome in data["outcomes"]:
        del outcome["node_ms"], outcome["peak_memory_mb"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    old = load_report(path)
    assert old.performance is None and old.outcomes[0].node_ms == {}
    assert "## Performance" not in render_markdown(old)
