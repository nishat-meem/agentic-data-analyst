"""Performance figures for the evaluation report: time per agent step (from each answer's
trace), peak Python memory per question (`tracemalloc`) and `/dashboard` response times.

Memory covers this process only (agent, pandas, Plotly): the model runs inside Ollama.
"""

import math
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from app.schemas.models import TraceEvent

# Dashboard requests timed per run: the full range and typical filter combinations.
DASHBOARD_FILTERS: list[dict[str, str]] = [
    {},
    {"start": "2017-01-01", "end": "2017-12-31"},
    {"region": "West"},
    {"start": "2016-01-01", "end": "2016-12-31", "region": "East", "category": "Technology"},
]
DASHBOARD_REPEATS = 5


class Timing(BaseModel):
    count: int
    avg_ms: float
    p50_ms: float
    p90_ms: float
    max_ms: float


class NodeTiming(Timing):
    node: str
    share_pct: float  # of all time spent in agent steps


class Performance(BaseModel):
    total_latency_s: float  # all questions, end to end
    nodes: list[NodeTiming]  # slowest share first
    memory_avg_mb: float | None = None  # peak per question, averaged
    memory_max_mb: float | None = None
    dashboard: Timing | None = None


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def timing(values_ms: Sequence[float]) -> Timing:
    return Timing(
        count=len(values_ms),
        avg_ms=round(statistics.fmean(values_ms), 1),
        p50_ms=round(statistics.median(values_ms), 1),
        p90_ms=round(percentile(values_ms, 90), 1),
        max_ms=round(max(values_ms), 1),
    )


def node_times(trace: list[TraceEvent]) -> dict[str, float]:
    """Milliseconds per step of one answer; repeated steps (SQL corrections) are summed."""
    totals: dict[str, float] = {}
    for event in trace:
        totals[event.node] = round(totals.get(event.node, 0.0) + event.duration_ms, 1)
    return totals


def compute_performance(
    latencies_ms: list[float],
    node_ms: list[dict[str, float]],
    memory_mb: list[float | None],
    dashboard: Timing | None = None,
) -> Performance:
    """Per-question lists (same order): latency, step times, peak memory."""
    per_node: dict[str, list[float]] = {}
    for times in node_ms:
        for node, ms in times.items():
            per_node.setdefault(node, []).append(ms)
    grand_total = sum(sum(values) for values in per_node.values()) or 1.0
    nodes = [
        NodeTiming(
            node=node,
            share_pct=round(100 * sum(values) / grand_total, 1),
            **timing(values).model_dump(),
        )
        for node, values in per_node.items()
    ]
    nodes.sort(key=lambda n: n.share_pct, reverse=True)
    measured = [m for m in memory_mb if m is not None]
    return Performance(
        total_latency_s=round(sum(latencies_ms) / 1000, 1),
        nodes=nodes,
        memory_avg_mb=round(statistics.fmean(measured), 1) if measured else None,
        memory_max_mb=round(max(measured), 1) if measured else None,
        dashboard=dashboard,
    )


def measure_dashboard(
    get: Callable[[dict[str, str]], Any],
    filters: list[dict[str, str]] = DASHBOARD_FILTERS,
    repeats: int = DASHBOARD_REPEATS,
) -> Timing | None:
    """Time `get(params)` (one /dashboard request, returning a response with
    `status_code`) for every filter set, after one untimed warm-up request."""
    get(filters[0])  # schema cache, first connection
    times: list[float] = []
    for _ in range(repeats):
        for params in filters:
            started = time.perf_counter()
            response = get(params)
            elapsed = (time.perf_counter() - started) * 1000
            if response.status_code == 200:
                times.append(elapsed)
    return timing(times) if times else None


def _ms(value: float) -> str:
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def render_performance(perf: Performance, cases: int, duration_s: float) -> list[str]:
    lines = [
        "## Performance",
        "",
        f"- Questions: {perf.total_latency_s:.0f} s in total for {cases} cases "
        f"(the run took {duration_s / 60:.0f} min, plus the warm-up).",
    ]
    if perf.memory_max_mb is not None:
        lines.append(
            f"- Peak Python memory per question (tracemalloc): avg {perf.memory_avg_mb} MB, "
            f"max {perf.memory_max_mb} MB. The model runs in Ollama's process, not counted."
        )
    if perf.dashboard:
        d = perf.dashboard
        lines.append(
            f"- `/dashboard` ({d.count} requests, 4 filter sets): avg {_ms(d.avg_ms)}, "
            f"p50 {_ms(d.p50_ms)}, p90 {_ms(d.p90_ms)}, max {_ms(d.max_ms)}."
        )
    lines += [
        "",
        "Time per agent step (per question that ran the step):",
        "",
        "| Step | Questions | Avg | p90 | Max | Share of time |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {n.node} | {n.count} | {_ms(n.avg_ms)} | {_ms(n.p90_ms)} | {_ms(n.max_ms)} | "
        f"{n.share_pct}% |"
        for n in perf.nodes
    ]
    return lines
