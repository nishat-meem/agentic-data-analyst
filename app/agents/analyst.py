"""`AnalystAgent`: the one entry point to the agent, used by the API and the CLI."""

import logging
import time
from pathlib import Path
from typing import get_args

from app.agents.graph import build_graph
from app.agents.state import AgentState
from app.config import Settings, get_settings
from app.llm.client import LLMClient
from app.schemas.models import AgentStatus, AnalystResult

logger = logging.getLogger(__name__)

FINAL_STATUSES = frozenset(get_args(AgentStatus))


class AnalystAgent:
    def __init__(
        self, llm: LLMClient, db_path: Path | None = None, settings: Settings | None = None
    ) -> None:
        settings = settings or get_settings()
        self._graph = build_graph(llm, db_path or settings.sales_db_path, settings)

    def run(self, question: str) -> AnalystResult:
        """Answer one question. Never raises: failures come back as status="error"."""
        started = time.perf_counter()
        initial: AgentState = {
            "question": question,
            "status": "running",
            "attempts": 0,
            "trace": [],
        }
        final: AgentState = self._graph.invoke(initial)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        result = final.get("query_result")
        status = final.get("status")
        if status not in FINAL_STATUSES:  # "running" would mean the graph ended early
            status = "error"
        logger.info("Question answered in %.0f ms (status=%s)", latency_ms, status)
        return AnalystResult(
            question=question,
            status=status,
            answer=final.get("answer", ""),
            sql=final.get("sql"),
            explanation=final.get("explanation"),
            columns=result.columns if result else [],
            rows=result.rows if result else [],
            row_count=result.row_count if result else 0,
            truncated=result.truncated if result else False,
            trace=final.get("trace", []),
            intent=final.get("intent"),
            analysis=final.get("analysis"),
            chart_spec=final.get("chart_spec"),
            chart=final.get("chart"),
            attempts=final.get("attempts", 0),
            latency_ms=latency_ms,
            error=final.get("error"),
        )
