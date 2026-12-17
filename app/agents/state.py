"""The agent's state: one dict that flows through the graph.

Nodes return partial updates; LangGraph merges them. `trace` uses an append reducer,
so each node adds its own `TraceEvent` without overwriting earlier ones.
"""

import operator
from typing import Annotated, Any, Literal, TypedDict

from app.schemas.models import (
    AnalysisPlan,
    AnalysisResult,
    ChartSpec,
    DatabaseSchema,
    Intent,
    QueryResult,
    TraceEvent,
    ValidationResult,
)

AgentRunStatus = Literal["running", "success", "error", "needs_clarification", "unsupported"]


class AgentState(TypedDict, total=False):
    question: str
    intent: Intent
    schema: DatabaseSchema
    schema_text: str  # what the LLM sees (schema_as_prompt_text)
    sql: str
    explanation: str
    validation: ValidationResult
    query_result: QueryResult
    analysis_plan: AnalysisPlan | None  # None: skipped by rule or planning failed
    analysis: AnalysisResult | None
    chart_spec: ChartSpec | None
    chart: dict[str, Any] | None  # uncolored Plotly figure JSON
    answer: str
    status: AgentRunStatus
    error: str | None
    error_node: str | None  # the node that failed, for the user-facing message
    attempts: int  # SQL generation attempts (the correction loop uses it in Step 12)
    trace: Annotated[list[TraceEvent], operator.add]


__all__ = ["AgentRunStatus", "AgentState", "TraceEvent"]
