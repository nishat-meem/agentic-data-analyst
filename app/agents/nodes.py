"""Graph nodes. Each one reads the state, calls one tool or the LLM, and returns a partial
state update. The `traced` decorator adds a `TraceEvent` (node, status, detail, duration)
and turns unexpected exceptions into an error state, so a run never crashes.
"""

import logging
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

from app.agents.state import AgentState
from app.config import Settings
from app.database.connection import DatabaseNotFoundError, get_readonly_connection
from app.llm.client import LLMClient, LLMError
from app.llm.prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    ANSWER_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    analysis_user_prompt,
    answer_retry_prompt,
    answer_user_prompt,
    intent_user_prompt,
)
from app.schemas.models import AnalysisPlan, ChartSpec, IntentResponse, QueryResult, TraceEvent
from app.tools.analysis_tool import (
    AnalysisError,
    is_numeric,
    run_analysis,
    year_column_pairs,
)
from app.tools.answer_check import unsupported_numbers
from app.tools.guardrails import DEFAULT_CLARIFICATION, OUT_OF_SCOPE_ANSWER, check_question
from app.tools.schema_tool import get_schema, schema_as_prompt_text
from app.tools.sql_executor import SQLExecutionError, execute_sql
from app.tools.sql_generator import generate_sql
from app.tools.sql_validator import validate_sql
from app.tools.visualization_tool import build_figure, choose_chart, share_hint

logger = logging.getLogger(__name__)

MAX_DETAIL_CHARS = 160
INTERNAL = "internal"  # error_node for unexpected crashes


@dataclass
class NodeResult:
    """What a node returns: the state update, a short trace detail, and success or not."""

    update: dict[str, Any] = field(default_factory=dict)
    detail: str = ""
    ok: bool = True


Node = Callable[[AgentState], dict[str, Any]]


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_DETAIL_CHARS else text[: MAX_DETAIL_CHARS - 1] + "…"


def traced(name: str) -> Callable[[Callable[..., NodeResult]], Callable[..., dict[str, Any]]]:
    """Time the node, record a TraceEvent, and convert crashes into an error state."""

    def decorator(func: Callable[..., NodeResult]) -> Callable[..., dict[str, Any]]:
        @wraps(func)
        def wrapper(self: "AgentNodes", state: AgentState) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                result = func(self, state)
            except Exception as exc:  # last line of defense: report, don't crash the run
                logger.exception("Agent node %s crashed", name)
                message = f"Internal error in {name}: {type(exc).__name__}: {exc}"
                # "internal", not the node name: a code bug isn't fixed by rewriting the SQL.
                result = NodeResult(
                    {"status": "error", "error": message, "error_node": INTERNAL}, message, ok=False
                )
            event = TraceEvent(
                node=name,
                status="ok" if result.ok else "error",
                detail=_short(result.detail),
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return {**result.update, "trace": [event]}

        return wrapper

    return decorator


def _failure(node: str, message: str) -> NodeResult:
    return NodeResult({"status": "error", "error": message, "error_node": node}, message, ok=False)


def _format_value(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def rows_as_text(columns: list[str], rows: list[list[Any]], limit: int) -> str:
    """A compact pipe-separated table of the first `limit` rows, for the answer prompt."""
    lines = [" | ".join(columns)]
    lines.extend(" | ".join(_format_value(v) for v in row) for row in rows[:limit])
    return "\n".join(lines)


def analysis_skip_reason(result: QueryResult) -> str | None:
    """Why no analysis is planned for this result (no LLM call), or None to plan one."""
    if result.row_count < 2:
        return "fewer than 2 rows, nothing to analyze"
    if result.truncated:
        # Totals and shares over a capped result would silently be wrong.
        return f"the result was capped at {result.row_count} rows, so totals would be partial"
    if not any(is_numeric(column) for _, column in result.to_dataframe().items()):
        return "no numeric columns"
    return None


CORRECTABLE_NODES = frozenset({"validate_sql", "execute_sql"})


def is_correctable(state: AgentState) -> bool:
    """The last step failed in a way a rewritten query can fix (not an LLM or DB outage)."""
    return state.get("status") == "error" and state.get("error_node") in CORRECTABLE_NODES


ERROR_INTROS = {
    "load_schema": "The sales database isn't available.",
    "generate_sql": "The language model couldn't write a query.",
    "validate_sql": "The generated SQL wasn't valid or safe, so it was not run.",
    "execute_sql": "The query failed when it ran.",
    INTERNAL: "An internal error occurred.",
}


class AgentNodes:
    """The nodes, bound to their dependencies (LLM, database path, settings)."""

    def __init__(self, llm: LLMClient, db_path: Path, settings: Settings) -> None:
        self.llm = llm
        self.db_path = db_path
        self.settings = settings

    @traced("classify_intent")
    def classify_intent(self, state: AgentState) -> NodeResult:
        """Rules first (no LLM), then the LLM. Off-topic or vague questions end the run here."""
        blocked = check_question(state["question"])
        if blocked:
            return NodeResult(
                {"intent": "out_of_scope", "status": "unsupported", "answer": blocked.answer},
                f"out_of_scope (rule): {blocked.reason}",
            )
        try:
            response = self.llm.generate_structured(
                INTENT_SYSTEM_PROMPT, intent_user_prompt(state["question"]), IntentResponse
            )
        except LLMError as exc:
            # Fail open: the intent only routes the question. Safety doesn't depend on it
            # (validator + read-only connection), and a later LLM step reports an outage.
            return NodeResult({}, f"Not classified, treated as a data question: {exc}", ok=False)

        detail = f"{response.intent}: {response.reason}"
        update: dict[str, Any] = {"intent": response.intent}
        if response.intent == "ambiguous":
            question = (response.clarification_question or "").strip() or DEFAULT_CLARIFICATION
            update |= {"status": "needs_clarification", "answer": question}
        elif response.intent == "out_of_scope":
            update |= {"status": "unsupported", "answer": OUT_OF_SCOPE_ANSWER}
        return NodeResult(update, detail)

    @traced("load_schema")
    def load_schema(self, state: AgentState) -> NodeResult:
        try:
            schema = get_schema(self.db_path)
        except DatabaseNotFoundError as exc:
            return _failure("load_schema", str(exc))
        dates = schema.date_range
        return NodeResult(
            {"schema": schema, "schema_text": schema_as_prompt_text(schema)},
            f"{len(schema.tables)} tables, orders {dates.min} to {dates.max}",
        )

    @traced("generate_sql")
    def generate_sql(self, state: AgentState) -> NodeResult:
        attempts = state.get("attempts", 0) + 1
        correcting = is_correctable(state)  # re-entered after a validation/execution error
        try:
            generated = generate_sql(
                state["question"],
                state["schema"],
                self.llm,
                previous_error=state.get("error") if correcting else None,
                previous_sql=state.get("sql") if correcting else None,
            )
        except LLMError as exc:
            result = _failure("generate_sql", str(exc))
            result.update["attempts"] = attempts
            return result
        label = ""
        if correcting:
            label = f"Correction {attempts - 1}/{self.settings.max_correction_attempts}: "
        return NodeResult(
            {
                "sql": generated.sql,
                "explanation": generated.explanation,
                "attempts": attempts,
                # A fresh query: clear the error that brought us back here.
                "status": "running",
                "error": None,
                "error_node": None,
            },
            label + (generated.explanation or "SQL generated"),
        )

    @traced("validate_sql")
    def validate_sql(self, state: AgentState) -> NodeResult:
        validation = validate_sql(state["sql"], state["schema"])
        if not validation.is_valid:
            result = _failure("validate_sql", " ".join(validation.errors))
            result.update["validation"] = validation
            return result
        detail = f"Valid SELECT on {', '.join(validation.tables) or 'no tables'}"
        return NodeResult({"validation": validation}, detail)

    @traced("execute_sql")
    def execute_sql(self, state: AgentState) -> NodeResult:
        try:
            with closing(get_readonly_connection(self.db_path)) as conn:
                result = execute_sql(
                    state["sql"],
                    conn,
                    state["schema"],
                    timeout_seconds=self.settings.sql_timeout_seconds,
                    max_rows=self.settings.sql_max_rows,
                )
        except (SQLExecutionError, DatabaseNotFoundError) as exc:
            return _failure("execute_sql", getattr(exc, "message", str(exc)))
        capped = ", truncated" if result.truncated else ""
        rows = f"{result.row_count} row{'s' if result.row_count != 1 else ''}"
        return NodeResult(
            {"query_result": result}, f"{rows}{capped} in {result.duration_ms:.0f} ms"
        )

    @traced("plan_analysis")
    def plan_analysis(self, state: AgentState) -> NodeResult:
        result = state["query_result"]
        if skip := analysis_skip_reason(result):
            return NodeResult({"analysis_plan": None}, f"Skipped: {skip}")
        frame = result.to_dataframe()
        kinds = {str(name): "number" if is_numeric(col) else "text" for name, col in frame.items()}
        preview = rows_as_text(result.columns, result.rows, self.settings.analysis_preview_rows)
        hints = [
            f"{before} and {after} hold one year each: compare them with biggest_change "
            "(before_column, after_column)."
            for before, after in year_column_pairs(c for c, k in kinds.items() if k == "number")
        ]
        prompt = analysis_user_prompt(state["question"], kinds, preview, result.row_count, hints)
        try:
            plan = self.llm.generate_structured(ANALYSIS_SYSTEM_PROMPT, prompt, AnalysisPlan)
        except LLMError as exc:  # analysis is optional: answer without it
            return NodeResult({"analysis_plan": None}, f"No analysis planned: {exc}", ok=False)
        return NodeResult({"analysis_plan": plan}, f"{plan.function}: {plan.reason}")

    @traced("run_analysis")
    def run_analysis(self, state: AgentState) -> NodeResult:
        plan = state.get("analysis_plan")
        if plan is None or plan.function == "none":  # the graph routes only real plans here
            return NodeResult({"analysis": None}, "No analysis to run")
        frame = state["query_result"].to_dataframe()
        try:
            analysis = run_analysis(plan.function, plan.params, frame)
        except AnalysisError as exc:
            logger.warning("Analysis %s skipped: %s", plan.function, exc)
            return NodeResult({"analysis": None}, str(exc), ok=False)
        except Exception as exc:  # optional step: a bug here must not fail the whole answer
            logger.exception("Analysis %s crashed", plan.function)
            detail = f"Internal error in {plan.function}: {type(exc).__name__}: {exc}"
            return NodeResult({"analysis": None}, detail, ok=False)
        facts = len(analysis.text_facts)
        return NodeResult(
            {"analysis": analysis}, f"{plan.function}: {facts} fact{'s' if facts != 1 else ''}"
        )

    @traced("choose_chart")
    def choose_chart(self, state: AgentState) -> NodeResult:
        """Pick a chart by rules (the planner's hint only where it fits) and build it."""
        result = state["query_result"]
        if result.truncated:  # a chart of the first N rows would look like the whole answer
            spec = ChartSpec(
                type="table", reason=f"the result was capped at {result.row_count} rows"
            )
            return NodeResult({"chart_spec": spec, "chart": None}, f"table: {spec.reason}")
        plan = state.get("analysis_plan")
        hint = plan.chart_hint if plan else "auto"
        # Pie or not is the question's call, not the planner's: "Sales by category" compares
        # (bars), "Share of sales by region" asks for parts of a whole (pie, if the data fits).
        asks_for_shares = share_hint(state["question"])
        if asks_for_shares and hint != "table":
            hint = "pie"
        elif hint == "pie":
            hint = "auto"
        try:
            frame = result.to_dataframe()
            spec = choose_chart(frame, hint)
            chart = build_figure(frame, spec)
        except Exception as exc:  # optional step: a chart bug must not fail the answer
            logger.exception("Chart failed")
            detail = f"No chart: {type(exc).__name__}: {exc}"
            return NodeResult({"chart_spec": None, "chart": None}, detail, ok=False)
        hinted = f" (hint: {hint})" if hint != "auto" else ""
        return NodeResult(
            {"chart_spec": spec, "chart": chart}, f"{spec.type}: {spec.reason}{hinted}"
        )

    @traced("generate_answer")
    def generate_answer(self, state: AgentState) -> NodeResult:
        result = state["query_result"]
        if result.row_count == 0:
            dates = state["schema"].date_range
            answer = (
                "No data matched this question. "
                f"The data covers orders from {dates.min} to {dates.max}."
            )
            return NodeResult(
                {"answer": answer, "status": "success"}, "No rows: answered without the LLM"
            )

        limit = self.settings.answer_preview_rows
        shown = min(result.row_count, limit)
        question = state["question"]
        analysis = state.get("analysis")
        facts = analysis.text_facts if analysis else []
        prompt = answer_user_prompt(
            question,
            rows_as_text(result.columns, result.rows, limit),
            result.row_count,
            shown,
            facts,
        )
        rows_label = f"{result.row_count} row{'s' if result.row_count != 1 else ''}"
        fallback = f"Here are the results ({rows_label})."

        def check(answer: str) -> list[str]:
            return unsupported_numbers(
                answer,
                result.rows[:limit],
                (question, state["sql"], *facts),  # facts' numbers are computed, so allowed
                (result.row_count, shown),
            )

        try:
            answer = self.llm.generate_text(ANSWER_SYSTEM_PROMPT, prompt).strip()
            invented = check(answer)
            if invented:  # e.g. a "total" summed in its head from 20 of 1,000 rows
                retry = answer_retry_prompt(prompt, answer, invented)
                answer = self.llm.generate_text(ANSWER_SYSTEM_PROMPT, retry).strip()
        except LLMError as exc:
            # The data is still valid: return it with a plain fallback answer.
            answer = f"{fallback} The explanation could not be generated."
            return NodeResult({"answer": answer, "status": "success"}, str(exc), ok=False)

        detail = f"Explained {shown} of {result.row_count} rows"
        if invented and (still_invented := check(answer)):
            answer = (
                f"{fallback} The explanation used numbers that aren't in them, so read the table."
            )
            detail = f"Answer used numbers not in the rows ({', '.join(still_invented)}), twice"
            return NodeResult({"answer": answer, "status": "success"}, detail, ok=False)
        if invented:
            detail += f" (rewritten: {', '.join(invented)} was not in the rows)"
        return NodeResult({"answer": answer, "status": "success"}, detail)

    @traced("respond_error")
    def respond_error(self, state: AgentState) -> NodeResult:
        intro = ERROR_INTROS.get(state.get("error_node") or "", "Something went wrong.")
        attempts = state.get("attempts", 0)
        tried = f" I tried {attempts} different queries." if attempts > 1 else ""
        answer = (
            f"Sorry, I couldn't answer this question. {intro}{tried} Details: {state.get('error')}"
        )
        return NodeResult(
            {"answer": answer, "status": "error"}, f"Reported the {state.get('error_node')} failure"
        )
