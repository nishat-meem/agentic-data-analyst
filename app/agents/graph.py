"""The agent's state machine (fixed graph; the LLM decides only inside nodes).

classify_intent → END if unsupported or ambiguous (the answer explains or asks back)
      ↓ data question
load_schema → generate_sql → validate_sql → execute_sql → plan_analysis
                  ▲               │              │             ↓ (→ run_analysis, if planned)
                  └── error and corrections left ┘       choose_chart → generate_answer → END
   (at most MAX_CORRECTION_ATTEMPTS corrections)
Any other error (or no corrections left) → respond_error → END
plan_analysis skips the LLM for results with < 2 rows, no numbers, or a capped row count;
run_analysis only runs a real plan, and any analysis failure is traced, not fatal.
"""

from collections.abc import Callable
from pathlib import Path

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.nodes import AgentNodes, is_correctable
from app.agents.state import AgentState
from app.config import Settings, get_settings
from app.llm.client import LLMClient

PIPELINE = [
    "classify_intent",
    "load_schema",
    "generate_sql",
    "validate_sql",
    "execute_sql",
    "plan_analysis",
    "run_analysis",
    "choose_chart",
    "generate_answer",
]
GENERATE = "generate_sql"
ERROR_NODE = "respond_error"


FINISHED = frozenset({"unsupported", "needs_clarification"})


def _after_intent(state: AgentState) -> str:
    if state.get("status") in FINISHED:
        return END
    return _next_or_error("load_schema")(state)


def _after_plan(state: AgentState) -> str:
    """Run the analysis only for a real plan; "none", a skip or a failed plan go on."""
    if state.get("status") == "error":  # a crash inside the node
        return ERROR_NODE
    plan = state.get("analysis_plan")
    return "run_analysis" if plan and plan.function != "none" else "choose_chart"


def _next_or_error(next_node: str) -> Callable[[AgentState], str]:
    def route(state: AgentState) -> str:
        return ERROR_NODE if state.get("status") == "error" else next_node

    return route


def _next_correct_or_error(next_node: str, max_corrections: int) -> Callable[[AgentState], str]:
    """After validate/execute: go on, retry generation with the error, or give up."""

    def route(state: AgentState) -> str:
        if state.get("status") != "error":
            return next_node
        corrections_used = state.get("attempts", 1) - 1
        if is_correctable(state) and corrections_used < max_corrections:
            return GENERATE
        return ERROR_NODE

    return route


def build_graph(
    llm: LLMClient, db_path: Path, settings: Settings | None = None
) -> CompiledStateGraph:
    settings = settings or get_settings()
    nodes = AgentNodes(llm, db_path, settings)
    graph = StateGraph(AgentState)
    for name in [*PIPELINE, ERROR_NODE]:
        graph.add_node(name, getattr(nodes, name))

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges("classify_intent", _after_intent, ["load_schema", ERROR_NODE, END])
    graph.add_conditional_edges("load_schema", _next_or_error(GENERATE), [GENERATE, ERROR_NODE])
    graph.add_conditional_edges(
        GENERATE, _next_or_error("validate_sql"), ["validate_sql", ERROR_NODE]
    )
    for current, following in (("validate_sql", "execute_sql"), ("execute_sql", "plan_analysis")):
        graph.add_conditional_edges(
            current,
            _next_correct_or_error(following, settings.max_correction_attempts),
            [following, GENERATE, ERROR_NODE],
        )
    graph.add_conditional_edges(
        "plan_analysis", _after_plan, ["run_analysis", "choose_chart", ERROR_NODE]
    )
    graph.add_edge("run_analysis", "choose_chart")
    graph.add_edge("choose_chart", "generate_answer")
    graph.add_edge("generate_answer", END)
    graph.add_edge(ERROR_NODE, END)
    return graph.compile()
