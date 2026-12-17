"""HTTP endpoints."""

import logging
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.agents.analyst import AnalystAgent
from app.api.dependencies import get_agent, get_history, get_llm, get_sales_db_path
from app.dashboard.queries import (
    InvalidFilterError,
    build_dashboard,
    load_filter_options,
    resolve_filters,
)
from app.database.connection import DatabaseNotFoundError, get_readonly_connection
from app.database.history import QueryHistory
from app.llm.client import LLMClient
from app.schemas.models import (
    ALL,
    HISTORY_DEFAULT_LIMIT,
    HISTORY_MAX_LIMIT,
    DashboardResponse,
    DatabaseSchema,
    HealthResponse,
    HistoryEntry,
    HistoryItem,
    QueryRequest,
    QueryResponse,
)
from app.tools.schema_tool import get_schema
from app.tools.sql_executor import SQLExecutionError

logger = logging.getLogger(__name__)
router = APIRouter()
HISTORY_UNAVAILABLE = "The query history is unavailable."


@router.get("/health", response_model=HealthResponse)
def health(llm: Annotated[LLMClient, Depends(get_llm)]) -> HealthResponse:
    """Liveness check used by the frontend's status indicators (no LLM generation)."""
    return HealthResponse(status="ok", llm=llm.status(), llm_model=llm.model_name)


@router.get("/database/schema", response_model=DatabaseSchema)
def database_schema(db_path: Annotated[Path, Depends(get_sales_db_path)]) -> DatabaseSchema:
    """Tables, columns, keys, row counts, example values, date range and glossary."""
    try:
        return get_schema(db_path)
    except DatabaseNotFoundError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get("/dashboard", response_model=DashboardResponse)
def dashboard(
    db_path: Annotated[Path, Depends(get_sales_db_path)],
    start: Annotated[
        date | None, Query(description="First order date (default: data start)")
    ] = None,
    end: Annotated[date | None, Query(description="Last order date (default: data end)")] = None,
    region: Annotated[str, Query(description="A region, or 'All'")] = ALL,
    category: Annotated[str, Query(description="A product category, or 'All'")] = ALL,
) -> DashboardResponse:
    """KPI cards and charts from predefined SQL; filters are validated, then bound as `?`."""
    try:
        schema = get_schema(db_path)
        with closing(get_readonly_connection(db_path)) as conn:
            options = load_filter_options(conn, schema)
            filters = resolve_filters(options, start, end, region, category)
            return build_dashboard(conn, schema, filters, options)
    except DatabaseNotFoundError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except InvalidFilterError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except SQLExecutionError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=exc.message) from exc


@router.post("/analyst/query", response_model=QueryResponse)
def analyst_query(
    request: QueryRequest,
    agent: Annotated[AnalystAgent, Depends(get_agent)],
    history: Annotated[QueryHistory, Depends(get_history)],
) -> QueryResponse:
    """Answer a business question with the agent and save it to the history. Agent failures
    still return 200 with `status="error"` and a readable `answer`; only invalid requests
    get 422. A history save failure is logged and never costs the user the answer."""
    result = agent.run(request.question)
    try:
        history.add(result)
    except Exception:
        logger.exception("Could not save the question to the history")
    return QueryResponse(**result.model_dump())


@router.get("/analyst/history", response_model=list[HistoryItem])
def analyst_history(
    history: Annotated[QueryHistory, Depends(get_history)],
    limit: Annotated[int, Query(ge=1, le=HISTORY_MAX_LIMIT)] = HISTORY_DEFAULT_LIMIT,
) -> list[HistoryItem]:
    """The most recent questions, newest first."""
    try:
        return history.list_recent(limit)
    except Exception as exc:
        logger.exception("Could not read the history")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, HISTORY_UNAVAILABLE) from exc


@router.get("/analyst/history/{entry_id}", response_model=HistoryEntry)
def analyst_history_entry(
    entry_id: int, history: Annotated[QueryHistory, Depends(get_history)]
) -> HistoryEntry:
    """One past question with its full reply (answer, SQL, rows, chart, trace)."""
    try:
        entry = history.get(entry_id)
    except Exception as exc:
        logger.exception("Could not read history entry %s", entry_id)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, HISTORY_UNAVAILABLE) from exc
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No history entry {entry_id}.")
    return entry
