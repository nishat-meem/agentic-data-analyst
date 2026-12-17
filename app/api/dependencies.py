"""FastAPI dependencies. Shared objects live on `app.state`, set in `create_app`."""

from pathlib import Path

from fastapi import Request

from app.agents.analyst import AnalystAgent
from app.database.history import QueryHistory
from app.llm.client import LLMClient


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm


def get_sales_db_path(request: Request) -> Path:
    return request.app.state.sales_db_path


def get_agent(request: Request) -> AnalystAgent:
    """The agent built once in `create_app`; tests override this dependency."""
    return request.app.state.agent


def get_history(request: Request) -> QueryHistory:
    return request.app.state.history
