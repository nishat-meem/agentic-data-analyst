"""FastAPI application entry point: `uvicorn app.main:app --reload`."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.agents.analyst import AnalystAgent
from app.api.routes import router
from app.config import get_settings
from app.database.history import QueryHistory
from app.llm.client import LLMClient, OllamaClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the history table at startup. If that fails the app still runs: saving is
    retried (and logged) per question, and the History tab says it's unavailable."""
    try:
        app.state.history.init()
    except Exception:
        logger.exception("Could not create the query history in %s", app.state.history.db_path)
    yield


def create_app(
    llm: LLMClient | None = None,
    sales_db_path: Path | None = None,
    agent: AnalystAgent | None = None,
    history: QueryHistory | None = None,
) -> FastAPI:
    """Build the app. Tests pass a FakeLLM, a fixture DB, a stub agent or a temp history;
    defaults come from settings. The agent (and its compiled graph) is built once, here."""
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.state.llm = llm or OllamaClient(settings)
    app.state.sales_db_path = sales_db_path or settings.sales_db_path
    app.state.agent = agent or AnalystAgent(app.state.llm, app.state.sales_db_path, settings)
    app.state.history = history or QueryHistory(settings.app_db_path)
    if Path(app.state.history.db_path).resolve() == Path(app.state.sales_db_path).resolve():
        raise ValueError("The query history must not be written to the sales database.")
    app.include_router(router)
    return app


app = create_app()
