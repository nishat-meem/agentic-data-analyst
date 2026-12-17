"""Frontend settings (kept separate from the backend's: the frontend only talks to the API)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FrontendSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    api_url: str = "http://localhost:8000"
    api_timeout_seconds: float = 3.0  # health, schema, dashboard
    query_timeout_seconds: float = 900.0  # an agent answer (LLM on CPU) can take minutes
    history_limit: int = 20  # questions listed in the History tab


@lru_cache
def get_frontend_settings() -> FrontendSettings:
    return FrontendSettings()
