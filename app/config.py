"""Backend settings, loaded from environment variables and the project's .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `KEY=` in .env means "use the default"
        extra="ignore",
    )

    app_name: str = "Agentic AI Data Analyst"

    # --- LLM (Ollama) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    llm_temperature: float = 0.0
    llm_num_ctx: int = 8192
    llm_think: bool = False  # "thinking" mode, only for models that support it (e.g. qwen3)
    # Layers to offload to the GPU. None = let Ollama decide; 0 = CPU only (use this when
    # the GPU runner crashes, e.g. a too-old NVIDIA driver or a tiny GPU).
    llm_num_gpu: int | None = None
    llm_timeout_seconds: float = 600.0
    llm_health_timeout_seconds: float = 2.0
    llm_json_retries: int = 1  # extra attempts when the model returns invalid JSON

    # --- Data ---
    raw_csv_path: Path = PROJECT_ROOT / "data" / "raw" / "Sample - Superstore.csv"
    sales_db_path: Path = PROJECT_ROOT / "data" / "sales.db"
    # Query history (writable, never the sales DB); created on startup.
    app_db_path: Path = PROJECT_ROOT / "data" / "app.db"

    # --- SQL execution (agent and dashboard) ---
    sql_timeout_seconds: float = 5.0  # a query running longer is interrupted
    sql_max_rows: int = 1000  # rows returned at most; more sets `truncated`

    # --- Agent ---
    answer_preview_rows: int = 20  # result rows the LLM sees when writing the answer
    analysis_preview_rows: int = 5  # result rows the LLM sees when choosing an analysis
    max_correction_attempts: int = Field(default=2, ge=0)  # retries after a SQL error


@lru_cache
def get_settings() -> Settings:
    return Settings()
