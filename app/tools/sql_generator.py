"""Question → SQL with the LLM (structured output, validated by Pydantic).

The generated SQL is NOT trusted: callers always run it through `validate_sql` and
`execute_sql`. `previous_sql` / `previous_error` feed the correction loop (Step 12).
"""

import logging
import re

from app.llm.client import LLMClient
from app.llm.prompts import sql_system_prompt, sql_user_prompt
from app.schemas.models import DatabaseSchema, SQLGenerationResponse
from app.tools.schema_tool import schema_as_prompt_text

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^```(?:sqlite|sql)?\s*|\s*```$", re.IGNORECASE)


def clean_sql(sql: str) -> str:
    """Strip Markdown fences, surrounding whitespace and trailing semicolons."""
    sql = _FENCE.sub("", sql.strip()).strip()
    return sql.rstrip(";").rstrip()


def relevant_columns(sql: str, schema: DatabaseSchema) -> str | None:
    """'table: col, col, ...' for every known table named in `sql` (works on broken SQL)."""
    lines = [
        f"- {table.name}: {', '.join(table.column_names)}"
        for table in schema.tables
        if re.search(rf"\b{re.escape(table.name)}\b", sql, re.IGNORECASE)
    ]
    return "\n".join(lines) or None


def generate_sql(
    question: str,
    schema: DatabaseSchema,
    llm: LLMClient,
    previous_error: str | None = None,
    previous_sql: str | None = None,
) -> SQLGenerationResponse:
    """Ask the LLM for one SQLite query answering `question`. Raises `LLMError`."""
    relevant = relevant_columns(previous_sql, schema) if previous_sql else None
    response = llm.generate_structured(
        sql_system_prompt(schema_as_prompt_text(schema)),
        sql_user_prompt(question, previous_sql, previous_error, relevant),
        SQLGenerationResponse,
    )
    cleaned = response.model_copy(update={"sql": clean_sql(response.sql)})
    logger.debug("Generated SQL for %r: %s", question, cleaned.sql)
    return cleaned
