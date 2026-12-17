"""LLM access: a small protocol plus the Ollama implementation.

Everything in the app talks to `LLMClient`, never to `ollama` directly, so tests can
swap in `FakeLLM` (app/llm/fake.py).
"""

import logging
import re
from typing import Any, Protocol, TypeVar

import httpx
import ollama
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.schemas.models import LLMStatus

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_OLLAMA_ERRORS = (ollama.ResponseError, ollama.RequestError, httpx.HTTPError, ConnectionError)


class LLMError(Exception):
    """The LLM could not be reached or did not return usable output."""


class LLMClient(Protocol):
    model_name: str

    def generate_text(self, system: str, user: str) -> str:
        """Return a plain-text reply."""
        ...

    def generate_structured(self, system: str, user: str, schema: type[T]) -> T:
        """Return the reply parsed and validated as `schema`."""
        ...

    def status(self) -> LLMStatus:
        """Cheap availability check (no generation)."""
        ...


def strip_think(text: str) -> str:
    """Remove any <think>...</think> reasoning block that thinking models (e.g. qwen3) may emit."""
    return _THINK_BLOCK.sub("", text).strip()


def _with_default_tag(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


class OllamaClient:
    """`LLMClient` backed by a local Ollama server."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self.model_name = settings.ollama_model
        # `client` is injectable for tests; it only needs .chat() and .list().
        self._client = client or ollama.Client(
            host=settings.ollama_base_url, timeout=settings.llm_timeout_seconds
        )
        self._status_client = client or ollama.Client(
            host=settings.ollama_base_url, timeout=settings.llm_health_timeout_seconds
        )

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": self._settings.llm_temperature,
            "num_ctx": self._settings.llm_num_ctx,
        }
        if self._settings.llm_num_gpu is not None:
            options["num_gpu"] = self._settings.llm_num_gpu
        return options

    def _chat(self, messages: list[dict[str, str]], format: dict[str, Any] | None = None) -> str:
        try:
            response = self._client.chat(
                model=self.model_name,
                messages=messages,
                format=format,
                think=self._settings.llm_think,
                options=self._options(),
            )
        except _OLLAMA_ERRORS as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        return strip_think(response.message.content or "")

    @staticmethod
    def _messages(system: str, user: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def generate_text(self, system: str, user: str) -> str:
        return self._chat(self._messages(system, user))

    def generate_structured(self, system: str, user: str, schema: type[T]) -> T:
        json_schema = schema.model_json_schema()
        messages = self._messages(system, user)
        attempts = 1 + self._settings.llm_json_retries
        last_error: ValidationError | None = None

        for attempt in range(1, attempts + 1):
            raw = self._chat(messages, format=json_schema)
            try:
                return schema.model_validate_json(raw)
            except ValidationError as exc:
                last_error = exc
                logger.warning(
                    "Invalid %s JSON from LLM (attempt %d/%d): %s",
                    schema.__name__,
                    attempt,
                    attempts,
                    exc.errors(include_url=False),
                )
                # Temperature is 0, so repeating the same prompt would repeat the mistake:
                # show the model its reply and the validation error instead.
                messages = [
                    *self._messages(system, user),
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"That reply was not valid {schema.__name__} JSON: "
                            f"{exc.errors(include_url=False)}. "
                            "Reply again with only JSON that matches the schema."
                        ),
                    },
                ]

        raise LLMError(
            f"LLM returned invalid {schema.__name__} JSON after {attempts} attempt(s): {last_error}"
        )

    def status(self) -> LLMStatus:
        try:
            listed = self._status_client.list().models
        except _OLLAMA_ERRORS:
            return "unreachable"
        names = {_with_default_tag(m.model) for m in listed if m.model}
        return "ok" if _with_default_tag(self.model_name) in names else "model_missing"
