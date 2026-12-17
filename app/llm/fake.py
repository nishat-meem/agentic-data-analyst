"""A scripted `LLMClient` for tests: no Ollama needed, fully deterministic."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from app.schemas.models import LLMStatus

T = TypeVar("T", bound=BaseModel)

# A scripted response: text, a model instance, a dict / JSON string to validate,
# or an exception to raise (e.g. LLMError to simulate an outage).
FakeResponse = str | dict[str, Any] | BaseModel | Exception


class FakeLLMExhaustedError(AssertionError):
    """The code under test made more LLM calls than the test scripted."""


@dataclass
class RecordedCall:
    kind: str  # "text" or "structured"
    system: str
    user: str
    schema: type[BaseModel] | None = None


class FakeLLM:
    def __init__(
        self,
        responses: Iterable[FakeResponse] = (),
        status: LLMStatus = "ok",
        model_name: str = "fake-llm",
    ) -> None:
        self._responses: deque[FakeResponse] = deque(responses)
        self._status = status
        self.model_name = model_name
        self.calls: list[RecordedCall] = []

    @property
    def remaining(self) -> int:
        return len(self._responses)

    def _next(self) -> FakeResponse:
        if not self._responses:
            raise FakeLLMExhaustedError(
                f"FakeLLM has no scripted response left (call #{len(self.calls)})"
            )
        response = self._responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response

    def generate_text(self, system: str, user: str) -> str:
        self.calls.append(RecordedCall("text", system, user))
        response = self._next()
        if not isinstance(response, str):
            raise TypeError(f"generate_text expected a str response, got {type(response)!r}")
        return response

    def generate_structured(self, system: str, user: str, schema: type[T]) -> T:
        self.calls.append(RecordedCall("structured", system, user, schema))
        response = self._next()
        if isinstance(response, BaseModel):
            if not isinstance(response, schema):
                raise TypeError(f"Expected a {schema.__name__}, got {type(response).__name__}")
            return response
        if isinstance(response, str):
            return schema.model_validate_json(response)
        return schema.model_validate(response)

    def status(self) -> LLMStatus:
        return self._status
