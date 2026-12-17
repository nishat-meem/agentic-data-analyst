from typing import Any

import httpx
import ollama
import pytest
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.llm.client import LLMError, OllamaClient, strip_think
from app.llm.fake import FakeLLM, FakeLLMExhaustedError


class Answer(BaseModel):
    value: int
    note: str


# --- Stub for ollama.Client ------------------------------------------------------------


class StubOllama:
    """Mimics the parts of ollama.Client that OllamaClient uses."""

    def __init__(
        self,
        replies: list[str | Exception] | None = None,
        models: list[str] | None = None,
        list_error: Exception | None = None,
    ) -> None:
        self._replies = list(replies or [])
        self._models = models or []
        self._list_error = list_error
        self.chat_calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> ollama.ChatResponse:
        self.chat_calls.append(kwargs)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ollama.ChatResponse(message=ollama.Message(role="assistant", content=reply))

    def list(self) -> ollama.ListResponse:
        if self._list_error:
            raise self._list_error
        return ollama.ListResponse(
            models=[ollama.ListResponse.Model(model=m) for m in self._models]
        )


def make_client(stub: StubOllama, **overrides: Any) -> OllamaClient:
    settings = Settings(_env_file=None, **overrides)
    return OllamaClient(settings, client=stub)


# --- OllamaClient ----------------------------------------------------------------------


def test_strip_think_removes_reasoning_block() -> None:
    assert strip_think("<think>\nhmm, 17+25\n</think>\n\n42") == "42"
    assert strip_think("no block") == "no block"


def test_generate_structured_sends_schema_options_and_messages() -> None:
    stub = StubOllama(replies=['{"value": 42, "note": "sum"}'])
    client = make_client(stub, ollama_model="qwen3:8b", llm_num_ctx=4096)

    result = client.generate_structured("system rules", "what is 17+25?", Answer)

    assert result == Answer(value=42, note="sum")
    call = stub.chat_calls[0]
    assert call["model"] == "qwen3:8b"
    assert call["format"] == Answer.model_json_schema()
    assert call["think"] is False
    assert call["options"] == {"temperature": 0.0, "num_ctx": 4096}
    assert call["messages"] == [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "what is 17+25?"},
    ]


def test_num_gpu_option_only_sent_when_configured() -> None:
    default_stub = StubOllama(replies=["a"])
    make_client(default_stub).generate_text("s", "u")
    cpu_stub = StubOllama(replies=["b"])
    make_client(cpu_stub, llm_num_gpu=0).generate_text("s", "u")

    assert "num_gpu" not in default_stub.chat_calls[0]["options"]
    assert cpu_stub.chat_calls[0]["options"]["num_gpu"] == 0


def test_generate_structured_retries_with_error_feedback() -> None:
    stub = StubOllama(replies=['{"value": "not a number"}', '{"value": 42, "note": "ok"}'])
    client = make_client(stub)

    result = client.generate_structured("sys", "q", Answer)

    assert result.value == 42
    assert len(stub.chat_calls) == 2
    retry_messages = stub.chat_calls[1]["messages"]
    assert retry_messages[2] == {"role": "assistant", "content": '{"value": "not a number"}'}
    assert "not valid Answer JSON" in retry_messages[3]["content"]


def test_generate_structured_gives_up_after_retries() -> None:
    stub = StubOllama(replies=["garbage", "still garbage"])
    client = make_client(stub, llm_json_retries=1)

    with pytest.raises(LLMError, match="invalid Answer JSON after 2 attempt"):
        client.generate_structured("sys", "q", Answer)
    assert len(stub.chat_calls) == 2


def test_generate_text_strips_think_block() -> None:
    stub = StubOllama(replies=["<think>reasoning</think>ready"])

    assert make_client(stub).generate_text("sys", "q") == "ready"


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Failed to connect to Ollama"),
        ollama.ResponseError("model 'x' not found", 404),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_ollama_errors_become_llm_error(error: Exception) -> None:
    client = make_client(StubOllama(replies=[error]))

    with pytest.raises(LLMError, match="Ollama request failed"):
        client.generate_text("sys", "q")


@pytest.mark.parametrize(
    ("configured", "installed", "expected"),
    [
        ("qwen3:8b", ["qwen3:8b", "llama3.2:latest"], "ok"),
        ("llama3.2", ["llama3.2:latest"], "ok"),  # no tag means :latest
        ("qwen3:8b", ["llama3.2:latest"], "model_missing"),
    ],
)
def test_status_checks_installed_models(configured: str, installed: list[str], expected: str):
    client = make_client(StubOllama(models=installed), ollama_model=configured)

    assert client.status() == expected


def test_status_unreachable_when_list_fails() -> None:
    client = make_client(StubOllama(list_error=ConnectionError("refused")))

    assert client.status() == "unreachable"


# --- FakeLLM ---------------------------------------------------------------------------


def test_fake_llm_returns_scripted_responses_in_order_and_records_calls() -> None:
    llm = FakeLLM(["hello", {"value": 1, "note": "a"}, '{"value": 2, "note": "b"}'])

    assert llm.generate_text("s1", "u1") == "hello"
    assert llm.generate_structured("s2", "u2", Answer) == Answer(value=1, note="a")
    assert llm.generate_structured("s3", "u3", Answer) == Answer(value=2, note="b")
    assert [(c.kind, c.user, c.schema) for c in llm.calls] == [
        ("text", "u1", None),
        ("structured", "u2", Answer),
        ("structured", "u3", Answer),
    ]
    assert llm.remaining == 0


def test_fake_llm_raises_scripted_exceptions() -> None:
    llm = FakeLLM([LLMError("down")])

    with pytest.raises(LLMError, match="down"):
        llm.generate_text("s", "u")


def test_fake_llm_validates_against_schema() -> None:
    with pytest.raises(ValidationError):
        FakeLLM([{"value": "x"}]).generate_structured("s", "u", Answer)


def test_fake_llm_fails_loudly_when_exhausted() -> None:
    with pytest.raises(FakeLLMExhaustedError):
        FakeLLM().generate_text("s", "u")


# --- Real model (opt-in: pytest -m llm) --------------------------------------------------


@pytest.mark.llm
def test_real_ollama_structured_round_trip() -> None:
    client = OllamaClient(Settings())
    if client.status() != "ok":
        pytest.skip(f"Ollama/model not available ({client.status()})")

    result = client.generate_structured(
        "You are a precise calculator. Reply in JSON.", "What is 17 + 25?", Answer
    )

    assert result.value == 42
