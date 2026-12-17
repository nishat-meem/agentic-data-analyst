import pytest
from fastapi.testclient import TestClient

from app.llm.fake import FakeLLM
from app.main import create_app


@pytest.mark.parametrize("llm_status", ["ok", "unreachable", "model_missing"])
def test_health_reports_backend_and_llm_status(llm_status: str) -> None:
    client = TestClient(create_app(llm=FakeLLM(status=llm_status, model_name="qwen3:8b")))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "llm": llm_status, "llm_model": "qwen3:8b"}


def test_health_does_not_generate(fake_llm: FakeLLM) -> None:
    TestClient(create_app(llm=fake_llm)).get("/health")

    assert fake_llm.calls == []
