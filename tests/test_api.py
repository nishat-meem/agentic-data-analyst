"""POST /analyst/query: request validation, the agent dependency, and the full stack
(real agent + FakeLLM + fixture DB, 2016 revenue 1820) through HTTP."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.analyst import AnalystAgent
from app.agents.graph import PIPELINE
from app.api.dependencies import get_agent
from app.llm.fake import FakeLLM
from app.main import create_app
from app.schemas.models import AnalystResult, TraceEvent

TRACE = [TraceEvent(node="load_schema", status="ok", detail="5 tables", duration_ms=1.0)]


class StubAgent:
    """Records the questions it gets and returns a fixed result."""

    def __init__(self, status: str = "success") -> None:
        self.questions: list[str] = []
        self.status = status

    def run(self, question: str) -> AnalystResult:
        self.questions.append(question)
        return AnalystResult(
            question=question,
            status=self.status,
            answer="Total profit was $286,397.02.",
            sql="SELECT ROUND(SUM(oi.profit), 2) AS profit FROM order_items oi",
            columns=["profit"],
            rows=[[286397.02]],
            row_count=1,
            trace=TRACE,
            latency_ms=12.5,
            error=None if self.status == "success" else "boom",
        )


@pytest.fixture
def stub() -> StubAgent:
    return StubAgent()


@pytest.fixture
def client(stub: StubAgent) -> TestClient:
    return TestClient(create_app(llm=FakeLLM(), agent=stub))


def test_query_returns_the_agent_result(client: TestClient, stub: StubAgent) -> None:
    response = client.post("/analyst/query", json={"question": "What is the total profit?"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["answer"] == "Total profit was $286,397.02."
    assert body["rows"] == [[286397.02]] and body["columns"] == ["profit"]
    assert body["trace"][0] == {
        "node": "load_schema",
        "status": "ok",
        "detail": "5 tables",
        "duration_ms": 1.0,
    }
    assert set(body) >= {
        "status", "answer", "sql", "columns", "rows", "row_count", "truncated", "trace",
        "latency_ms", "error",
    }  # fmt: skip
    assert stub.questions == ["What is the total profit?"]


def test_question_is_stripped(client: TestClient, stub: StubAgent) -> None:
    client.post("/analyst/query", json={"question": "   Total profit?  \n"})

    assert stub.questions == ["Total profit?"]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "  "},
        {"question": "hi"},  # < 3 characters
        {"question": "x" * 501},
        {"question": None},
        {},
        {"q": "What is the total profit?"},
    ],
)
def test_invalid_questions_are_rejected_without_calling_the_agent(
    client: TestClient, stub: StubAgent, payload: dict
) -> None:
    response = client.post("/analyst/query", json=payload)

    assert response.status_code == 422
    assert stub.questions == []


def test_500_character_question_is_accepted(client: TestClient) -> None:
    assert client.post("/analyst/query", json={"question": "x" * 500}).status_code == 200


def test_agent_errors_are_a_normal_200_reply() -> None:
    client = TestClient(create_app(llm=FakeLLM(), agent=StubAgent(status="error")))

    response = client.post("/analyst/query", json={"question": "Drop everything"})

    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert response.json()["error"] == "boom"


def test_agent_dependency_can_be_overridden(stub: StubAgent) -> None:
    app = create_app(llm=FakeLLM(), agent=StubAgent())
    app.dependency_overrides[get_agent] = lambda: stub

    TestClient(app).post("/analyst/query", json={"question": "Total profit?"})

    assert stub.questions == ["Total profit?"]


def test_agent_is_built_once_at_startup(sample_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(llm=FakeLLM(), sales_db_path=sample_db)
    used: list[AnalystAgent] = []

    def run(self: AnalystAgent, question: str) -> AnalystResult:
        used.append(self)
        return StubAgent().run(question)

    monkeypatch.setattr(AnalystAgent, "run", run)
    client = TestClient(app)
    client.post("/analyst/query", json={"question": "First question?"})
    client.post("/analyst/query", json={"question": "Second question?"})

    assert used[0] is used[1] is app.state.agent


def test_full_stack_with_the_real_agent(sample_db: Path) -> None:
    sql = (
        "SELECT ROUND(SUM(oi.sales), 2) AS revenue FROM order_items oi "
        "JOIN orders o ON o.order_id = oi.order_id WHERE strftime('%Y', o.order_date) = '2016'"
    )
    fake = FakeLLM(
        [
            {"intent": "data_question", "reason": "Asks for revenue."},
            {"sql": sql, "explanation": "Sums 2016 sales."},
            "Revenue was $1,820.00.",
        ]
    )
    client = TestClient(create_app(llm=fake, sales_db_path=sample_db))

    response = client.post("/analyst/query", json={"question": "Revenue in 2016?"})

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "success"
    assert body["question"] == "Revenue in 2016?"
    assert body["answer"] == "Revenue was $1,820.00."
    assert body["rows"] == [[1820.0]]
    assert [e["node"] for e in body["trace"]] == [n for n in PIPELINE if n != "run_analysis"]
    assert body["intent"] == "data_question"
    assert body["analysis"] is None  # one row: nothing to analyze
    assert body["latency_ms"] > 0
