import re
from collections.abc import Callable

import httpx
import pytest

from frontend.api_client import ApiClient, ApiError


def _client_with(handler) -> ApiClient:
    return ApiClient("http://testserver", transport=httpx.MockTransport(handler))


def test_health_returns_payload_when_backend_is_up() -> None:
    client = _client_with(lambda request: httpx.Response(200, json={"status": "ok"}))

    assert client.health() == {"status": "ok"}


def test_health_returns_none_when_backend_is_unreachable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    assert _client_with(refuse).health() is None


def test_health_returns_none_on_server_error() -> None:
    client = _client_with(lambda request: httpx.Response(500, text="boom"))

    assert client.health() is None


def test_schema_calls_the_schema_endpoint() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"tables": []})

    assert _client_with(handler).schema() == {"tables": []}
    assert seen == ["/database/schema"]


def test_schema_returns_none_when_database_is_missing() -> None:
    client = _client_with(lambda request: httpx.Response(503, json={"detail": "not built"}))

    assert client.schema() is None


def test_dashboard_sends_filters_as_query_params() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"cards": []})

    client = _client_with(handler)
    assert client.dashboard("2017-01-01", "2017-12-31", "West", "All") == {"cards": []}
    assert client.dashboard() == {"cards": []}

    assert seen[0].url.path == "/dashboard"
    assert dict(seen[0].url.params) == {
        "region": "West",
        "category": "All",
        "start": "2017-01-01",
        "end": "2017-12-31",
    }
    assert dict(seen[1].url.params) == {"region": "All", "category": "All"}  # no dates


def test_history_calls_the_history_endpoints() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/analyst/history":
            return httpx.Response(200, json=[{"id": 3}])
        return httpx.Response(200, json={"id": 3, "result": {}})

    client = _client_with(handler)
    assert client.history(5) == [{"id": 3}]
    assert client.history_entry(3) == {"id": 3, "result": {}}

    assert (seen[0].url.path, dict(seen[0].url.params)) == ("/analyst/history", {"limit": "5"})
    assert seen[1].url.path == "/analyst/history/3"


def test_history_returns_none_on_failure() -> None:
    client = _client_with(lambda request: httpx.Response(404, json={"detail": "gone"}))

    assert client.history() is None
    assert client.history_entry(9) is None


# --- ask() ---


def test_ask_posts_the_question_and_returns_the_reply() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "success", "answer": "42"})

    assert _client_with(handler).ask("Total profit?") == {"status": "success", "answer": "42"}
    assert seen[0].method == "POST" and seen[0].url.path == "/analyst/query"
    assert seen[0].read() == b'{"question":"Total profit?"}'


def test_ask_uses_the_long_query_timeout() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    client = ApiClient("http://testserver", timeout=3, query_timeout=180,
                       transport=httpx.MockTransport(handler))  # fmt: skip
    client.ask("Total profit?")

    assert seen[0].extensions["timeout"]["read"] == 180


Handler = Callable[[httpx.Request], httpx.Response]


def _raising(error: type[httpx.TransportError]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error("simulated", request=request)

    return handler


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (_raising(httpx.ConnectError), "backend is not reachable at http://testserver"),
        (_raising(httpx.ReadTimeout), "No answer after 180 s"),
        (lambda r: httpx.Response(422, json={"detail": []}), "between 3 and 500 characters"),
        (lambda r: httpx.Response(500, text="boom"), "returned an error (500)"),
        (lambda r: httpx.Response(200, text="not json"), "unreadable reply"),
    ],
)
def test_ask_failures_raise_friendly_api_errors(handler: Handler, message: str) -> None:
    with pytest.raises(ApiError, match=re.escape(message)):
        _client_with(handler).ask("Total profit?")
