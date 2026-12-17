"""Thin HTTP client for the FastAPI backend. The only place the frontend makes HTTP calls."""

from typing import Any

import httpx


class ApiError(Exception):
    """A request failed; the message is written for the user."""


class ApiClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 3.0,
        query_timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._query_timeout = query_timeout
        self._transport = transport  # injectable for tests

    def _client(self, timeout: float | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout if timeout is None else timeout,
            transport=self._transport,
        )

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any | None:
        """GET a JSON payload, or None if the backend is unreachable or returns an error."""
        try:
            with self._client() as client:
                response = client.get(path, params=params)
                response.raise_for_status()
                return response.json()
        except (httpx.HTTPError, ValueError):
            return None

    def health(self) -> dict[str, Any] | None:
        """The /health payload (backend + LLM status)."""
        return self._get_json("/health")

    def schema(self) -> dict[str, Any] | None:
        """The /database/schema payload; None also when the database hasn't been built."""
        return self._get_json("/database/schema")

    def dashboard(
        self,
        start: str | None = None,
        end: str | None = None,
        region: str = "All",
        category: str = "All",
    ) -> dict[str, Any] | None:
        """The /dashboard payload (cards + filter options). Dates are ISO strings."""
        params = {"region": region, "category": category}
        if start and end:
            params |= {"start": start, "end": end}
        return self._get_json("/dashboard", params)

    def history(self, limit: int = 20) -> list[dict[str, Any]] | None:
        """Recent questions, newest first (/analyst/history)."""
        return self._get_json("/analyst/history", {"limit": limit})

    def history_entry(self, entry_id: int) -> dict[str, Any] | None:
        """One past question with its full reply, or None if it's gone or unreachable."""
        return self._get_json(f"/analyst/history/{entry_id}")

    def ask(self, question: str) -> dict[str, Any]:
        """POST /analyst/query. Raises `ApiError` with a user-friendly message on failure.

        An answer with status "error" (e.g. the SQL was invalid) is still returned normally.
        """
        try:
            with self._client(self._query_timeout) as client:
                response = client.post("/analyst/query", json={"question": question})
        except httpx.TimeoutException as exc:
            raise ApiError(
                f"No answer after {self._query_timeout:.0f} s. The model may be busy or "
                "still loading; try again in a moment."
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                f"The backend is not reachable at {self._base_url}. Start it with "
                "`uvicorn app.main:app --port 8000`."
            ) from exc
        if response.status_code == 422:
            raise ApiError("Please enter a question between 3 and 500 characters.")
        if response.is_error:
            raise ApiError(f"The backend returned an error ({response.status_code}).")
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError("The backend sent an unreadable reply.") from exc
