import json
from collections.abc import Callable, Iterator

import httpx
import pytest
from notifier.ai_client import AIClient, AICompletion, AIError, AIResult

MESSAGES = [
    {"role": "system", "content": "You are an extractor."},
    {"role": "user", "content": "Send an email to ana@x.com saying hi"},
]
TIMEOUT = httpx.Timeout(8.0, connect=2.0)


def completion(content: object) -> dict[str, object]:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}


def fake_clock(*ticks: float) -> Callable[[], float]:
    it: Iterator[float] = iter(ticks)
    return lambda: next(it)


async def complete_with(
    handler: Callable[[httpx.Request], httpx.Response],
    clock: Callable[[], float] | None = None,
) -> AIResult:
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://provider", transport=transport) as http:
        client = (
            AIClient(http, "test-dev-2026", TIMEOUT)
            if clock is None
            else AIClient(http, "test-dev-2026", TIMEOUT, clock=clock)
        )
        return await client.complete(MESSAGES)


async def test_happy_path_returns_content_and_latency() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion('{"to": "ana@x.com"}'))

    result = await complete_with(handler, clock=fake_clock(10.0, 11.5))

    assert result == AICompletion(content='{"to": "ana@x.com"}', latency_ms=1500.0)


async def test_sends_expected_request() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=completion("{}"))

    await complete_with(handler)

    (request,) = captured
    assert request.method == "POST"
    assert request.url.path == "/v1/ai/extract"
    assert request.headers["X-API-Key"] == "test-dev-2026"
    assert json.loads(request.content) == {
        "messages": MESSAGES,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    assert request.extensions["timeout"] == TIMEOUT.as_dict()


@pytest.mark.parametrize(
    ("status", "kind", "retryable"),
    [
        (500, "server", True),
        (502, "server", True),
        (503, "server", True),
        (408, "server", True),
        (429, "server", True),
        (400, "client", False),
        (401, "client", False),
        (403, "client", False),
        (404, "client", False),
        (422, "client", False),
    ],
)
async def test_http_error_classification(status: int, kind: str, retryable: bool) -> None:
    result = await complete_with(lambda request: httpx.Response(status, json={"detail": "x"}))

    assert isinstance(result, AIError)
    assert (result.kind, result.retryable) == (kind, retryable)
    assert str(status) in result.detail


async def test_timeout_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    result = await complete_with(handler)

    assert isinstance(result, AIError)
    assert (result.kind, result.retryable) == ("timeout", True)


async def test_connect_error_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    result = await complete_with(handler)

    assert isinstance(result, AIError)
    assert (result.kind, result.retryable) == ("network", True)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"<html>oops</html>"),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": "nope"}),
        httpx.Response(200, json={"choices": ["nope"]}),
        httpx.Response(200, json={"choices": [{}]}),
        httpx.Response(200, json={"choices": [{"message": "nope"}]}),
        httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}]}),
        httpx.Response(200, json=completion(None)),
        httpx.Response(200, json=completion(42)),
        httpx.Response(200, json=completion({"to": "ana@x.com"})),
    ],
)
async def test_malformed_body_is_retryable_bad_response(response: httpx.Response) -> None:
    result = await complete_with(lambda request: response)

    assert isinstance(result, AIError)
    assert (result.kind, result.retryable) == ("bad_response", True)


async def test_empty_string_content_is_returned_as_is() -> None:
    # An empty completion is a valid HTTP answer; the guardrails decide what to do with it.
    result = await complete_with(lambda request: httpx.Response(200, json=completion("")))

    assert isinstance(result, AICompletion)
    assert result.content == ""


def test_results_are_frozen() -> None:
    error = AIError(kind="timeout", retryable=True, detail="x")
    with pytest.raises(AttributeError):
        error.retryable = False  # type: ignore[misc]
