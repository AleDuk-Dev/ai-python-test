import json
from collections.abc import Callable

import httpx
import pytest
from notifier.models import Channel, NotificationPayload
from notifier.provider_client import (
    Delivered,
    NotifyClient,
    Permanent,
    RateLimited,
    Retryable,
    SendResult,
)

REQUEST_ID = "req-123"


def make_payload(
    to: str = "user@example.com", channel: Channel = Channel.EMAIL
) -> NotificationPayload:
    return NotificationPayload(to=to, message="hello", type=channel)


async def send_with(
    handler: Callable[[httpx.Request], httpx.Response],
    payload: NotificationPayload | None = None,
) -> SendResult:
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://provider", transport=transport) as http:
        return await NotifyClient(http, "test-dev-2026").send(REQUEST_ID, payload or make_payload())


async def test_sends_expected_request() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"status": "delivered", "provider_id": "p-1"})

    await send_with(handler)

    (request,) = captured
    assert request.method == "POST"
    assert request.url.path == "/v1/notify"
    assert request.headers["X-API-Key"] == "test-dev-2026"
    assert request.url.params["trace_id"] == REQUEST_ID
    assert json.loads(request.content) == {
        "to": "user@example.com",
        "message": "hello",
        "type": "email",
    }


async def test_sms_type_is_sent_as_plain_string() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"provider_id": "p-2"})

    await send_with(handler, make_payload("+34600111222", Channel.SMS))

    assert json.loads(captured[0].content)["type"] == "sms"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            httpx.Response(200, json={"status": "delivered", "provider_id": "p-1234"}),
            Delivered("p-1234"),
        ),
        (httpx.Response(200, content=b"not json"), Delivered(None)),
        (httpx.Response(200, json=["x"]), Delivered(None)),
        (httpx.Response(200, json={"provider_id": 7}), Delivered(None)),
        (httpx.Response(202, json={}), Delivered(None)),
        (httpx.Response(429), RateLimited()),
        (httpx.Response(500), Retryable("http 500")),
        (httpx.Response(502), Retryable("http 502")),
        (httpx.Response(503), Retryable("http 503")),
        (httpx.Response(408), Retryable("http 408")),
        (httpx.Response(401), Permanent("http 401")),
        (httpx.Response(403), Permanent("http 403")),
        (httpx.Response(404), Permanent("http 404")),
        (httpx.Response(422), Permanent("http 422")),
        (httpx.Response(302), Permanent("http 302")),
    ],
)
async def test_classification(response: httpx.Response, expected: SendResult) -> None:
    assert await send_with(lambda request: response) == expected


async def test_timeout_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    assert await send_with(handler) == Retryable("timeout")


async def test_network_error_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    assert await send_with(handler) == Retryable("network error")


async def test_applies_configured_timeout() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)
    timeout = httpx.Timeout(5.0, connect=2.0)
    async with httpx.AsyncClient(base_url="http://provider", transport=transport) as http:
        await NotifyClient(http, "k", timeout=timeout).send(REQUEST_ID, make_payload())

    assert captured[0].extensions["timeout"] == timeout.as_dict()
