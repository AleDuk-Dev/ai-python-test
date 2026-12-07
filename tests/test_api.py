import asyncio
import dataclasses
import json
import logging
from collections.abc import AsyncIterator

import httpx
import pytest
from conftest import wait_for_status
from fastapi import FastAPI
from main import create_app
from notifier.config import Settings
from notifier.logging import JsonFormatter
from notifier.models import MAX_USER_INPUT_LENGTH, RequestRecord, Status
from notifier.repository import InMemoryRepository

EMAIL_INPUT = "Manda un correo a marta@app.com: Tienes un nuevo mensaje."
VALID = '{"to": "marta@app.com", "message": "Tienes un nuevo mensaje.", "type": "email"}'
CANNOT = "I cannot process the request. I was unable to identify the destination in your prompt."
NO_DESTINATION_INPUT = "Avisa a mi jefe de que llego tarde"

SETTINGS = Settings(
    dispatch_workers=2,
    backoff_base=0.001,
    backoff_cap=0.01,
    rate_limited_delay_min=0.001,
    rate_limited_delay_max=0.002,
    log_level="DEBUG",
)


class FakeProvider:
    """Stands in for the provider: answers the AI and notify endpoints."""

    def __init__(self) -> None:
        self.ai_calls = 0
        self.notify_calls = 0
        self.ai_gate: asyncio.Event | None = None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/ai/extract":
            self.ai_calls += 1
            if self.ai_gate is not None:
                await self.ai_gate.wait()
            user = json.loads(request.content)["messages"][-1]["content"]
            content = VALID if "marta@app.com" in user else CANNOT
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        if request.url.path == "/v1/notify":
            self.notify_calls += 1
            return httpx.Response(200, json={"status": "delivered", "provider_id": "p-1"})
        return httpx.Response(404)


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
async def app(provider: FakeProvider) -> AsyncIterator[FastAPI]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    app = create_app(SETTINGS, transport=httpx.MockTransport(provider))
    try:
        async with app.router.lifespan_context(app):
            yield app
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def repo_of(app: FastAPI) -> InMemoryRepository:
    repo: InMemoryRepository = app.state.repo
    return repo


async def create(client: httpx.AsyncClient, user_input: str = EMAIL_INPUT) -> str:
    response = await client.post("/v1/requests", json={"user_input": user_input})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def test_health(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_create_returns_201_with_id_and_record_is_queued(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    response = await client.post("/v1/requests", json={"user_input": EMAIL_INPUT})

    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"id"}
    record = await repo_of(app).get(body["id"])
    assert record is not None
    assert record.status == Status.QUEUED
    assert record.user_input == EMAIL_INPUT


async def test_get_new_request_is_queued(client: httpx.AsyncClient) -> None:
    id = await create(client)

    response = await client.get(f"/v1/requests/{id}")

    assert response.status_code == 200
    assert response.json() == {"id": id, "status": "queued"}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"user_input": ""},
        {"user_input": "   "},
        {"user_input": "x" * (MAX_USER_INPUT_LENGTH + 1)},
        {"user_input": 123},
        {"user_input": None},
        {"user_input": "\x00\x01"},
        ["not", "an", "object"],
    ],
    ids=["missing", "empty", "whitespace", "too-long", "int", "null", "control-only", "array"],
)
async def test_create_invalid_body_returns_422(client: httpx.AsyncClient, body: object) -> None:
    response = await client.post("/v1/requests", json=body)

    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.parametrize(
    ("content", "content_type"),
    [
        (b'{"user_input": ', "application/json"),
        (b"not json at all", "application/json"),
        (b"user_input=hola", "text/plain"),
        (b"", "application/json"),
    ],
    ids=["truncated", "garbage", "text-plain", "empty"],
)
async def test_create_malformed_body_returns_422_not_500(
    client: httpx.AsyncClient, content: bytes, content_type: str
) -> None:
    response = await client.post(
        "/v1/requests", content=content, headers={"Content-Type": content_type}
    )

    assert response.status_code == 422
    assert "detail" in response.json()


async def test_create_undecodable_body_returns_json_400(client: httpx.AsyncClient) -> None:
    # Not even text: the framework reports a parse error (400) rather than a validation one.
    response = await client.post(
        "/v1/requests", content=b"\xff\xfe\x00", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 400
    assert "detail" in response.json()


async def test_create_strips_control_characters(app: FastAPI, client: httpx.AsyncClient) -> None:
    id = await create(client, "Manda\x00 un correo\x1b a marta@app.com: hola\x7f")

    record = await repo_of(app).get(id)

    assert record is not None
    assert record.user_input == "Manda un correo a marta@app.com: hola"


async def test_process_unknown_returns_404(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/requests/does-not-exist/process")

    assert response.status_code == 404
    assert response.json() == {"detail": "request not found"}


async def test_get_unknown_returns_404(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/requests/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {"detail": "request not found"}


async def test_process_returns_202_without_waiting_for_extraction(
    app: FastAPI, client: httpx.AsyncClient, provider: FakeProvider
) -> None:
    provider.ai_gate = asyncio.Event()
    id = await create(client)

    response = await asyncio.wait_for(client.post(f"/v1/requests/{id}/process"), 0.5)

    assert response.status_code == 202
    assert response.json()["id"] == id
    assert response.json()["status"] in ("queued", "processing")
    provider.ai_gate.set()
    await wait_for_status(repo_of(app), id, Status.SENT)


async def test_end_to_end_reaches_sent_and_terminal_process_returns_200(
    app: FastAPI, client: httpx.AsyncClient, provider: FakeProvider
) -> None:
    id = await create(client)

    response = await client.post(f"/v1/requests/{id}/process")
    assert response.status_code == 202
    record = await wait_for_status(repo_of(app), id, Status.SENT)
    assert record.provider_id == "p-1"

    status = await client.get(f"/v1/requests/{id}")
    assert status.json() == {"id": id, "status": "sent"}
    again = await client.post(f"/v1/requests/{id}/process")
    assert again.status_code == 200
    assert again.json() == {"id": id, "status": "sent"}
    assert provider.ai_calls == 1
    assert provider.notify_calls == 1


async def test_input_without_destination_ends_failed(
    app: FastAPI, client: httpx.AsyncClient, provider: FakeProvider
) -> None:
    id = await create(client, NO_DESTINATION_INPUT)

    await client.post(f"/v1/requests/{id}/process")
    record = await wait_for_status(repo_of(app), id, Status.FAILED)

    assert record.last_error == "missing_recipient"
    assert provider.notify_calls == 0
    again = await client.post(f"/v1/requests/{id}/process")
    assert again.status_code == 200
    assert again.json() == {"id": id, "status": "failed"}


async def test_persistent_429_fails_after_the_configured_cap(provider: FakeProvider) -> None:
    async def always_429(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/notify":
            provider.notify_calls += 1
            return httpx.Response(429)
        return await provider(request)

    settings = dataclasses.replace(SETTINGS, notify_max_rate_limited=3)
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    app = create_app(settings, transport=httpx.MockTransport(always_429))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                id = await create(client)
                await client.post(f"/v1/requests/{id}/process")
                record = await wait_for_status(repo_of(app), id, Status.FAILED)
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)

    assert record.last_error == "rate_limited"
    assert record.rate_limited_count == 3
    assert provider.notify_calls == 4


async def test_process_is_idempotent_under_concurrency(
    app: FastAPI, client: httpx.AsyncClient, provider: FakeProvider
) -> None:
    id = await create(client)

    responses = await asyncio.gather(*(client.post(f"/v1/requests/{id}/process") for _ in range(5)))

    assert all(r.status_code in (200, 202) for r in responses)
    await wait_for_status(repo_of(app), id, Status.SENT)
    assert provider.ai_calls == 1
    assert provider.notify_calls == 1


class BrokenRepo(InMemoryRepository):
    async def get(self, id: str) -> RequestRecord | None:
        raise RuntimeError("storage exploded")


async def test_unexpected_error_returns_json_500(
    app: FastAPI, client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    app.state.repo = BrokenRepo()

    with caplog.at_level(logging.ERROR):
        response = await client.get("/v1/requests/anything")

    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}
    assert "storage exploded" not in response.text
    assert any(r.exc_info for r in caplog.records)


async def test_logs_never_contain_user_input(
    app: FastAPI, client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    ids = [await create(client), await create(client, NO_DESTINATION_INPUT)]
    for id in ids:
        await client.post(f"/v1/requests/{id}/process")
    await wait_for_status(repo_of(app), ids[0], Status.SENT)
    await wait_for_status(repo_of(app), ids[1], Status.FAILED)

    formatter = JsonFormatter()
    lines = [formatter.format(r) for r in caplog.records]
    assert lines, "expected some log output"
    for line in lines:
        json.loads(line)
        for secret in ("marta@app.com", "Tienes un nuevo mensaje", "llego tarde"):
            assert secret not in line
    outcomes = {json.loads(line).get("outcome") for line in lines}
    assert {"created", "sent", "failed"} <= outcomes


async def test_lifespan_starts_and_stops_cleanly(provider: FakeProvider) -> None:
    app = create_app(SETTINGS, transport=httpx.MockTransport(provider))
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        async with app.router.lifespan_context(app):
            orchestrator = app.state.orchestrator
            workers = list(orchestrator._workers)
            assert workers and not any(w.done() for w in workers)
        assert all(w.done() for w in workers)
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)


def test_create_app_installs_json_logging_before_startup(provider: FakeProvider) -> None:
    # Uvicorn logs its startup lines before the lifespan runs; they must be JSON too.
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        root.handlers[:] = [h for h in handlers if not isinstance(h.formatter, JsonFormatter)]
        create_app(SETTINGS, transport=httpx.MockTransport(provider))
        assert any(isinstance(h.formatter, JsonFormatter) for h in root.handlers)
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)
