import asyncio
import logging
from collections.abc import AsyncIterator, Callable

import pytest
from conftest import wait_for_status
from notifier.extractor import ExtractionFailed, ExtractionResult, ExtractionSucceeded
from notifier.models import Channel, NotificationPayload, RequestRecord, Stage, Status
from notifier.orchestrator import Orchestrator
from notifier.provider_client import Delivered, Permanent, RateLimited, Retryable, SendResult
from notifier.repository import InMemoryRepository

USER_INPUT = "Manda un correo a marta@app.com: Tienes un nuevo mensaje."
PAYLOAD = NotificationPayload(
    to="marta@app.com", message="Tienes un nuevo mensaje.", type=Channel.EMAIL
)
SUCCESS = ExtractionSucceeded(PAYLOAD, attempts=1)


class FakeExtractor:
    """Returns (or raises) the scripted outcomes in order; succeeds once exhausted."""

    def __init__(
        self,
        outcomes: list[ExtractionResult | Exception] | None = None,
        *,
        delay: float = 0.0,
        gate: asyncio.Event | None = None,
    ) -> None:
        self._outcomes = list(outcomes or [])
        self._delay = delay
        self._gate = gate
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0

    async def extract(self, request_id: str, user_input: str) -> ExtractionResult:
        self.calls.append(request_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self._gate is not None:
                await self._gate.wait()
            if self._delay:
                await asyncio.sleep(self._delay)
            outcome = self._outcomes.pop(0) if self._outcomes else SUCCESS
        finally:
            self.active -= 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeNotifier:
    """Returns (or raises) the scripted outcomes in order; delivers once exhausted."""

    def __init__(self, outcomes: list[SendResult | Exception] | None = None) -> None:
        self._outcomes = list(outcomes or [])
        self.calls: list[tuple[str, NotificationPayload]] = []

    async def send(self, request_id: str, payload: NotificationPayload) -> SendResult:
        self.calls.append((request_id, payload))
        outcome = self._outcomes.pop(0) if self._outcomes else Delivered("p-default")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class NoopLimiter:
    def __init__(self) -> None:
        self.acquired = 0

    async def acquire(self) -> None:
        self.acquired += 1


Factory = Callable[..., Orchestrator]


@pytest.fixture
def repo() -> InMemoryRepository:
    return InMemoryRepository()


def build(
    repo: InMemoryRepository,
    extractor: FakeExtractor | None = None,
    notifier: FakeNotifier | None = None,
    *,
    limiter: NoopLimiter | None = None,
    extraction_concurrency: int = 8,
    dispatch_workers: int = 2,
    notify_max_attempts: int = 5,
    notify_max_rate_limited: int = 200,
    backoff: Callable[[int], float] = lambda attempt: 0.0,
) -> Orchestrator:
    return Orchestrator(
        repo,
        extractor or FakeExtractor(),
        notifier or FakeNotifier(),
        limiter or NoopLimiter(),
        extraction_concurrency=extraction_concurrency,
        dispatch_workers=dispatch_workers,
        notify_max_attempts=notify_max_attempts,
        notify_max_rate_limited=notify_max_rate_limited,
        backoff=backoff,
        rate_limited_delay=lambda: 0.0,
    )


@pytest.fixture
async def make(repo: InMemoryRepository) -> AsyncIterator[Factory]:
    started: list[Orchestrator] = []

    def factory(*args: object, **kwargs: object) -> Orchestrator:
        orchestrator = build(repo, *args, **kwargs)  # type: ignore[arg-type]
        orchestrator.start()
        started.append(orchestrator)
        return orchestrator

    try:
        yield factory
    finally:
        for orchestrator in started:
            await orchestrator.stop()


async def submit(repo: InMemoryRepository, orchestrator: Orchestrator) -> str:
    record = RequestRecord.new(USER_INPUT)
    await repo.add(record)
    returned = await orchestrator.request_processing(record.id)
    assert returned is record
    return record.id


async def wait_until(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def test_happy_path_ends_sent(repo: InMemoryRepository, make: Factory) -> None:
    notifier = FakeNotifier([Delivered("p-1")])
    orchestrator = make(FakeExtractor(), notifier)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.SENT)

    assert record.provider_id == "p-1"
    assert record.stage == Stage.DONE
    assert record.enqueued is False
    assert record.payload == PAYLOAD
    assert record.extraction_attempts == 1
    assert record.delivery_attempts == 0
    assert notifier.calls == [(id, PAYLOAD)]


async def test_request_processing_returns_immediately(repo: InMemoryRepository) -> None:
    gate = asyncio.Event()
    orchestrator = build(repo, FakeExtractor(gate=gate))
    orchestrator.start()
    try:
        record = RequestRecord.new(USER_INPUT)
        await repo.add(record)

        returned = await asyncio.wait_for(orchestrator.request_processing(record.id), 0.1)

        assert returned is record
        assert record.enqueued is True
        assert record.status in (Status.QUEUED, Status.PROCESSING)
    finally:
        gate.set()
        await orchestrator.stop()


async def test_record_is_processing_while_extracting(
    repo: InMemoryRepository, make: Factory
) -> None:
    gate = asyncio.Event()
    extractor = FakeExtractor(gate=gate)
    orchestrator = make(extractor)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.PROCESSING)

    assert record.stage == Stage.EXTRACTING
    gate.set()
    await wait_for_status(repo, id, Status.SENT)


async def test_extraction_failure_ends_failed_with_reason(
    repo: InMemoryRepository, make: Factory
) -> None:
    failure = ExtractionFailed("missing_recipient", attempts=1, retryable_exhausted=False)
    notifier = FakeNotifier()
    orchestrator = make(FakeExtractor([failure]), notifier)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.FAILED)

    assert record.last_error == "missing_recipient"
    assert record.enqueued is False
    assert record.stage == Stage.DONE
    assert record.extraction_attempts == 1
    assert notifier.calls == []


async def test_double_request_processing_extracts_once(
    repo: InMemoryRepository, make: Factory
) -> None:
    extractor = FakeExtractor()
    orchestrator = make(extractor)
    record = RequestRecord.new(USER_INPUT)
    await repo.add(record)

    await asyncio.gather(
        orchestrator.request_processing(record.id), orchestrator.request_processing(record.id)
    )
    await wait_for_status(repo, record.id, Status.SENT)
    await orchestrator.request_processing(record.id)

    assert extractor.calls == [record.id]


async def test_request_processing_unknown_id_returns_none(make: Factory) -> None:
    orchestrator = make()

    assert await orchestrator.request_processing("does-not-exist") is None


async def test_request_processing_on_terminal_is_noop(
    repo: InMemoryRepository, make: Factory
) -> None:
    extractor = FakeExtractor()
    notifier = FakeNotifier()
    orchestrator = make(extractor, notifier)
    id = await submit(repo, orchestrator)
    await wait_for_status(repo, id, Status.SENT)

    returned = await orchestrator.request_processing(id)

    assert returned is not None and returned.status == Status.SENT
    assert returned.enqueued is False
    assert len(extractor.calls) == 1
    assert len(notifier.calls) == 1


async def test_burst_of_requests_all_reach_terminal(
    repo: InMemoryRepository, make: Factory
) -> None:
    outcomes: list[ExtractionResult | Exception] = [
        ExtractionFailed("missing_recipient", 1, False) if i % 5 == 0 else SUCCESS
        for i in range(50)
    ]
    extractor = FakeExtractor(outcomes, delay=0.01)
    orchestrator = make(extractor, extraction_concurrency=10)
    ids = [await submit(repo, orchestrator) for _ in range(50)]

    async def terminal(id: str) -> Status:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        while True:
            record = await repo.get(id)
            assert record is not None
            if record.status in (Status.SENT, Status.FAILED):
                return record.status
            assert loop.time() < deadline, f"{id} stuck in {record.status}"
            await asyncio.sleep(0.01)

    statuses = await asyncio.gather(*(terminal(id) for id in ids))

    assert statuses.count(Status.FAILED) == 10
    assert statuses.count(Status.SENT) == 40
    assert len(extractor.calls) == 50
    assert extractor.max_active <= 10


async def test_rate_limited_does_not_consume_attempts(
    repo: InMemoryRepository, make: Factory
) -> None:
    notifier = FakeNotifier([RateLimited()] * 10 + [Delivered("p-1")])
    limiter = NoopLimiter()
    orchestrator = make(FakeExtractor(), notifier, limiter=limiter, notify_max_attempts=3)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.SENT)

    assert record.delivery_attempts == 0
    assert record.rate_limited_count == 10
    assert len(notifier.calls) == 11
    assert limiter.acquired == 11


async def test_rate_limited_up_to_the_cap_still_ends_sent(
    repo: InMemoryRepository, make: Factory
) -> None:
    notifier = FakeNotifier([RateLimited()] * 4 + [Delivered("p-1")])
    orchestrator = make(FakeExtractor(), notifier, notify_max_rate_limited=4)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.SENT)

    assert record.delivery_attempts == 0
    assert record.rate_limited_count == 4
    assert len(notifier.calls) == 5


async def test_persistent_rate_limiting_ends_failed(
    repo: InMemoryRepository, make: Factory
) -> None:
    notifier = FakeNotifier([RateLimited()] * 5 + [Delivered("p-1")])
    orchestrator = make(FakeExtractor(), notifier, notify_max_rate_limited=4)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.FAILED)

    assert record.last_error == "rate_limited"
    assert record.stage == Stage.DONE
    assert record.enqueued is False
    assert record.delivery_attempts == 0
    assert record.rate_limited_count == 4
    assert len(notifier.calls) == 5


def test_rejects_a_non_positive_rate_limited_cap(repo: InMemoryRepository) -> None:
    with pytest.raises(ValueError, match="notify_max_rate_limited"):
        build(repo, notify_max_rate_limited=0)


async def test_retryable_then_delivered_ends_sent(repo: InMemoryRepository, make: Factory) -> None:
    notifier = FakeNotifier([Retryable("http 500"), Retryable("timeout"), Delivered("p-1")])
    orchestrator = make(FakeExtractor(), notifier)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.SENT)

    assert record.delivery_attempts == 2
    assert len(notifier.calls) == 3


async def test_retryable_until_max_ends_failed(repo: InMemoryRepository, make: Factory) -> None:
    notifier = FakeNotifier([Retryable("http 503")] * 5)
    orchestrator = make(FakeExtractor(), notifier, notify_max_attempts=5)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.FAILED)

    assert record.delivery_attempts == 5
    assert record.last_error == "http 503"
    assert record.enqueued is False
    assert len(notifier.calls) == 5


async def test_permanent_ends_failed(repo: InMemoryRepository, make: Factory) -> None:
    notifier = FakeNotifier([Permanent("http 400")])
    orchestrator = make(FakeExtractor(), notifier)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.FAILED)

    assert record.last_error == "http 400"
    assert record.enqueued is False
    assert record.stage == Stage.DONE
    assert len(notifier.calls) == 1


async def test_extractor_raising_ends_failed_not_stuck(
    repo: InMemoryRepository, make: Factory, caplog: pytest.LogCaptureFixture
) -> None:
    extractor = FakeExtractor([RuntimeError("boom")])
    orchestrator = make(extractor)
    id = await submit(repo, orchestrator)

    with caplog.at_level(logging.ERROR, logger="notifier.orchestrator"):
        record = await wait_for_status(repo, id, Status.FAILED)

    assert record.last_error == "internal_error"
    assert record.enqueued is False
    assert any(r.exc_info for r in caplog.records)

    # The orchestrator keeps working for the next request.
    other = await submit(repo, orchestrator)
    await wait_for_status(repo, other, Status.SENT)


async def test_notifier_raising_is_recovered(repo: InMemoryRepository, make: Factory) -> None:
    notifier = FakeNotifier([RuntimeError("boom"), Delivered("p-1"), Delivered("p-2")])
    orchestrator = make(FakeExtractor(), notifier, dispatch_workers=1)
    first = await submit(repo, orchestrator)

    record = await wait_for_status(repo, first, Status.SENT)
    assert record.delivery_attempts == 1
    assert record.provider_id == "p-1"

    second = await submit(repo, orchestrator)
    other = await wait_for_status(repo, second, Status.SENT)
    assert other.provider_id == "p-2"


async def test_limiter_raising_is_recovered(repo: InMemoryRepository, make: Factory) -> None:
    class FlakyLimiter(NoopLimiter):
        async def acquire(self) -> None:
            await super().acquire()
            if self.acquired == 1:
                raise RuntimeError("limiter broke")

    notifier = FakeNotifier([Delivered("p-1")])
    orchestrator = make(FakeExtractor(), notifier, limiter=FlakyLimiter(), dispatch_workers=1)
    id = await submit(repo, orchestrator)

    record = await wait_for_status(repo, id, Status.SENT)

    assert record.delivery_attempts == 1
    assert len(notifier.calls) == 1


async def test_request_processing_while_retry_pending_is_noop(
    repo: InMemoryRepository, make: Factory
) -> None:
    extractor = FakeExtractor()
    notifier = FakeNotifier([Retryable("http 500")])
    orchestrator = make(extractor, notifier, backoff=lambda attempt: 60.0)
    id = await submit(repo, orchestrator)
    await wait_until(lambda: bool(orchestrator._timers))

    returned = await orchestrator.request_processing(id)

    assert returned is not None
    assert returned.status == Status.QUEUED
    assert returned.enqueued is True
    assert len(extractor.calls) == 1
    assert len(notifier.calls) == 1


async def test_stop_cancels_workers_timers_and_extractions(repo: InMemoryRepository) -> None:
    gate = asyncio.Event()
    notifier = FakeNotifier([Retryable("http 500")])
    orchestrator = build(
        repo, FakeExtractor([SUCCESS], gate=None), notifier, backoff=lambda a: 60.0
    )
    orchestrator.start()
    workers = list(orchestrator._workers)
    await submit(repo, orchestrator)
    await wait_until(lambda: bool(orchestrator._timers))
    timers = list(orchestrator._timers)

    # A second request is stuck in extraction when the orchestrator stops.
    orchestrator._extractor = FakeExtractor(gate=gate)
    await submit(repo, orchestrator)
    await wait_until(lambda: bool(orchestrator._extractions))
    extractions = list(orchestrator._extractions)

    await orchestrator.stop()
    await orchestrator.stop()  # idempotent

    assert all(t.cancelled() for t in timers)
    assert not orchestrator._timers
    assert all(task.done() for task in workers)
    assert all(task.done() for task in extractions)
    assert not orchestrator._extractions


async def test_start_twice_raises(repo: InMemoryRepository) -> None:
    orchestrator = build(repo)
    orchestrator.start()
    try:
        with pytest.raises(RuntimeError):
            orchestrator.start()
    finally:
        await orchestrator.stop()


async def test_logs_carry_structured_fields_without_user_text(
    repo: InMemoryRepository, make: Factory, caplog: pytest.LogCaptureFixture
) -> None:
    orchestrator = make(FakeExtractor(), FakeNotifier([Retryable("http 500"), Delivered("p-1")]))
    with caplog.at_level(logging.DEBUG, logger="notifier.orchestrator"):
        id = await submit(repo, orchestrator)
        await wait_for_status(repo, id, Status.SENT)

    records = [r for r in caplog.records if r.name == "notifier.orchestrator"]
    outcomes = [getattr(r, "outcome", None) for r in records]
    assert "extracted" in outcomes
    assert "retry_scheduled" in outcomes
    assert "sent" in outcomes
    for r in records:
        assert getattr(r, "request_id", None) == id
        assert hasattr(r, "stage")
        rendered = r.getMessage() + repr(r.__dict__)
        assert "marta@app.com" not in rendered
        assert "Tienes un nuevo mensaje" not in rendered
