"""Two-stage pipeline that turns a request into a delivered notification.

Stage A (extraction): one task per request, bounded by a semaphore. The AI endpoint has no
rate limit, so extraction runs with high concurrency and outcomes are known within seconds.

Stage B (dispatch): a pool of workers consumes an `asyncio.Queue` of extracted requests,
waits for a slot in the provider's rate limit and sends. Rate-limited sends are rescheduled
without consuming attempts; retryable failures back off and give up after a maximum.

Invariant: a request with `enqueued=True` is in exactly one place: an extraction task, the
dispatch queue, a dispatch worker, or a retry timer. It becomes False only on a terminal status.
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any, Protocol, assert_never

from notifier.extractor import ExtractionFailed, ExtractionResult, ExtractionSucceeded
from notifier.models import NotificationPayload, RequestRecord, Stage, Status
from notifier.provider_client import Delivered, Permanent, RateLimited, Retryable, SendResult
from notifier.repository import RequestRepository
from notifier.state import TERMINAL, transition

logger = logging.getLogger(__name__)

INTERNAL_ERROR = "internal_error"
RATE_LIMITED = "rate_limited"


class PayloadExtractor(Protocol):
    async def extract(self, request_id: str, user_input: str) -> ExtractionResult: ...


class Sender(Protocol):
    async def send(self, request_id: str, payload: NotificationPayload) -> SendResult: ...


class Limiter(Protocol):
    async def acquire(self) -> None: ...


class Orchestrator:
    def __init__(
        self,
        repo: RequestRepository,
        extractor: PayloadExtractor,
        notifier: Sender,
        limiter: Limiter,
        *,
        extraction_concurrency: int,
        dispatch_workers: int,
        notify_max_attempts: int,
        notify_max_rate_limited: int,
        backoff: Callable[[int], float],
        rate_limited_delay: Callable[[], float],
    ) -> None:
        if extraction_concurrency < 1:
            raise ValueError("extraction_concurrency must be >= 1")
        if dispatch_workers < 1:
            raise ValueError("dispatch_workers must be >= 1")
        if notify_max_attempts < 1:
            raise ValueError("notify_max_attempts must be >= 1")
        if notify_max_rate_limited < 1:
            raise ValueError("notify_max_rate_limited must be >= 1")
        self._repo = repo
        self._extractor = extractor
        self._notifier = notifier
        self._limiter = limiter
        self._dispatch_workers = dispatch_workers
        self._max_attempts = notify_max_attempts
        self._max_rate_limited = notify_max_rate_limited
        self._backoff = backoff
        self._rate_limited_delay = rate_limited_delay
        self._semaphore = asyncio.Semaphore(extraction_concurrency)
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._extractions: set[asyncio.Task[None]] = set()
        self._timers: set[asyncio.TimerHandle] = set()
        self._started = False

    # -- public API ---------------------------------------------------------------------------

    async def request_processing(self, id: str) -> RequestRecord | None:
        """Start the pipeline for `id` unless it is unknown, terminal or already running.

        Never waits on extraction or delivery: it only spawns a task.
        """
        record = await self._repo.get(id)
        if record is None:
            return None
        if record.status in TERMINAL or record.enqueued:
            return record
        # Dedupe relies on the repo returning the shared live object and on there being no
        # await between the check above and this flag: concurrent callers can't both start.
        record.enqueued = True
        task = asyncio.create_task(self._extract(id), name=f"extract-{id}")
        self._extractions.add(task)
        task.add_done_callback(self._extractions.discard)
        _log(record, "enqueued")
        await self._repo.save(record)
        return record

    def start(self) -> None:
        """Launch the dispatch workers. An orchestrator can be started only once."""
        if self._started:
            raise RuntimeError("orchestrator already started")
        self._started = True
        self._workers = [
            asyncio.create_task(self._worker(), name=f"dispatch-worker-{i}")
            for i in range(self._dispatch_workers)
        ]

    async def stop(self) -> None:
        """Cancel timers, workers and in-flight extractions and wait for them. Safe to call twice.

        Pending work is dropped at shutdown, which is acceptable for the in-memory store.
        """
        for timer in self._timers:
            timer.cancel()
        self._timers.clear()
        tasks = [*self._workers, *self._extractions]
        self._workers = []
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._extractions.clear()

    # -- stage A: extraction ------------------------------------------------------------------

    async def _extract(self, id: str) -> None:
        try:
            async with self._semaphore:
                await self._run_extraction(id)
        except Exception:
            logger.exception(
                "unexpected error extracting request %s",
                id,
                extra={"request_id": id, "stage": Stage.EXTRACTING.value, "outcome": "error"},
            )
            await self._fail_safely(id, INTERNAL_ERROR)

    async def _run_extraction(self, id: str) -> None:
        record = await self._repo.get(id)
        if record is None or record.status != Status.QUEUED:
            return
        transition(record, Status.PROCESSING)
        record.stage = Stage.EXTRACTING
        await self._repo.save(record)
        _log(record, "extracting")

        result = await self._extractor.extract(id, record.user_input)
        record.extraction_attempts = result.attempts
        match result:
            case ExtractionSucceeded(payload=payload, repairs=repairs):
                record.payload = payload
                transition(record, Status.QUEUED)
                record.stage = Stage.AWAITING_DISPATCH
                await self._repo.save(record)
                _log(record, "extracted", attempt=result.attempts, repairs=list(repairs))
                self._queue.put_nowait(id)
            case ExtractionFailed(reason=reason):
                await self._fail(record, reason, attempt=result.attempts)
            case _:
                assert_never(result)

    # -- stage B: dispatch --------------------------------------------------------------------

    async def _worker(self) -> None:
        while True:
            id = await self._queue.get()
            try:
                await self._dispatch(id)
            except Exception:
                logger.exception(
                    "unexpected error dispatching request %s",
                    id,
                    extra={"request_id": id, "stage": Stage.SENDING.value, "outcome": "error"},
                )
                await self._recover(id)

    async def _dispatch(self, id: str) -> None:
        record = await self._repo.get(id)
        if record is None or record.status != Status.QUEUED:
            return
        if record.payload is None:
            transition(record, Status.PROCESSING)
            await self._fail(record, INTERNAL_ERROR)
            return
        await self._limiter.acquire()
        transition(record, Status.PROCESSING)
        record.stage = Stage.SENDING
        await self._repo.save(record)

        result = await self._notifier.send(id, record.payload)
        match result:
            case Delivered(provider_id=provider_id):
                transition(record, Status.SENT)
                record.provider_id = provider_id
                record.stage = Stage.DONE
                record.enqueued = False
                await self._repo.save(record)
                _log(record, "sent", attempt=record.delivery_attempts + 1)
            case RateLimited():
                # A 429 is not the request's fault and does not consume an attempt, but a
                # provider that keeps answering 429 must not hold the request forever.
                if record.rate_limited_count >= self._max_rate_limited:
                    await self._fail(record, RATE_LIMITED, attempt=record.delivery_attempts + 1)
                    return
                record.rate_limited_count += 1
                transition(record, Status.QUEUED)
                record.stage = Stage.AWAITING_DISPATCH
                await self._repo.save(record)
                delay = self._rate_limited_delay()
                _log(record, "rate_limited", level=logging.DEBUG, delay_s=round(delay, 3))
                self._schedule(id, delay)
            case Retryable(reason=reason):
                await self._retry_or_fail(record, reason)
            case Permanent(reason=reason):
                await self._fail(record, reason, attempt=record.delivery_attempts + 1)
            case _:
                assert_never(result)

    async def _recover(self, id: str) -> None:
        """Put a request whose dispatch blew up back on track, never raising."""
        try:
            record = await self._repo.get(id)
            if record is None or record.status in TERMINAL:
                return
            if record.status == Status.QUEUED:
                # Failed before reaching the provider (e.g. in the limiter). It is no longer
                # in the queue, so it must go through the retry path too.
                transition(record, Status.PROCESSING)
            await self._retry_or_fail(record, INTERNAL_ERROR)
        except Exception:
            logger.exception("could not recover request %s", id, extra={"request_id": id})

    async def _retry_or_fail(self, record: RequestRecord, reason: str) -> None:
        """Retryable failure of a request in PROCESSING: back off or give up."""
        record.delivery_attempts += 1
        record.last_error = reason
        if record.delivery_attempts >= self._max_attempts:
            await self._fail(record, reason, attempt=record.delivery_attempts)
            return
        transition(record, Status.QUEUED)
        record.stage = Stage.AWAITING_DISPATCH
        await self._repo.save(record)
        delay = self._backoff(record.delivery_attempts)
        _log(
            record,
            "retry_scheduled",
            level=logging.WARNING,
            reason=reason,
            attempt=record.delivery_attempts,
            delay_s=round(delay, 3),
        )
        self._schedule(record.id, delay)

    def _schedule(self, id: str, delay: float) -> None:
        loop = asyncio.get_running_loop()

        def requeue() -> None:
            self._timers.discard(handle)
            self._queue.put_nowait(id)

        handle = loop.call_later(delay, requeue)
        self._timers.add(handle)

    # -- shared -------------------------------------------------------------------------------

    async def _fail(
        self, record: RequestRecord, reason: str, *, attempt: int | None = None
    ) -> None:
        """Move a request in PROCESSING to FAILED."""
        stage = record.stage
        transition(record, Status.FAILED)
        record.last_error = reason
        record.stage = Stage.DONE
        record.enqueued = False
        await self._repo.save(record)
        _log(record, "failed", level=logging.WARNING, reason=reason, attempt=attempt, at=stage)

    async def _fail_safely(self, id: str, reason: str) -> None:
        """Mark a request failed after an unexpected error, from whatever state it is in."""
        try:
            record = await self._repo.get(id)
            if record is None or record.status in TERMINAL:
                return
            if record.status == Status.QUEUED:
                transition(record, Status.PROCESSING)
            await self._fail(record, reason)
        except Exception:
            logger.exception("could not mark request %s failed", id, extra={"request_id": id})


def _log(
    record: RequestRecord,
    outcome: str,
    *,
    level: int = logging.INFO,
    reason: str | None = None,
    attempt: int | None = None,
    **fields: Any,
) -> None:
    """One structured event per state change. Never includes the input or the payload text."""
    logger.log(
        level,
        "request %s: %s%s",
        record.id,
        outcome,
        f" ({reason})" if reason else "",
        extra={
            "request_id": record.id,
            "status": record.status.value,
            "stage": fields.pop("at", record.stage).value,
            "outcome": outcome,
            "reason": reason,
            "attempt": attempt,
            **fields,
        },
    )
