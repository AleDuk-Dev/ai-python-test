"""Turn a natural-language request into a validated notification payload.

One extraction is a bounded loop of LLM calls. Each answer goes through the guardrails:
- `Valid` ends the loop with a payload;
- `Reject` ends it at once: the request itself is unfulfillable, another call cannot help;
- `Retry` (a refusal, unparseable output...) and retryable transport errors use up an attempt.
A recipient that is not in the input gets one more chance; a second one in a row is treated as
a rejection, since the model keeps steering towards an address the user never wrote.
"""

import asyncio
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from notifier.ai_client import AICompletion, AIResult
from notifier.guardrails import Reject, Retry, Valid, run_guardrails
from notifier.models import NotificationPayload
from notifier.prompting import PROMPT_VERSION, build_messages

logger = logging.getLogger(__name__)

_UNGROUNDED = "ungrounded_recipient"
_BACKOFF_STEP_SECONDS = 0.2


class AICompleter(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> AIResult: ...


@dataclass(frozen=True)
class ExtractionSucceeded:
    payload: NotificationPayload
    attempts: int
    repairs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractionFailed:
    reason: str
    attempts: int
    # True when every attempt failed for a transient reason; False for a definitive rejection.
    retryable_exhausted: bool


ExtractionResult = ExtractionSucceeded | ExtractionFailed


class Extractor:
    def __init__(
        self,
        ai: AICompleter,
        max_attempts: int,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        self._ai = ai
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._clock = clock

    async def extract(self, request_id: str, user_input: str) -> ExtractionResult:
        messages = build_messages(user_input)
        log = _AttemptLog(request_id, user_input)
        reason = "no_attempt"
        previous_reason: str | None = None

        for attempt in range(1, self._max_attempts + 1):
            started = self._clock()
            answer = await self._ai.complete(messages)
            latency_ms = (self._clock() - started) * 1000.0

            if not isinstance(answer, AICompletion):
                reason = f"ai_{answer.kind}"
                log.attempt(attempt, "ai_error", reason, (), latency_ms)
                if not answer.retryable:
                    return ExtractionFailed(reason, attempt, retryable_exhausted=False)
                if attempt < self._max_attempts:
                    await self._sleep(_BACKOFF_STEP_SECONDS * attempt)
                previous_reason = reason
                continue

            verdict = run_guardrails(answer.content, user_input)
            match verdict:
                case Valid(payload, repairs):
                    log.attempt(attempt, "valid", None, repairs, latency_ms)
                    return ExtractionSucceeded(payload, attempt, repairs)
                case Reject(reason):
                    log.attempt(attempt, "reject", reason, (), latency_ms)
                    return ExtractionFailed(reason, attempt, retryable_exhausted=False)
                case Retry(reason):
                    log.attempt(attempt, "retry", reason, (), latency_ms)
                    if reason == _UNGROUNDED and previous_reason == _UNGROUNDED:
                        return ExtractionFailed(reason, attempt, retryable_exhausted=False)
            previous_reason = reason

        return ExtractionFailed(reason, self._max_attempts, retryable_exhausted=True)


class _AttemptLog:
    """Structured per-attempt log records. Never carries the user input or the message text."""

    def __init__(self, request_id: str, user_input: str) -> None:
        self._fields = {
            "request_id": request_id,
            "stage": "extracting",
            "prompt_version": PROMPT_VERSION,
            "input_sha256": hashlib.sha256(user_input.encode()).hexdigest()[:12],
            "input_length": len(user_input),
        }

    def attempt(
        self,
        attempt: int,
        outcome: str,
        reason: str | None,
        repairs: tuple[str, ...],
        latency_ms: float,
    ) -> None:
        level = logging.INFO if outcome in ("valid", "reject") else logging.WARNING
        logger.log(
            level,
            "extraction attempt %d: %s%s",
            attempt,
            outcome,
            f" ({reason})" if reason else "",
            extra={
                **self._fields,
                "attempt": attempt,
                "outcome": outcome,
                "reason": reason,
                "repairs": list(repairs),
                "latency_ms": round(latency_ms, 1),
            },
        )
