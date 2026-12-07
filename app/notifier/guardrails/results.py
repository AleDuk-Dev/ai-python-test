"""Outcome of running the guardrails on one LLM output."""

from dataclasses import dataclass

from notifier.models import NotificationPayload


@dataclass(frozen=True)
class Valid:
    """The output yielded a payload that is safe to send.

    `repairs` names every correction applied on the way, for structured logging.
    """

    payload: NotificationPayload
    repairs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Retry:
    """The output is unusable but a new LLM call may succeed (stochastic failure)."""

    reason: str


@dataclass(frozen=True)
class Reject:
    """The request itself cannot be fulfilled; calling the LLM again would not help."""

    reason: str


GuardrailResult = Valid | Retry | Reject
