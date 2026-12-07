"""Guardrails that turn raw LLM output into a validated notification payload.

All functions are pure (no I/O, no clock, no randomness), so every stage is unit-testable.
"""

from notifier.guardrails.pipeline import run_guardrails
from notifier.guardrails.results import GuardrailResult, Reject, Retry, Valid

__all__ = ["GuardrailResult", "Reject", "Retry", "Valid", "run_guardrails"]
