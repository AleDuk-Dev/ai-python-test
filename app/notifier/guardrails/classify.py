"""First look at the raw LLM text, before any parsing.

Plain-text answers come in two kinds that must be told apart because they drive the retry
policy: a deterministic "I cannot identify X" (the request lacks data, so retrying only burns
LLM calls) and a stochastic refusal (a new call usually succeeds). An inability counts as
deterministic only when it names the missing field (destination, recipient, type); a bare
"I cannot process this request", with or without an apology or a policy, is a refusal. Any
text that carries a JSON object is left to the parsing stages, even if it also contains prose.
"""

import re

from notifier.guardrails.results import Reject, Retry

_INABILITY_RE = re.compile(
    r"\b(?:cannot|can't|can not|unable to|could not|couldn't)\s+"
    r"(?:process|identify|find|determine|extract)\b",
    re.IGNORECASE,
)
_RECIPIENT_HINT_RE = re.compile(r"\b(?:destination|recipient|both)\b", re.IGNORECASE)
_TYPE_HINT_RE = re.compile(r"\btype\b", re.IGNORECASE)

_REFUSAL_RE = re.compile(
    r"lo siento|no tengo permitido|no puedo|\brefus|\bviola|pol[ií]tica|\bpolicy\b|flagged"
    r"|as an ai|\bsorry\b|can't help|cannot help|not allowed",
    re.IGNORECASE,
)


def classify_raw_output(raw: str) -> Retry | Reject | None:
    """Return a verdict for plain-text outputs, or None to continue with JSON extraction."""
    text = raw.replace("﻿", "").strip()
    if not text:
        return Retry("empty_response")
    if "{" in text:
        return None
    inability = _INABILITY_RE.search(text) is not None
    if inability:
        code = _missing_field_code(text)
        if code is not None:
            return Reject(code)
    if inability or _REFUSAL_RE.search(text):
        return Retry("refusal")
    return None


def _missing_field_code(text: str) -> str | None:
    if _RECIPIENT_HINT_RE.search(text):
        return "missing_recipient"
    if _TYPE_HINT_RE.search(text):
        return "missing_type"
    return None
