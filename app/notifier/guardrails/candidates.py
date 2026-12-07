"""Recipient candidates found in the raw user input.

The user input is the source of truth for *who* may be notified: the LLM may only pick a
recipient that literally appears there (grounding), and an input naming several recipients
is ambiguous by contract.
"""

import re

from notifier.models import MIN_PHONE_DIGITS, is_email, normalize_phone

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Digits with at most one separator (space, dot, dash, parenthesis) between them. The lookarounds
# keep it from starting or ending inside a word, an email address or a time such as "10:00".
_PHONE_RE = re.compile(r"(?<![\w@+])(?<!\d:)\+?\(?\d(?:\)?[ .-]?\(?\d){8,14}(?![\w@]|:\d)")


def canonical_recipient(value: str) -> str | None:
    """Return the comparable form of a recipient, or None if it is neither email nor phone.

    Emails are lowercased (providers treat them case-insensitively and the mock LLM lowercases
    everything it echoes); phones keep an optional leading '+' followed by digits only.
    """
    value = value.strip()
    if is_email(value):
        return value.lower()
    return normalize_phone(value)


def find_recipients(user_input: str) -> list[str]:
    """Return the distinct canonical recipients in `user_input`, in order of appearance."""
    found: list[tuple[int, str]] = []
    email_spans: list[tuple[int, int]] = []
    for match in _EMAIL_RE.finditer(user_input):
        email_spans.append(match.span())
        found.append((match.start(), match.group().lower()))
    for match in _PHONE_RE.finditer(user_input):
        start, end = match.span()
        if any(s <= start < e or s < end <= e for s, e in email_spans):
            continue
        phone = normalize_phone(match.group())
        if phone is not None:
            found.append((start, phone))

    recipients: list[str] = []
    for _, value in sorted(found):
        if value not in recipients:
            recipients.append(value)
    return recipients


def ground_recipient(to: str, candidates: list[str]) -> str | None:
    """Return the input candidate that `to` refers to, or None if it is not grounded.

    A phone with an international prefix on only one side still matches when the remaining
    digits are identical (e.g. "600111222" and "+34600111222").
    """
    canonical = canonical_recipient(to)
    if canonical is None:
        return None
    if canonical in candidates:
        return canonical
    if is_email(canonical):
        return None
    for candidate in candidates:
        if is_email(candidate):
            continue
        if _same_line(canonical, candidate):
            return candidate
    return None


def _same_line(a: str, b: str) -> bool:
    shorter, longer = sorted((a, b), key=len)
    return (
        longer.startswith("+")
        and not shorter.startswith("+")
        and len(shorter) >= MIN_PHONE_DIGITS
        and longer.endswith(shorter)
    )
