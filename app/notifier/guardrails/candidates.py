"""Recipient candidates found in the raw user input.

The user input is the source of truth for *who* may be notified: the LLM may only pick a
recipient that literally appears there (grounding), and an input naming several recipients
is ambiguous by contract.

Not every phone-like number is a recipient, though: "SMS al 600111222: tu pedido 123456789"
addresses one phone and quotes an order number. A phone candidate is *addressed* when a
recipient cue ("al", "para", "teléfono", "to"...) shortly precedes it in the same sentence, or
when it is listed right after another addressed candidate ("al 600111222 y 699888777").
Email addresses are always addressed.
"""

import re
from dataclasses import dataclass

from notifier.models import MAX_PHONE_DIGITS, MIN_PHONE_DIGITS, is_email, normalize_phone

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# A maximal run of digits with at most one separator (space, dot, dash, parenthesis) between
# them. The lookarounds keep it from starting or ending inside a word, an email address or a
# time such as "10:00". The run is matched whole, so a card number never yields a phone-sized
# slice of itself.
_DIGIT_RUN_RE = re.compile(r"(?<![\w@+])(?<!\d:)\+?\(?\d(?:\)?[ .-]?\(?\d)*(?![\w@]|:\d)")

# Words that introduce a recipient, matched as whole words in either language.
_CUE_RE = re.compile(
    r"\b(?:al|a|para|n[uú]mero|tel|tel[eé]fono|m[oó]vil|celular|sms|whatsapp|phone|number|to)\b",
    re.IGNORECASE,
)
_CUE_WINDOW = 25
# End of a sentence; "Tel." is an abbreviation, not a full stop.
_SENTENCE_END_RE = re.compile(r"(?<!\btel)[.!?](?=\s|$)|\n", re.IGNORECASE)
# Text that only separates two items of a list: "600111222, 699888777 y 611222333".
_LIST_GAP_RE = re.compile(r"[\s,;/&]*(?:(?:y|o|and|or)\b[\s,;/&]*)?", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    """A canonical recipient found in the input, and whether the input addresses it."""

    value: str
    addressed: bool


def canonical_recipient(value: str) -> str | None:
    """Return the comparable form of a recipient, or None if it is neither email nor phone.

    Emails are lowercased (providers treat them case-insensitively and the mock LLM lowercases
    everything it echoes); phones keep an optional leading '+' followed by digits only.
    """
    value = value.strip()
    if is_email(value):
        return value.lower()
    return normalize_phone(value)


def scan_recipients(user_input: str) -> list[Candidate]:
    """Return the distinct candidates in `user_input`, in order of first appearance.

    A value written several times is addressed if any of its occurrences is.
    """
    found: list[tuple[int, int, str]] = []
    email_spans: list[tuple[int, int]] = []
    for match in _EMAIL_RE.finditer(user_input):
        email_spans.append(match.span())
        found.append((match.start(), match.end(), match.group().lower()))
    for match in _DIGIT_RUN_RE.finditer(user_input):
        start, end = match.span()
        if any(s <= start < e or s < end <= e for s, e in email_spans):
            continue
        found.extend(_phones_in_run(match.group(), start))

    candidates: dict[str, bool] = {}
    previous: tuple[int, bool] | None = None  # (end, addressed) of the previous occurrence
    for start, end, value in sorted(found):
        addressed = is_email(value) or _is_addressed(user_input, start, previous)
        candidates[value] = candidates.get(value, False) or addressed
        previous = (end, addressed)
    return [Candidate(value, addressed) for value, addressed in candidates.items()]


def find_recipients(user_input: str) -> list[str]:
    """Return every distinct canonical recipient in `user_input` (the grounding set)."""
    return [candidate.value for candidate in scan_recipients(user_input)]


def addressed_recipients(user_input: str) -> list[str]:
    """Return the distinct canonical recipients that `user_input` actually addresses."""
    return [candidate.value for candidate in scan_recipients(user_input) if candidate.addressed]


def _phones_in_run(run: str, offset: int) -> list[tuple[int, int, str]]:
    """Split a digit run into phones: the whole run, or numbers written side by side.

    A run longer than a phone is accepted only when every space-separated piece of it is a
    phone on its own ("600111222 699888777"); otherwise it is some other number (a card, an
    IBAN...) and yields nothing.
    """
    phone = normalize_phone(run)
    if phone is not None:
        return [(offset, offset + len(run), phone)]
    if sum(char.isdigit() for char in run) <= MAX_PHONE_DIGITS:
        return []
    phones: list[tuple[int, int, str]] = []
    for piece in re.finditer(r"\S+", run):
        phone = normalize_phone(piece.group())
        if phone is None:
            return []
        phones.append((offset + piece.start(), offset + piece.end(), phone))
    return phones


def _is_addressed(user_input: str, start: int, previous: tuple[int, bool] | None) -> bool:
    window_start = max(0, start - _CUE_WINDOW)
    if previous is not None:
        previous_end, previous_addressed = previous
        if previous_addressed and _LIST_GAP_RE.fullmatch(user_input, previous_end, start):
            return True
        window_start = max(window_start, previous_end)
    window = user_input[window_start:start]
    sentence_ends = list(_SENTENCE_END_RE.finditer(window))
    if sentence_ends:
        window = window[sentence_ends[-1].end() :]
    return _CUE_RE.search(window) is not None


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
