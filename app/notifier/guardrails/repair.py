"""Tolerant JSON object parsing for LLM output.

`json.loads` is tried first. When it fails, a fixed sequence of small, string-aware repairs is
applied cumulatively and parsing is retried after each one that changes the text, so a clean
object is never rewritten and each defect costs one targeted fix. `ast.literal_eval` is the
last resort for Python-style literals (`None`, `True`). Nothing here raises: an object that
cannot be recovered yields None.
"""

import ast
import json
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_QUOTES = "\"'"
_SMART_DOUBLE_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‟": '"'})
# Where a JSON value can end, outside strings: a closing bracket, a digit or a literal.
_VALUE_END_RE = re.compile(r"[}\]]|\d|\b(?:true|false|null|True|False|None)\b")
# A key (or key and colon) left dangling by truncation: `, "extra"` or `, "extra":`.
_DANGLING_KEY_RE = re.compile(r"""([{,])\s*(?:"[^"]*"|'[^']*')\s*:?\s*$""")
_BARE_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_][\w-]*)(\s*:)")
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
_CLOSERS = {"{": "}", "[": "]"}


@dataclass(frozen=True)
class ParsedObject:
    """A decoded JSON object and the names of the repairs it needed (empty if none)."""

    data: dict[str, Any]
    repairs: tuple[str, ...]


@dataclass(frozen=True)
class _Segment:
    text: str
    is_string: bool
    closed: bool = True


def parse_object(text: str) -> dict[str, Any] | None:
    """Return the object encoded in `text`, repairing common LLM defects; None if impossible."""
    parsed = parse_json_object(text)
    return parsed.data if parsed is not None else None


def parse_json_object(text: str) -> ParsedObject | None:
    """Like `parse_object`, but also report which repairs were applied."""
    data = _loads(text)
    if data is not None:
        return ParsedObject(data, ())

    applied: list[str] = []
    current = text
    for name, repair in _REPAIRS:
        repaired = repair(current)
        if repaired == current:
            continue
        current = repaired
        applied.append(name)
        data = _loads(current)
        if data is not None:
            return ParsedObject(data, tuple(applied))

    for candidate in (text, current):
        data = _literal_eval(candidate)
        if data is not None:
            return ParsedObject(data, (*applied, "literal_eval"))
    return None


# --- repairs ---------------------------------------------------------------


def normalize_smart_quotes(text: str) -> str:
    """Turn typographic double quotes into ASCII ones."""
    return text.translate(_SMART_DOUBLE_QUOTES)


def strip_trailing_garbage(text: str) -> str:
    """Cut whatever follows the last complete value, e.g. a truncation marker like ` ...`."""
    segments = _segments(text)
    if segments and segments[-1].is_string and not segments[-1].closed:
        return text  # an open string is closed by the next repair, not cut
    last_end = 0
    offset = 0
    for segment in segments:
        if segment.is_string:
            last_end = offset + len(segment.text)
        else:
            for match in _VALUE_END_RE.finditer(segment.text):
                last_end = max(last_end, offset + match.end())
        offset += len(segment.text)
    return text[:last_end] if last_end else text


def close_unterminated(text: str) -> str:
    """Close an open string, drop a dangling key or comma, and close open brackets."""
    segments = _segments(text)
    if segments and segments[-1].is_string and not segments[-1].closed:
        text += segments[-1].text[0]
    text = text.rstrip()
    text = _DANGLING_KEY_RE.sub(lambda m: "{" if m.group(1) == "{" else "", text).rstrip()
    text = text.rstrip(",").rstrip()

    stack: list[str] = []
    for segment in _segments(text):
        if segment.is_string:
            continue
        for char in segment.text:
            if char in _CLOSERS:
                stack.append(_CLOSERS[char])
            elif stack and char == stack[-1]:
                stack.pop()
    return text + "".join(reversed(stack))


def convert_single_quotes(text: str) -> str:
    """Rewrite single-quoted strings as double-quoted JSON strings."""
    parts: list[str] = []
    for segment in _segments(text):
        if segment.is_string and segment.text[0] == "'" and segment.closed:
            inner = segment.text[1:-1].replace("\\'", "'")
            inner = re.sub(r'(?<!\\)"', r'\\"', inner)
            parts.append(f'"{inner}"')
        else:
            parts.append(segment.text)
    return "".join(parts)


def quote_bare_keys(text: str) -> str:
    """Quote identifier keys: `{to: "x"}` becomes `{"to": "x"}`."""
    return _map_outside_strings(text, lambda chunk: _BARE_KEY_RE.sub(r'\1"\2"\3', chunk))


def remove_trailing_commas(text: str) -> str:
    """Drop commas directly before a closing bracket."""
    return _map_outside_strings(text, lambda chunk: _TRAILING_COMMA_RE.sub(r"\1", chunk))


_REPAIRS: tuple[tuple[str, Callable[[str], str]], ...] = (
    ("smart_quotes_normalized", normalize_smart_quotes),
    ("trailing_garbage_stripped", strip_trailing_garbage),
    ("unterminated_closed", close_unterminated),
    ("single_quotes_converted", convert_single_quotes),
    ("bare_keys_quoted", quote_bare_keys),
    ("trailing_commas_removed", remove_trailing_commas),
)


# --- helpers ---------------------------------------------------------------


def _segments(text: str) -> list[_Segment]:
    """Split `text` into quoted strings (either quote style) and the code between them."""
    segments: list[_Segment] = []
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char not in _QUOTES:
            index += 1
            continue
        if index > start:
            segments.append(_Segment(text[start:index], is_string=False))
        end = _string_end(text, index)
        if end is None:
            segments.append(_Segment(text[index:], is_string=True, closed=False))
            return segments
        segments.append(_Segment(text[index:end], is_string=True))
        start = index = end
    if start < len(text):
        segments.append(_Segment(text[start:], is_string=False))
    return segments


def _string_end(text: str, start: int) -> int | None:
    quote = text[start]
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == quote:
            return index + 1
        index += 1
    return None


def _map_outside_strings(text: str, transform: Callable[[str], str]) -> str:
    return "".join(
        segment.text if segment.is_string else transform(segment.text)
        for segment in _segments(text)
    )


def _loads(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text, strict=False)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _literal_eval(text: str) -> dict[str, Any] | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # e.g. invalid escape sequences
            value = ast.literal_eval(text.strip())
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in value.items()}
