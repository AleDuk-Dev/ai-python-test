"""Locate the JSON object inside a chatty LLM answer.

LLMs wrap their JSON in Markdown fences or prose. These helpers isolate the object text without
judging whether it parses; repairing it is the next stage's job.
"""

import re
from collections.abc import Iterator

_FENCE_RE = re.compile(r"```[ \t]*[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)(?:```|\Z)", re.DOTALL)
_QUOTES = "\"'"


def strip_code_fences(text: str) -> str:
    """Return the content of the first Markdown code block holding an object, else `text`.

    An unclosed fence (truncated answer) runs to the end of the text.
    """
    for match in _FENCE_RE.finditer(text):
        content = match.group(1)
        if "{" in content:
            return content
    return text


def iter_json_objects(text: str) -> Iterator[str]:
    """Yield each top-level `{...}` span of `text`, in order.

    Braces inside quoted strings (single or double quotes, with backslash escapes) are ignored.
    An object that is never closed is yielded up to the end of the text and ends the iteration.
    """
    position = text.find("{")
    while position != -1:
        end = _object_end(text, position)
        if end is None:
            yield text[position:]
            return
        yield text[position:end]
        position = text.find("{", end)


def extract_json_object(text: str) -> str | None:
    """Return the first top-level object span of `text`, or None if there is none."""
    return next(iter_json_objects(text), None)


def _object_end(text: str, start: int) -> int | None:
    """Return the index just past the brace closing the object opened at `start`."""
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in _QUOTES:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None
