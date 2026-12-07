"""Map a decoded LLM object onto the closed notification schema.

LLMs drift on key names ("Recipient", "body", "channel"...), add keys of their own and pick
loose value types. This stage keeps only `to`, `message` and `type`, under their canonical names,
with string values; anything unusable becomes None so the caller decides how to fill it.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from notifier.models import Channel

# Canonical name first: it wins over any alias present in the same object.
_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "to": (
        "to",
        "recipient",
        "destination",
        "destinatario",
        "receiver",
        "address",
        "email",
        "e-mail",
        "phone",
        "phone_number",
        "telefono",
        "teléfono",
    ),
    "message": ("message", "body", "text", "content", "mensaje", "msg"),
    "type": ("type", "channel", "method", "canal", "tipo"),
}
_KNOWN_KEYS = frozenset(alias for aliases in _FIELD_ALIASES.values() for alias in aliases)

_CHANNEL_SYNONYMS: dict[str, Channel] = {
    **dict.fromkeys(("email", "e-mail", "mail", "correo", "correo electrónico"), Channel.EMAIL),
    **dict.fromkeys(
        ("sms", "text", "texto", "phone", "telefono", "teléfono", "movil", "móvil", "mobile"),
        Channel.SMS,
    ),
}
_ERROR_KEY = "error"
_GENERIC_ERROR_CODE = "llm_error"
_MAX_ERROR_CODE_LENGTH = 64


@dataclass(frozen=True)
class NormalizedFields:
    """The three schema fields, each None when absent or unusable."""

    to: str | None
    message: str | None
    type: Channel | None
    repairs: tuple[str, ...] = ()


def normalize_fields(data: Mapping[str, Any]) -> NormalizedFields:
    """Extract `to`, `message` and `type` from `data`, recording every correction applied."""
    # Normalized key -> (key as the LLM wrote it, value).
    entries = {str(key).strip().lower(): (str(key), value) for key, value in data.items()}
    if len(entries) == 1 and not _KNOWN_KEYS.intersection(entries):
        _, only_value = next(iter(entries.values()))
        if isinstance(only_value, Mapping):  # e.g. {"notification": {"to": ...}}
            inner = normalize_fields(only_value)
            return NormalizedFields(
                inner.to, inner.message, inner.type, ("nested_unwrapped", *inner.repairs)
            )

    repairs: list[str] = []
    values: dict[str, Any] = {}
    for field, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            original_key, value = entries.get(alias, (alias, None))
            if value is not None:
                values[field] = value
                if original_key != field:
                    repairs.append("keys_aliased")
                break
    if any(key not in _KNOWN_KEYS for key in entries):
        repairs.append("extra_keys_dropped")

    to = _as_text(values.get("to"), repairs)
    message = _as_text(values.get("message"), repairs)
    raw_type = values.get("type")
    channel = normalize_channel(raw_type)
    if channel is not None and isinstance(raw_type, str) and raw_type.strip().lower() != channel:
        repairs.append("type_synonym_mapped")

    return NormalizedFields(
        to=to or None,
        message=message,
        type=channel,
        repairs=tuple(dict.fromkeys(repairs)),
    )


def normalize_channel(value: object) -> Channel | None:
    """Map a channel name or synonym to a `Channel`; None if unknown."""
    if not isinstance(value, str):
        return None
    return _CHANNEL_SYNONYMS.get(value.strip().lower())


def error_code(data: Mapping[str, Any]) -> str | None:
    """Return the snake_case code of an `{"error": ...}` answer, or None if there is none."""
    for key, value in data.items():
        if str(key).strip().lower() != _ERROR_KEY or value is None or value == "":
            continue
        if not isinstance(value, str):
            return _GENERIC_ERROR_CODE
        code = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
        return code[:_MAX_ERROR_CODE_LENGTH] or _GENERIC_ERROR_CODE
    return None


def _as_text(value: Any, repairs: list[str]) -> str | None:
    """Return `value` as stripped text; integers are coerced, other types are unusable."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, int) and not isinstance(value, bool):
        repairs.append("value_coerced")
        return str(value)
    return None
