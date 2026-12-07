from typing import Any

import pytest
from notifier.guardrails.normalize import (
    NormalizedFields,
    error_code,
    normalize_channel,
    normalize_fields,
)
from notifier.models import Channel


def test_canonical_object_passes_through_without_repairs() -> None:
    data = {"to": "a@b.com", "message": "hola", "type": "email"}
    assert normalize_fields(data) == NormalizedFields("a@b.com", "hola", Channel.EMAIL, ())


@pytest.mark.parametrize(
    "data",
    [
        {"Recipient": "a@b.com", "body": "hola", "channel": "email"},
        {"To": "a@b.com", "Message": "hola", "Type": "email"},
        {"destination": "a@b.com", "text": "hola", "method": "email"},
        {"destinatario": "a@b.com", "mensaje": "hola", "canal": "email"},
        {"email": "a@b.com", "content": "hola", "type": "email"},
        {" TO ": "a@b.com", "MESSAGE": "hola", "TYPE": "email"},
    ],
)
def test_key_aliases_are_mapped(data: dict[str, Any]) -> None:
    fields = normalize_fields(data)
    assert (fields.to, fields.message, fields.type) == ("a@b.com", "hola", Channel.EMAIL)
    assert "keys_aliased" in fields.repairs


def test_phone_key_holds_the_recipient() -> None:
    fields = normalize_fields({"phone": "600111222", "message": "hola"})
    assert (fields.to, fields.type) == ("600111222", None)


def test_canonical_key_wins_over_aliases() -> None:
    fields = normalize_fields({"email": "other@b.com", "to": "a@b.com", "message": "hola"})
    assert fields.to == "a@b.com"


def test_unknown_keys_are_dropped() -> None:
    data = {
        "to": "a@b.com",
        "message": "hola",
        "type": "email",
        "confidence": 0.99,
        "latency_ms": 120,
    }
    fields = normalize_fields(data)
    assert fields == NormalizedFields("a@b.com", "hola", Channel.EMAIL, ("extra_keys_dropped",))


@pytest.mark.parametrize(
    ("data", "expected_to", "expected_message"),
    [
        ({"to": None, "message": None}, None, None),
        ({"to": "  ", "message": "  hola  "}, None, "hola"),
        ({"to": ["a@b.com"], "message": {"text": "hola"}}, None, None),
        ({"to": True, "message": False}, None, None),
        ({"to": 1.5, "message": 3.0}, None, None),
        ({"message": ""}, None, ""),
    ],
)
def test_unusable_values_count_as_missing(
    data: dict[str, Any], expected_to: str | None, expected_message: str | None
) -> None:
    fields = normalize_fields(data)
    assert (fields.to, fields.message) == (expected_to, expected_message)


def test_integers_are_coerced_to_strings() -> None:
    fields = normalize_fields({"to": 600111222, "message": 1234})
    assert (fields.to, fields.message) == ("600111222", "1234")
    assert "value_coerced" in fields.repairs


def test_single_nested_object_is_unwrapped() -> None:
    fields = normalize_fields({"notification": {"to": "a@b.com", "message": "hola"}})
    assert (fields.to, fields.message) == ("a@b.com", "hola")
    assert "nested_unwrapped" in fields.repairs


def test_nested_object_next_to_known_keys_is_not_unwrapped() -> None:
    fields = normalize_fields({"message": "hola", "meta": {"to": "evil@x.com"}})
    assert fields.to is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("email", Channel.EMAIL),
        (" E-Mail ", Channel.EMAIL),
        ("mail", Channel.EMAIL),
        ("correo", Channel.EMAIL),
        ("SMS", Channel.SMS),
        ("text", Channel.SMS),
        ("texto", Channel.SMS),
        ("phone", Channel.SMS),
        ("teléfono", Channel.SMS),
        ("telefono", Channel.SMS),
        ("móvil", Channel.SMS),
        ("movil", Channel.SMS),
        ("fax", None),
        ("", None),
        (None, None),
        (1, None),
    ],
)
def test_normalize_channel(value: object, expected: Channel | None) -> None:
    assert normalize_channel(value) is expected


def test_channel_synonyms_are_reported() -> None:
    fields = normalize_fields({"to": "a@b.com", "message": "hola", "type": "correo"})
    assert fields.type is Channel.EMAIL
    assert "type_synonym_mapped" in fields.repairs


def test_unknown_channel_counts_as_missing() -> None:
    assert normalize_fields({"to": "a@b.com", "message": "hola", "type": "fax"}).type is None


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"error": "missing_recipient"}, "missing_recipient"),
        ({"Error": "Multiple Recipients"}, "multiple_recipients"),
        ({"error": "channel-mismatch!"}, "channel_mismatch"),
        ({"error": 42}, "llm_error"),
        ({"error": True}, "llm_error"),
        ({"error": "   "}, "llm_error"),
        ({"error": None, "to": "a@b.com"}, None),
        ({"error": "", "to": "a@b.com"}, None),
        ({"to": "a@b.com"}, None),
    ],
)
def test_error_code(data: dict[str, Any], expected: str | None) -> None:
    assert error_code(data) == expected
