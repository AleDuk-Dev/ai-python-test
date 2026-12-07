import pytest
from notifier.models import (
    Channel,
    CreateRequestIn,
    CreateRequestOut,
    NotificationPayload,
    RequestRecord,
    Stage,
    Status,
    StatusOut,
    is_email,
    normalize_phone,
)
from pydantic import ValidationError

# --- helpers ---------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["feda@test.com", "ana.perez+news@mail.example.es", "  user_1@sub-domain.io  "],
)
def test_is_email_accepts_valid_addresses(value: str) -> None:
    assert is_email(value)


@pytest.mark.parametrize(
    "value",
    ["", "feda", "feda@", "@test.com", "feda@test", "fe da@test.com", "a@b.c", "600111222"],
)
def test_is_email_rejects_invalid_addresses(value: str) -> None:
    assert not is_email(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("600111222", "600111222"),
        ("600-111-222", "600111222"),
        ("600 111 222", "600111222"),
        ("+34 600-111-222", "+34600111222"),
        ("(600) 111.2222", "6001112222"),
        ("+123456789012345", "+123456789012345"),
    ],
)
def test_normalize_phone_keeps_leading_plus_and_digits(value: str, expected: str) -> None:
    assert normalize_phone(value) == expected


@pytest.mark.parametrize(
    "value",
    ["", "12345678", "1234567890123456", "600-111-22a", "feda@test.com", "60+0111222", "+"],
)
def test_normalize_phone_rejects_invalid_numbers(value: str) -> None:
    assert normalize_phone(value) is None


# --- NotificationPayload ---------------------------------------------------


def test_payload_accepts_email() -> None:
    p = NotificationPayload(to="feda@test.com", message="hola", type=Channel.EMAIL)

    assert p.to == "feda@test.com"
    assert p.message == "hola"
    assert p.type is Channel.EMAIL


def test_payload_normalizes_phone_with_dashes() -> None:
    p = NotificationPayload.model_validate(
        {"to": "600-111-222", "message": "La reserva ha sido confirmada.", "type": "sms"}
    )

    assert p.to == "600111222"
    assert p.type is Channel.SMS


def test_payload_strips_message_and_recipient() -> None:
    p = NotificationPayload(to="  feda@test.com ", message="  hola  ", type=Channel.EMAIL)

    assert p.to == "feda@test.com"
    assert p.message == "hola"


def test_payload_is_frozen() -> None:
    p = NotificationPayload(to="feda@test.com", message="hola", type=Channel.EMAIL)

    with pytest.raises(ValidationError):
        p.message = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("to", ["feda@", "not-a-recipient", "12345678", ""])
def test_payload_rejects_invalid_recipient(to: str) -> None:
    with pytest.raises(ValidationError):
        NotificationPayload.model_validate({"to": to, "message": "hola", "type": "email"})


def test_payload_rejects_short_phone() -> None:
    with pytest.raises(ValidationError):
        NotificationPayload.model_validate({"to": "600-111", "message": "hola", "type": "sms"})


@pytest.mark.parametrize("message", ["", "   ", "\n\t"])
def test_payload_rejects_empty_message(message: str) -> None:
    with pytest.raises(ValidationError):
        NotificationPayload.model_validate(
            {"to": "feda@test.com", "message": message, "type": "email"}
        )


def test_payload_accepts_message_at_limit_and_rejects_longer() -> None:
    NotificationPayload(to="feda@test.com", message="x" * 1000, type=Channel.EMAIL)

    with pytest.raises(ValidationError):
        NotificationPayload(to="feda@test.com", message="x" * 1001, type=Channel.EMAIL)


def test_payload_rejects_unknown_channel() -> None:
    with pytest.raises(ValidationError):
        NotificationPayload.model_validate(
            {"to": "feda@test.com", "message": "hola", "type": "push"}
        )


@pytest.mark.parametrize(
    ("to", "type_"),
    [("feda@test.com", "sms"), ("600111222", "email")],
)
def test_payload_rejects_channel_mismatch(to: str, type_: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NotificationPayload.model_validate({"to": to, "message": "hola", "type": type_})

    assert "channel_mismatch" in str(exc_info.value)


# --- RequestRecord ---------------------------------------------------------


def test_new_record_defaults() -> None:
    r = RequestRecord.new("Manda un mail a feda@test.com diciendo hola")

    assert len(r.id) == 32
    int(r.id, 16)  # hex uuid4
    assert r.user_input == "Manda un mail a feda@test.com diciendo hola"
    assert r.status is Status.QUEUED
    assert r.stage is Stage.RECEIVED
    assert r.enqueued is False
    assert r.extraction_attempts == 0
    assert r.delivery_attempts == 0
    assert r.rate_limited_count == 0
    assert r.payload is None
    assert r.provider_id is None
    assert r.last_error is None
    assert r.created_at.tzinfo is not None


def test_new_records_have_unique_ids() -> None:
    assert RequestRecord.new("a").id != RequestRecord.new("a").id


def test_status_and_stage_values() -> None:
    assert [s.value for s in Status] == ["queued", "processing", "sent", "failed"]
    assert [c.value for c in Channel] == ["email", "sms"]
    assert [s.value for s in Stage] == [
        "received",
        "extracting",
        "awaiting_dispatch",
        "sending",
        "done",
    ]


# --- API schemas -----------------------------------------------------------


def test_create_request_strips_input() -> None:
    body = CreateRequestIn.model_validate({"user_input": "  hola  "})

    assert body.user_input == "hola"


@pytest.mark.parametrize("value", ["", "   ", "\n\t ", "x" * 2001])
def test_create_request_rejects_empty_or_too_long_input(value: str) -> None:
    with pytest.raises(ValidationError):
        CreateRequestIn.model_validate({"user_input": value})


def test_create_request_accepts_input_at_limit_after_stripping() -> None:
    body = CreateRequestIn.model_validate({"user_input": "  " + "x" * 2000 + "  "})

    assert len(body.user_input) == 2000


def test_create_request_rejects_missing_or_non_string_input() -> None:
    with pytest.raises(ValidationError):
        CreateRequestIn.model_validate({})
    with pytest.raises(ValidationError):
        CreateRequestIn.model_validate({"user_input": 123})


def test_response_schemas_serialize() -> None:
    assert CreateRequestOut(id="abc").model_dump() == {"id": "abc"}
    assert StatusOut(id="abc", status=Status.SENT).model_dump(mode="json") == {
        "id": "abc",
        "status": "sent",
    }


def test_create_request_strips_control_characters_but_keeps_newlines_and_tabs() -> None:
    body = CreateRequestIn.model_validate({"user_input": "Manda\x00 un\x1b mail\r\na\tx@y.com\x7f"})
    assert body.user_input == "Manda un mail\na\tx@y.com"


def test_create_request_with_only_control_characters_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CreateRequestIn.model_validate({"user_input": "\x00\x01\x1b"})
