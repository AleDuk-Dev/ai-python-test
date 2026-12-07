"""Domain models, value validation and API schemas."""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_USER_INPUT_LENGTH = 2000
MAX_MESSAGE_LENGTH = 1000
MIN_PHONE_DIGITS = 9
MAX_PHONE_DIGITS = 15

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Optional leading '+', then digits and common separators only.
_PHONE_RE = re.compile(r"\+?[\d\s().-]+")
# C0/C1 control characters and DEL, except tab and newline.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class Status(StrEnum):
    """Public lifecycle status exposed by the API."""

    QUEUED = "queued"
    PROCESSING = "processing"
    SENT = "sent"
    FAILED = "failed"


class Stage(StrEnum):
    """Internal pipeline stage, used for logs and debugging only."""

    RECEIVED = "received"
    EXTRACTING = "extracting"
    AWAITING_DISPATCH = "awaiting_dispatch"
    SENDING = "sending"
    DONE = "done"


class Channel(StrEnum):
    EMAIL = "email"
    SMS = "sms"


def is_email(value: str) -> bool:
    """Return True if `value` (ignoring surrounding whitespace) looks like an email address."""
    return _EMAIL_RE.fullmatch(value.strip()) is not None


def normalize_phone(value: str) -> str | None:
    """Normalize a phone number to an optional leading '+' followed by digits.

    Returns None when `value` contains anything other than digits and common separators,
    or when the digit count is outside the accepted range.
    """
    candidate = value.strip()
    if _PHONE_RE.fullmatch(candidate) is None:
        return None
    digits = re.sub(r"\D", "", candidate)
    if not MIN_PHONE_DIGITS <= len(digits) <= MAX_PHONE_DIGITS:
        return None
    return ("+" if candidate.startswith("+") else "") + digits


def strip_control_chars(value: str) -> str:
    """Remove control characters (keeping newlines and tabs) from untrusted text."""
    return _CONTROL_RE.sub("", value)


def channel_for(to: str) -> Channel | None:
    """Infer the delivery channel from the recipient format."""
    if is_email(to):
        return Channel.EMAIL
    if normalize_phone(to) is not None:
        return Channel.SMS
    return None


class NotificationPayload(BaseModel):
    """A validated notification, ready to be sent to the provider."""

    model_config = ConfigDict(frozen=True)

    to: str
    message: str
    type: Channel

    @field_validator("to")
    @classmethod
    def _validate_to(cls, value: str) -> str:
        value = value.strip()
        if is_email(value):
            return value
        phone = normalize_phone(value)
        if phone is not None:
            return phone
        raise ValueError("invalid_recipient: expected an email address or a phone number")

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("empty_message")
        if len(value) > MAX_MESSAGE_LENGTH:
            raise ValueError(f"message_too_long: at most {MAX_MESSAGE_LENGTH} characters")
        return value

    @model_validator(mode="after")
    def _check_channel(self) -> "NotificationPayload":
        expected = channel_for(self.to)
        if expected is not self.type:
            raise ValueError(f"channel_mismatch: recipient requires {expected}, got {self.type}")
        return self


@dataclass
class RequestRecord:
    """Mutable state of a notification request as it moves through the pipeline."""

    id: str
    user_input: str
    status: Status = Status.QUEUED
    stage: Stage = Stage.RECEIVED
    enqueued: bool = False
    extraction_attempts: int = 0
    delivery_attempts: int = 0
    rate_limited_count: int = 0
    payload: NotificationPayload | None = None
    provider_id: str | None = None
    last_error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def new(cls, user_input: str) -> "RequestRecord":
        return cls(id=uuid4().hex, user_input=user_input)


class CreateRequestIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    user_input: str = Field(min_length=1, max_length=MAX_USER_INPUT_LENGTH)

    @field_validator("user_input", mode="before")
    @classmethod
    def _sanitize(cls, value: object) -> object:
        # Runs before stripping and length checks, so control-only input ends up empty.
        return strip_control_chars(value) if isinstance(value, str) else value


class CreateRequestOut(BaseModel):
    id: str


class StatusOut(BaseModel):
    id: str
    status: Status
