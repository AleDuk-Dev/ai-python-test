"""Final checks: recipient policy, bounded gap filling, schema validation and grounding."""

from pydantic import ValidationError

from notifier.guardrails.candidates import canonical_recipient, find_recipients, ground_recipient
from notifier.guardrails.normalize import NormalizedFields
from notifier.guardrails.results import GuardrailResult, Reject, Retry, Valid
from notifier.models import NotificationPayload, channel_for

# NotificationPayload error prefix -> outcome. A message over the limit comes from the user's
# own request, so asking the LLM again would not shorten it.
_PAYLOAD_ERRORS: tuple[tuple[str, GuardrailResult], ...] = (
    ("channel_mismatch", Reject("channel_mismatch")),
    ("message_too_long", Reject("message_too_long")),
    ("empty_message", Retry("empty_message")),
    ("invalid_recipient", Retry("invalid_recipient")),
)


def validate_fields(
    fields: NormalizedFields, user_input: str, repairs: tuple[str, ...] = ()
) -> GuardrailResult:
    """Turn normalized fields into a payload the user input actually asked for.

    - More than one recipient in the input is ambiguous: rejected, never guessed.
    - A missing `to` is taken from the input only when it names exactly one recipient.
    - A missing `type` is inferred from the format of `to`; a contradictory one is rejected.
    - The final `to` must be one of the input's recipients (grounding), which blocks
      hallucinated or injected addresses.
    """
    applied = list(repairs)
    candidates = find_recipients(user_input)
    if len(candidates) > 1:
        return Reject("multiple_recipients")

    to = fields.to
    if to is None:
        if len(candidates) != 1:
            return Retry("missing_recipient_field")
        to = candidates[0]
        applied.append("to_from_input")
    if fields.message is None:
        return Retry("missing_message_field")

    recipient = canonical_recipient(to)
    recipient_channel = channel_for(recipient) if recipient is not None else None
    if recipient is None or recipient_channel is None:
        return Retry("invalid_recipient")
    channel = fields.type
    if channel is None:
        channel = recipient_channel
        applied.append("type_inferred")

    try:
        payload = NotificationPayload(to=recipient, message=fields.message, type=channel)
    except ValidationError as error:
        return _payload_error(error)

    grounded = ground_recipient(payload.to, candidates)
    if grounded is None:
        return Retry("ungrounded_recipient")
    if grounded != payload.to:
        payload = NotificationPayload(to=grounded, message=payload.message, type=payload.type)
    return Valid(payload, tuple(dict.fromkeys(applied)))


def _payload_error(error: ValidationError) -> GuardrailResult:
    messages = " ".join(str(detail["msg"]) for detail in error.errors())
    for prefix, outcome in _PAYLOAD_ERRORS:
        if prefix in messages:
            return outcome
    return Retry("invalid_payload")
