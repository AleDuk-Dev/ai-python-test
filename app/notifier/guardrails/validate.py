"""Final checks: recipient policy, bounded gap filling, schema validation and grounding."""

from pydantic import ValidationError

from notifier.guardrails.candidates import (
    addressed_recipients,
    canonical_recipient,
    find_recipients,
    ground_recipient,
)
from notifier.guardrails.normalize import NormalizedFields
from notifier.guardrails.results import GuardrailResult, Reject, Retry, Valid
from notifier.models import Channel, NotificationPayload, channel_for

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

    - More than one distinct addressed recipient of the resolved channel (two emails for an
      email, two phones for an SMS) is ambiguous: rejected, never guessed. The resolved `to`
      always counts as addressed. Numbers without a recipient cue ("tu pedido 123456789") and
      candidates of the other channel are message content.
    - A missing `to` is taken from the input only when it addresses exactly one recipient.
    - A missing `type` is inferred from the format of `to`; a contradictory one is rejected.
    - The final `to` must be one of the input's recipients (grounding), which blocks
      hallucinated or injected addresses.
    """
    applied = list(repairs)
    candidates = find_recipients(user_input)
    addressed = addressed_recipients(user_input)

    to = fields.to
    if to is None:
        if fields.type is not None and _count_of_channel(addressed, fields.type) > 1:
            return Reject("multiple_recipients")
        if len(addressed) != 1:
            return Retry("missing_recipient_field")
        to = addressed[0]
        applied.append("to_from_input")

    recipient = canonical_recipient(to)
    recipient_channel = channel_for(recipient) if recipient is not None else None
    if recipient is None or recipient_channel is None:
        return Retry("invalid_recipient")
    same_channel = {c for c in addressed if channel_for(c) is recipient_channel}
    resolved = ground_recipient(recipient, candidates)
    if resolved is not None:
        same_channel.add(resolved)
    if len(same_channel) > 1:
        return Reject("multiple_recipients")
    if fields.message is None:
        return Retry("missing_message_field")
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


def _count_of_channel(candidates: list[str], channel: Channel) -> int:
    return sum(1 for candidate in candidates if channel_for(candidate) is channel)


def _payload_error(error: ValidationError) -> GuardrailResult:
    messages = " ".join(str(detail["msg"]) for detail in error.errors())
    for prefix, outcome in _PAYLOAD_ERRORS:
        if prefix in messages:
            return outcome
    return Retry("invalid_payload")
