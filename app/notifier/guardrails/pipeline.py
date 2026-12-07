"""The guardrail pipeline: raw LLM text in, `Valid | Retry | Reject` out.

Stages, in order (each one a pure function in its own module):
classify -> strip fences -> extract object -> parse/repair -> LLM error -> normalize -> validate.
"""

from collections import Counter

from notifier.guardrails.candidates import addressed_recipients
from notifier.guardrails.classify import classify_raw_output
from notifier.guardrails.extract import iter_json_objects, strip_code_fences
from notifier.guardrails.normalize import error_code, normalize_fields
from notifier.guardrails.repair import ParsedObject, parse_json_object
from notifier.guardrails.results import GuardrailResult, Reject, Retry
from notifier.guardrails.validate import validate_fields
from notifier.models import channel_for


def run_guardrails(raw: str, user_input: str) -> GuardrailResult:
    """Validate one LLM answer against the user's original request. Never raises."""
    verdict = classify_raw_output(raw)
    if verdict is not None:
        return verdict

    repairs: list[str] = []
    text = raw.replace("﻿", "")
    unfenced = strip_code_fences(text)
    if unfenced != text:
        repairs.append("markdown_stripped")

    found_object = False
    parsed: ParsedObject | None = None
    for span in iter_json_objects(unfenced):
        found_object = True
        parsed = parse_json_object(span)
        if parsed is not None:
            if span != unfenced.strip():
                repairs.append("json_extracted")
            break
    if parsed is None:
        return Retry("unparseable" if found_object else "no_json_object")
    if parsed.repairs:
        repairs.extend(("json_repaired", *parsed.repairs))

    code = error_code(parsed.data)
    if code is not None:
        return check_llm_error(code, user_input)

    fields = normalize_fields(parsed.data)
    return validate_fields(fields, user_input, (*repairs, *fields.repairs))


def check_llm_error(code: str, user_input: str) -> Reject | Retry:
    """Trust an LLM `{"error": code}` only when the input does not contradict it.

    The recipient codes are cross-checked against the deterministic scan of the input: a
    "missing" recipient the input clearly addresses, or "multiple" recipients where no channel
    has more than one, is a wrong answer worth another call. The other codes cannot be checked
    cheaply and are trusted.
    """
    addressed = addressed_recipients(user_input)
    if code == "missing_recipient" and len(addressed) == 1:
        return Retry("error_contradicts_input")
    if code == "multiple_recipients":
        per_channel = Counter(channel_for(candidate) for candidate in addressed)
        if all(count <= 1 for count in per_channel.values()):
            return Retry("error_contradicts_input")
    return Reject(code)
