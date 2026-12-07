"""The guardrail pipeline: raw LLM text in, `Valid | Retry | Reject` out.

Stages, in order (each one a pure function in its own module):
classify -> strip fences -> extract object -> parse/repair -> LLM error -> normalize -> validate.
"""

from notifier.guardrails.classify import classify_raw_output
from notifier.guardrails.extract import iter_json_objects, strip_code_fences
from notifier.guardrails.normalize import error_code, normalize_fields
from notifier.guardrails.repair import ParsedObject, parse_json_object
from notifier.guardrails.results import GuardrailResult, Reject, Retry
from notifier.guardrails.validate import validate_fields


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
        return Reject(code)

    fields = normalize_fields(parsed.data)
    return validate_fields(fields, user_input, (*repairs, *fields.repairs))
