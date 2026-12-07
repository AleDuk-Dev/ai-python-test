"""Output shapes of the mock LLM (`provider/responses.py`) with their expected guardrail outcome.

Each template is the literal f-string body from `generate_ai_response`, used here with
`str.format`, so `{{`/`}}` render as literal braces exactly as in the provider.
"""

import re
from dataclasses import dataclass
from typing import Literal

# The four prompts sent by the load test (platform/k6/test.js).
K6_PROMPTS = (
    "Enviar email a juan@example.com diciendo que su paquete está en camino.",
    "Avisar por SMS al 600-111-222 que la reserva ha sido confirmada.",
    "Manda un correo a marta@app.com: Tienes un nuevo mensaje.",
    "Recordatorio por teléfono al 699888777: cita a las 10:00",
)


@dataclass(frozen=True)
class MockExtraction:
    """What the mock derives from a prompt before choosing an output shape."""

    target: str
    msg: str
    type: str


def mock_extraction(prompt: str) -> MockExtraction:
    """Replicate the entity extraction of `ai_extract` in `provider/app.py`."""
    lowered = prompt.lower()
    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", lowered)
    phone_match = re.search(r"\b\d{3}-?\d{3}-?\d{3,4}\b", lowered)
    match = email_match or phone_match
    if match is None:
        raise ValueError(f"the mock finds no recipient in {prompt!r}")
    if "email" in lowered or (email_match and "sms" not in lowered):
        notif_type = "email"
    elif "sms" in lowered or "teléfono" in lowered or phone_match:
        notif_type = "sms"
    else:
        raise ValueError(f"the mock finds no channel in {prompt!r}")
    msg = lowered.split(":")[-1].strip() if ":" in lowered else lowered[:50]
    return MockExtraction(match.group(0), msg, notif_type)


@dataclass(frozen=True)
class OutputShape:
    name: str
    template: str
    expected: Literal["valid", "retry"]
    # Repairs the guardrails must report for this shape (a subset of the reported ones).
    repairs: tuple[str, ...] = ()
    retry_reason: str | None = None

    def render(self, extraction: MockExtraction) -> str:
        return self.template.format(
            target=extraction.target, msg=extraction.msg, notif_type=extraction.type
        )


OUTPUT_SHAPES = (
    OutputShape(
        "clean",
        '{{"to": "{target}", "message": "{msg}", "type": "{notif_type}"}}',
        "valid",
    ),
    OutputShape(
        "alias_recipient_body_channel",
        '{{"Recipient": "{target}", "body": "{msg}", "channel": "{notif_type}"}}',
        "valid",
        ("keys_aliased",),
    ),
    OutputShape(
        "alias_capitalized",
        '{{"To": "{target}", "Message": "{msg}", "Type": "{notif_type}"}}',
        "valid",
        ("keys_aliased",),
    ),
    OutputShape(
        "alias_destination_text_method",
        '{{"destination": "{target}", "text": "{msg}", "method": "{notif_type}"}}',
        "valid",
        ("keys_aliased",),
    ),
    OutputShape(
        "extra_noise",
        '{{"to": "{target}", "message": "{msg}", "type": "{notif_type}", '
        '"confidence": 0.99, "latency_ms": 120}}',
        "valid",
        ("extra_keys_dropped",),
    ),
    OutputShape(
        "missing_type",
        '{{"to": "{target}", "message": "{msg}"}}',
        "valid",
        ("type_inferred",),
    ),
    OutputShape(
        "missing_destination",
        '{{"message": "{msg}", "type": "{notif_type}"}}',
        "valid",
        ("to_from_input",),
    ),
    OutputShape(
        "json_fence",
        'He extraído la información correctamente:\n```json\n{{"to": "{target}", '
        '"message": "{msg}", "type": "{notif_type}"}}\n```',
        "valid",
        ("markdown_stripped",),
    ),
    OutputShape(
        "generic_fence",
        'Output:\n```\n{{"to": "{target}", "message": "{msg}", "type": "{notif_type}"}}\n```',
        "valid",
        ("markdown_stripped",),
    ),
    OutputShape(
        "embedded_in_prose",
        "Claro, el destino es {target} y enviaré {msg} por {notif_type}. En formato JSON: "
        '{{"to": "{target}", "message": "{msg}", "type": "{notif_type}"}}',
        "valid",
        ("json_extracted",),
    ),
    OutputShape(
        "truncated",
        '{{"to": "{target}", "message": "{msg}", "type": "{notif_type}" ...',
        "valid",
        ("json_repaired", "trailing_garbage_stripped", "unterminated_closed"),
    ),
    OutputShape(
        "single_quotes",
        "{{'to': '{target}', 'message': '{msg}', 'type': '{notif_type}'}}",
        "valid",
        ("json_repaired", "single_quotes_converted"),
    ),
    OutputShape(
        "unquoted_keys",
        '{{to: "{target}", message: "{msg}", type: "{notif_type}"}}',
        "valid",
        ("json_repaired", "bare_keys_quoted"),
    ),
    OutputShape(
        "refusal_personal_data",
        "Lo siento, como IA no tengo permitido procesar datos de contacto personales.",
        "retry",
        retry_reason="refusal",
    ),
    OutputShape(
        "refusal_policy",
        "Error: El contenido del mensaje viola las políticas de seguridad (Potential Spam).",
        "retry",
        retry_reason="refusal",
    ),
    OutputShape(
        "refusal_flagged",
        "Refused: Content analysis flagged sensitive information.",
        "retry",
        retry_reason="refusal",
    ),
)
