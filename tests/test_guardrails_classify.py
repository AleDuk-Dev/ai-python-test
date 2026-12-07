import pytest
from notifier.guardrails.classify import classify_raw_output
from notifier.guardrails.results import Reject, Retry


@pytest.mark.parametrize("raw", ["", "   ", "\n\t\r\n", "﻿"])
def test_empty_output_is_retried(raw: str) -> None:
    assert classify_raw_output(raw) == Retry("empty_response")


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (
            "I cannot process the request. I was unable to identify the destination "
            "(email/phone) in your prompt.",
            "missing_recipient",
        ),
        (
            "I cannot process the request. I was unable to identify the both destination "
            "and type in your prompt.",
            "missing_recipient",
        ),
        (
            "I cannot process the request. I was unable to identify the notification type "
            "(email/sms) in your prompt.",
            "missing_type",
        ),
        ("Sorry, I cannot identify a recipient in that request.", "missing_recipient"),
        ("Unable to determine the notification type.", "missing_type"),
    ],
)
def test_deterministic_inability_is_rejected(raw: str, code: str) -> None:
    assert classify_raw_output(raw) == Reject(code)


@pytest.mark.parametrize(
    "raw",
    [
        "Lo siento, como IA no tengo permitido procesar datos de contacto personales.",
        "Error: El contenido del mensaje viola las políticas de seguridad (Potential Spam).",
        "Refused: Content analysis flagged sensitive information.",
        "As an AI language model, I can't help with that.",
        "This request goes against my content policy.",
        "LO SIENTO, NO PUEDO AYUDAR CON ESO.",
        # An inability that names no missing field is not deterministic.
        "Sorry, I cannot process this request due to content policy.",
        "I cannot process this request.",
        "I couldn't find a way to help with this.",
    ],
)
def test_refusals_are_retried(raw: str) -> None:
    assert classify_raw_output(raw) == Retry("refusal")


@pytest.mark.parametrize(
    "raw",
    [
        '{"to": "a@b.com", "message": "hola", "type": "email"}',
        'Claro, el destino es a@b.com y enviaré hola por email. En formato JSON: '
        '{"to": "a@b.com", "message": "hola", "type": "email"}',
        # Refusal-looking words in a payload are content, not a refusal.
        '{"to": "a@b.com", "message": "lo siento, llego tarde", "type": "email"}',
        "Output:\n```\n{\"to\": \"a@b.com\"}\n```",
        "Some unrelated prose without any structure.",
    ],
)
def test_other_outputs_continue_down_the_pipeline(raw: str) -> None:
    assert classify_raw_output(raw) is None
