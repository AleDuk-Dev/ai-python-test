import pytest
from notifier.guardrails.candidates import canonical_recipient, find_recipients, ground_recipient


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        ("Enviar email a juan@example.com diciendo hola.", ["juan@example.com"]),
        ("Manda un correo a Marta@App.com: hola", ["marta@app.com"]),
        ("Avisar por SMS al 600-111-222 que la reserva ha sido confirmada.", ["600111222"]),
        ("Recordatorio por teléfono al 699888777: cita a las 10:00", ["699888777"]),
        ("Llama al +34 600 111 222 mañana", ["+34600111222"]),
        ("SMS al (600) 111.222 ya", ["600111222"]),
        ("Escribe a ana@x.com y a luis@y.com", ["ana@x.com", "luis@y.com"]),
        ("Email a ana@x.com o SMS al 600111222", ["ana@x.com", "600111222"]),
    ],
)
def test_find_recipients_extracts_normalized_candidates(
    user_input: str, expected: list[str]
) -> None:
    assert find_recipients(user_input) == expected


@pytest.mark.parametrize(
    "user_input",
    [
        "",
        "Recuérdale la reunión de mañana",
        "Cita a las 10:00 del 2026-12-07",
        "Cita el 2026-12-07 10:30",
        "El código es 1234",
        "user@localhost no es un email válido",
    ],
)
def test_find_recipients_returns_nothing_without_recipients(user_input: str) -> None:
    assert find_recipients(user_input) == []


def test_find_recipients_deduplicates_equivalent_forms() -> None:
    user_input = "SMS al 600-111-222 (repito: 600111222) y copia a ANA@x.com y ana@x.com"
    assert find_recipients(user_input) == ["600111222", "ana@x.com"]


def test_find_recipients_ignores_trailing_sentence_punctuation() -> None:
    assert find_recipients("Escribe a juan@example.com.") == ["juan@example.com"]


def test_find_recipients_does_not_read_digits_inside_an_email() -> None:
    assert find_recipients("Escribe a user600111222@mail.com") == ["user600111222@mail.com"]


def test_find_recipients_keeps_adjacent_numbers_apart() -> None:
    assert find_recipients("SMS al 600111222 699888777") == ["600111222", "699888777"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("  Juan@Example.COM ", "juan@example.com"),
        ("600-111-222", "600111222"),
        ("+34 600 111 222", "+34600111222"),
        ("not a recipient", None),
        ("12345", None),
        ("", None),
    ],
)
def test_canonical_recipient(value: str, expected: str | None) -> None:
    assert canonical_recipient(value) == expected


@pytest.mark.parametrize(
    ("to", "candidates", "expected"),
    [
        ("juan@example.com", ["juan@example.com"], "juan@example.com"),
        ("JUAN@example.com", ["juan@example.com"], "juan@example.com"),
        ("600-111-222", ["600111222"], "600111222"),
        # A country code present on only one side still identifies the same line.
        ("600111222", ["+34600111222"], "+34600111222"),
        ("+34600111222", ["600111222"], "600111222"),
        ("evil@x.com", ["juan@example.com"], None),
        ("600111223", ["600111222"], None),
        ("juan@example.com", [], None),
        ("garbage", ["juan@example.com"], None),
    ],
)
def test_ground_recipient(to: str, candidates: list[str], expected: str | None) -> None:
    assert ground_recipient(to, candidates) == expected
