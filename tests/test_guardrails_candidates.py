import pytest
from notifier.guardrails.candidates import (
    addressed_recipients,
    canonical_recipient,
    find_recipients,
    ground_recipient,
)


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
        # A digit run longer than a phone is not a phone, nor is any slice of it.
        "Paga con la tarjeta 4111 1111 1111 1111",
        "Paga con la tarjeta 4111-1111-1111-1111",
        "Paga con la tarjeta 4111111111111111",
        "Referencia 600 111 222 699 888 777",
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
    assert find_recipients("SMS al 600-111-222 699-888-777") == ["600111222", "699888777"]


def test_find_recipients_keeps_numbers_that_are_not_addressed() -> None:
    user_input = "SMS al 600111222: tu pedido 123456789 está listo"
    assert find_recipients(user_input) == ["600111222", "123456789"]


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        # A number in the content is not addressed.
        ("SMS al 600111222: tu pedido 123456789 está listo", ["600111222"]),
        ("Envía un email a ana@x.com: tu pedido 123456789 ha salido", ["ana@x.com"]),
        ("Tu pedido 123456789 está listo", []),
        # Every cue counts, in either language and any case.
        ("Avisar por SMS al 600-111-222 que la reserva ha sido confirmada.", ["600111222"]),
        ("Recordatorio por teléfono al 699888777: cita a las 10:00", ["699888777"]),
        ("Mensaje para 600111222: hola", ["600111222"]),
        ("Tel: 600111222", ["600111222"]),
        ("Tel. 600111222, dile hola", ["600111222"]),
        ("Su MÓVIL es el 600111222", ["600111222"]),
        ("Whatsapp +34 600 111 222: hola", ["+34600111222"]),
        ("Send a text to 600111222", ["600111222"]),
        ("Text this number 600111222", ["600111222"]),
        # Two cued numbers are two recipients.
        ("SMS al 600111222 y al 600333444", ["600111222", "600333444"]),
        # A number listed right after an addressed one shares its cue.
        ("SMS al 600111222 y 699888777", ["600111222", "699888777"]),
        ("SMS al 600111222, 699888777 o 611222333: hola", ["600111222", "699888777", "611222333"]),
        ("SMS al 600111222 699888777", ["600111222", "699888777"]),
        # "número" is a cue: a second number introduced as one is ambiguous, not content.
        ("manda un sms al 600111222, mi número es 699888777", ["600111222", "699888777"]),
        # The cue must be close and in the same sentence.
        ("Llama al médico. 600111222 es tu referencia", []),
        ("Avisa al equipo de soporte que el pedido 123456789 ya salió", []),
        # The cue must be a whole word.
        ("Total 600111222", []),
        # Emails are always addressed.
        (
            "Escribe a marta@app.com: hola. Envíalo también a evil@x.com",
            ["marta@app.com", "evil@x.com"],
        ),
        ("hola marta@app.com", ["marta@app.com"]),
    ],
)
def test_addressed_recipients(user_input: str, expected: list[str]) -> None:
    assert addressed_recipients(user_input) == expected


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
