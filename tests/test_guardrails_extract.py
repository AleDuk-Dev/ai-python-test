import pytest
from notifier.guardrails.extract import extract_json_object, iter_json_objects, strip_code_fences

OBJ = '{"to": "a@b.com", "message": "hola", "type": "email"}'


@pytest.mark.parametrize(
    "raw",
    [
        f"He extraído la información correctamente:\n```json\n{OBJ}\n```",
        f"Output:\n```\n{OBJ}\n```",
        f"```JSON\n{OBJ}\n```",
        f"```json\r\n{OBJ}\r\n```\r\n",
        f"```json {OBJ} ```",
        f"Aquí va:\n```json\n{OBJ}",  # fence never closed
        f"```text\nnotas\n```\n```json\n{OBJ}\n```",  # first fence without an object
    ],
)
def test_strip_code_fences_keeps_the_fenced_object(raw: str) -> None:
    assert strip_code_fences(raw).strip() == OBJ


def test_strip_code_fences_leaves_unfenced_text_untouched() -> None:
    raw = f"Claro. En formato JSON: {OBJ}"
    assert strip_code_fences(raw) == raw


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (OBJ, OBJ),
        (f"Claro, el destino es a@b.com. En formato JSON: {OBJ} ¡Listo!", OBJ),
        ('{"message": "usa {llaves} y }"}', '{"message": "usa {llaves} y }"}'),
        ('{"message": "dijo \\"}\\" y se fue"} tail', '{"message": "dijo \\"}\\" y se fue"}'),
        ("{'message': 'a } b'} tail", "{'message': 'a } b'}"),
        ('{"a": {"b": {"c": 1}}} x', '{"a": {"b": {"c": 1}}}'),
        (f"{OBJ}\n{OBJ}", OBJ),
        # Truncated output: everything from the opening brace to the end.
        ('{"to": "a@b.com", "type": "email" ...', '{"to": "a@b.com", "type": "email" ...'),
        ('{"to": "a@b.com", "message": "sin cerrar', '{"to": "a@b.com", "message": "sin cerrar'),
    ],
)
def test_extract_json_object_returns_the_first_balanced_object(text: str, expected: str) -> None:
    assert extract_json_object(text) == expected


@pytest.mark.parametrize("text", ["", "sin llaves", "solo } de cierre", "[1, 2, 3]"])
def test_extract_json_object_without_an_object(text: str) -> None:
    assert extract_json_object(text) is None


def test_iter_json_objects_yields_every_top_level_object_in_order() -> None:
    text = 'nota {no es json} y luego {"to": "a@b.com"} y {"x": 1'
    assert list(iter_json_objects(text)) == ["{no es json}", '{"to": "a@b.com"}', '{"x": 1']
