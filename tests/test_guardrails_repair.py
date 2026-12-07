import pytest
from notifier.guardrails.repair import ParsedObject, parse_json_object, parse_object

EXPECTED = {"to": "a@b.com", "message": "hola", "type": "email"}


def test_valid_json_needs_no_repair() -> None:
    assert parse_json_object('{"to": "a@b.com", "message": "hola", "type": "email"}') == (
        ParsedObject(EXPECTED, ())
    )


@pytest.mark.parametrize(
    ("text", "repair"),
    [
        ('{"to": "a@b.com", "message": "hola", "type": "email" ...', "trailing_garbage_stripped"),
        ('{"to": "a@b.com", "message": "hola", "type": "email"…', "trailing_garbage_stripped"),
        ('{"to": "a@b.com", "message": "hola", "type": "email"', "unterminated_closed"),
        ('{"to": "a@b.com", "message": "hola", "type": "email', "unterminated_closed"),
        ("{'to': 'a@b.com', 'message': 'hola', 'type': 'email'}", "single_quotes_converted"),
        ('{to: "a@b.com", message: "hola", type: "email"}', "bare_keys_quoted"),
        ('{"to": "a@b.com", "message": "hola", "type": "email",}', "trailing_commas_removed"),
        ("{“to”: “a@b.com”, “message”: “hola”, “type”: “email”}", "smart_quotes_normalized"),
    ],
)
def test_each_repair_recovers_its_defect(text: str, repair: str) -> None:
    parsed = parse_json_object(text)
    assert parsed is not None
    assert parsed.data == EXPECTED
    assert repair in parsed.repairs


@pytest.mark.parametrize(
    "text",
    [
        # Several defects at once: repairs are cumulative.
        "{to: 'a@b.com', message: 'hola', type: 'email',",
        "{'to': 'a@b.com', 'message': 'hola', 'type': 'email' ...",
        '{to: "a@b.com", message: "hola", type: "email" ...',
        '{"to": "a@b.com", "message": "hola", "type": "email", "extra": ',
        '{"to": "a@b.com", "message": "hola", "type": "email", "extra"',
    ],
)
def test_repairs_compose(text: str) -> None:
    assert parse_object(text) == EXPECTED


def test_single_quoted_strings_may_contain_double_quotes_and_escaped_apostrophes() -> None:
    text = "{'to': 'a@b.com', 'message': 'dijo \"hola\" y it\\'s ok', 'type': 'email'}"
    assert parse_object(text) == {
        "to": "a@b.com",
        "message": 'dijo "hola" y it\'s ok',
        "type": "email",
    }


def test_repairs_do_not_touch_string_contents() -> None:
    text = '{"to": "a@b.com", "message": "x, y: z, }", "type": "email",}'
    assert parse_object(text) == {"to": "a@b.com", "message": "x, y: z, }", "type": "email"}


def test_raw_control_characters_inside_strings_are_accepted() -> None:
    text = '{"message": "linea 1\nlinea 2\r\n"}'
    assert parse_object(text) == {"message": "linea 1\nlinea 2\r\n"}


def test_python_literals_fall_back_to_literal_eval() -> None:
    parsed = parse_json_object("{'to': 'a@b.com', 'message': None, 'urgent': True}")
    assert parsed is not None
    assert parsed.data == {"to": "a@b.com", "message": None, "urgent": True}
    assert "literal_eval" in parsed.repairs


@pytest.mark.parametrize(
    "text",
    [
        "",
        "}",
        "no json at all",
        "[1, 2, 3]",
        '"just a string"',
        "{nota}",
        "{'a': __import__('os')}",
        "{" * 5000,
        "{1: 2, 3}",
    ],
)
def test_unrecoverable_input_returns_none(text: str) -> None:
    assert parse_object(text) is None


def test_non_string_keys_are_stringified() -> None:
    assert parse_object("{1: 'a'}") == {"1": "a"}


def test_a_lone_opening_brace_closes_into_an_empty_object() -> None:
    assert parse_object("{") == {}
