import json
import logging
from collections.abc import Iterator
from typing import Any

import pytest
from notifier.logging import JsonFormatter, configure_logging, request_id_var


def make_record(
    msg: str = "hello %s", args: tuple[Any, ...] = ("world",), **extra: Any
) -> logging.LogRecord:
    record = logging.LogRecord("notifier.test", logging.INFO, __file__, 1, msg, args, None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


@pytest.fixture
def restore_root() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        yield
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)


def test_formatter_outputs_json_with_standard_fields() -> None:
    line = JsonFormatter().format(make_record())

    data = json.loads(line)
    assert data["level"] == "INFO"
    assert data["logger"] == "notifier.test"
    assert data["msg"] == "hello world"
    assert data["ts"].endswith("Z")


def test_formatter_includes_extra_fields() -> None:
    record = make_record(
        request_id="abc", stage="sending", outcome="sent", attempt=2, repairs=["x"]
    )

    data = json.loads(JsonFormatter().format(record))

    assert data["request_id"] == "abc"
    assert data["stage"] == "sending"
    assert data["outcome"] == "sent"
    assert data["attempt"] == 2
    assert data["repairs"] == ["x"]
    assert "args" not in data and "msecs" not in data


def test_formatter_renders_non_json_values_as_strings() -> None:
    data = json.loads(JsonFormatter().format(make_record(obj=object())))

    assert isinstance(data["obj"], str)


def test_formatter_renders_exception() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        record = logging.LogRecord(
            "notifier.test",
            logging.ERROR,
            __file__,
            1,
            "failed",
            (),
            exc_info=__import__("sys").exc_info(),
        )

    data = json.loads(JsonFormatter().format(record))

    assert "RuntimeError: boom" in data["exc_info"]


def test_formatter_adds_request_id_from_context() -> None:
    token = request_id_var.set("ctx-id")
    try:
        data = json.loads(JsonFormatter().format(make_record()))
    finally:
        request_id_var.reset(token)

    assert data["request_id"] == "ctx-id"


def test_explicit_request_id_wins_over_context() -> None:
    token = request_id_var.set("ctx-id")
    try:
        data = json.loads(JsonFormatter().format(make_record(request_id="explicit")))
    finally:
        request_id_var.reset(token)

    assert data["request_id"] == "explicit"


def test_no_request_id_without_context() -> None:
    data = json.loads(JsonFormatter().format(make_record()))

    assert "request_id" not in data


@pytest.mark.usefixtures("restore_root")
def test_configure_logging_is_idempotent() -> None:
    configure_logging("DEBUG")
    configure_logging("INFO")

    root = logging.getLogger()
    json_handlers = [h for h in root.handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(json_handlers) == 1
    assert root.level == logging.INFO


@pytest.mark.usefixtures("restore_root")
def test_configure_logging_routes_uvicorn_loggers_through_root() -> None:
    uvicorn_error = logging.getLogger("uvicorn.error")
    uvicorn_error.addHandler(logging.StreamHandler())

    configure_logging("INFO")

    assert uvicorn_error.handlers == []
    assert uvicorn_error.propagate is True


@pytest.mark.usefixtures("restore_root")
def test_configure_logging_quiets_per_request_http_client_logs() -> None:
    configure_logging("DEBUG")

    assert logging.getLogger("httpx").getEffectiveLevel() == logging.WARNING
