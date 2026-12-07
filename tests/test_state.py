import pytest
from notifier.models import RequestRecord, Status
from notifier.state import TERMINAL, InvalidTransition, transition


def _make(status: Status) -> RequestRecord:
    r = RequestRecord.new("Manda un mail a feda@test.com diciendo hola")
    r.status = status
    return r


@pytest.mark.parametrize(
    ("start", "to"),
    [
        (Status.QUEUED, Status.PROCESSING),
        (Status.PROCESSING, Status.QUEUED),
        (Status.PROCESSING, Status.SENT),
        (Status.PROCESSING, Status.FAILED),
    ],
)
def test_valid_transitions(start: Status, to: Status) -> None:
    r = _make(start)
    transition(r, to)
    assert r.status == to


@pytest.mark.parametrize(
    ("start", "to"),
    [
        (Status.QUEUED, Status.QUEUED),
        (Status.QUEUED, Status.SENT),
        (Status.QUEUED, Status.FAILED),
        (Status.PROCESSING, Status.PROCESSING),
        (Status.SENT, Status.QUEUED),
        (Status.SENT, Status.PROCESSING),
        (Status.SENT, Status.FAILED),
        (Status.FAILED, Status.QUEUED),
        (Status.FAILED, Status.PROCESSING),
        (Status.FAILED, Status.SENT),
    ],
)
def test_invalid_transitions_raise_and_leave_status_unchanged(start: Status, to: Status) -> None:
    r = _make(start)
    with pytest.raises(InvalidTransition):
        transition(r, to)
    assert r.status == start


def test_terminal_states() -> None:
    assert frozenset({Status.SENT, Status.FAILED}) == TERMINAL
