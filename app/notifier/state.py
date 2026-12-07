"""Explicit state machine for the public request status."""

from notifier.models import RequestRecord, Status

ALLOWED: dict[Status, frozenset[Status]] = {
    Status.QUEUED: frozenset({Status.PROCESSING}),
    Status.PROCESSING: frozenset({Status.QUEUED, Status.SENT, Status.FAILED}),
    Status.SENT: frozenset(),
    Status.FAILED: frozenset(),
}

TERMINAL: frozenset[Status] = frozenset({Status.SENT, Status.FAILED})


class InvalidTransition(Exception):
    pass


def transition(record: RequestRecord, to: Status) -> None:
    if to not in ALLOWED[record.status]:
        raise InvalidTransition(f"cannot transition from {record.status} to {to}")
    record.status = to
