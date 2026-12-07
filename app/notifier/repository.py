"""Request storage behind a Protocol, with an in-memory implementation."""

from typing import Protocol

from notifier.models import RequestRecord


class RequestRepository(Protocol):
    async def add(self, record: RequestRecord) -> None: ...

    async def get(self, id: str) -> RequestRecord | None: ...

    async def save(self, record: RequestRecord) -> None: ...


class InMemoryRepository:
    """Stores records in a dict and returns the shared live object.

    Returning the same instance lets callers do a check-and-set on a record without an
    intervening ``await``, which is atomic on a single event loop.
    """

    def __init__(self) -> None:
        self._items: dict[str, RequestRecord] = {}

    async def add(self, record: RequestRecord) -> None:
        self._items[record.id] = record

    async def get(self, id: str) -> RequestRecord | None:
        return self._items.get(id)

    async def save(self, record: RequestRecord) -> None:
        self._items[record.id] = record
