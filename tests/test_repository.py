from notifier.models import RequestRecord, Status
from notifier.repository import InMemoryRepository, RequestRepository


async def test_add_then_get_returns_the_same_live_object() -> None:
    repo = InMemoryRepository()
    r = RequestRecord.new("hola")

    await repo.add(r)

    assert await repo.get(r.id) is r


async def test_get_unknown_id_returns_none() -> None:
    repo = InMemoryRepository()

    assert await repo.get("missing") is None


async def test_mutations_on_fetched_record_are_visible_without_save() -> None:
    repo = InMemoryRepository()
    r = RequestRecord.new("hola")
    await repo.add(r)

    fetched = await repo.get(r.id)
    assert fetched is not None
    fetched.enqueued = True

    again = await repo.get(r.id)
    assert again is not None
    assert again.enqueued is True


async def test_save_persists_changes() -> None:
    repo = InMemoryRepository()
    r = RequestRecord.new("hola")
    await repo.add(r)

    r.status = Status.PROCESSING
    r.extraction_attempts = 2
    await repo.save(r)

    stored = await repo.get(r.id)
    assert stored is not None
    assert stored.status is Status.PROCESSING
    assert stored.extraction_attempts == 2


def test_in_memory_repository_satisfies_protocol() -> None:
    repo: RequestRepository = InMemoryRepository()

    assert repo is not None
