import asyncio

from notifier.models import RequestRecord, Status
from notifier.repository import RequestRepository


async def wait_for_status(
    repo: RequestRepository, id: str, status: Status, timeout: float = 2.0
) -> RequestRecord:
    """Poll the repository until request `id` reaches `status`."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last_seen: Status | None = None
    while True:
        record = await repo.get(id)
        if record is not None:
            last_seen = record.status
            if record.status == status:
                return record
        if loop.time() >= deadline:
            raise AssertionError(
                f"request {id} did not reach {status} within {timeout}s (last seen: {last_seen})"
            )
        await asyncio.sleep(0.01)
