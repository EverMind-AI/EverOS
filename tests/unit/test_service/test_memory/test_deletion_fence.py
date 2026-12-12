"""A delete waits for an in-flight extraction before it removes memories."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from everos.config import Settings
from everos.core.errors import SessionBusyError
from everos.infra.persistence.factories import build_stores
from everos.memory.ports import Scope
from everos.service.memory._extraction import ExtractionSupervisor
from tests.fakes import make_memory_service
from tests.fakes.storage import Storage


class _Eraser:
    async def erase(self, scope: Scope, removed: object) -> None:
        return None

    async def erase_owner(self, scope: Scope, kinds: object) -> None:
        return None


async def test_delete_fence_excludes_preparation_in_both_directions() -> None:
    supervisor = ExtractionSupervisor()
    async with supervisor.prepare():
        with pytest.raises(SessionBusyError), supervisor.fence_delete():
            pytest.fail("delete entered while a cut was preparing")

    entered = asyncio.Event()

    async def prepare() -> None:
        async with supervisor.prepare():
            entered.set()

    with supervisor.fence_delete():
        preparing = asyncio.create_task(prepare())
        await asyncio.sleep(0)
        assert not entered.is_set()
    await preparing
    assert entered.is_set()


@pytest.fixture
async def stores(storage: Storage):
    await storage.create_schema()
    return build_stores(storage.root, storage.sqlite)


async def test_delete_waits_for_an_in_flight_extraction(stores) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def extraction() -> None:
        started.set()
        await release.wait()

    service = make_memory_service(stores=stores, index_eraser=_Eraser())
    task = service._extractions.supervise(  # type: ignore[attr-defined]
        extraction(), session_id="s1", memcell_ids=["mc1"]
    )
    try:
        await started.wait()
        deleting = asyncio.create_task(
            service.delete(
                app_id="a",
                project_id="p",
                user_id="u1",
                agent_id=None,
                session_id=None,
            )
        )
        await asyncio.sleep(0.05)
        assert not deleting.done()

        release.set()
        await deleting
        assert task.done()
    finally:
        release.set()
        await service.aclose()


async def test_delete_refuses_when_the_extraction_outlives_the_budget(
    stores, tmp_path: Path
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def extraction() -> None:
        started.set()
        await release.wait()

    settings = Settings()
    settings.memorize.delete_wait_seconds = 0.01
    service = make_memory_service(
        stores=stores, index_eraser=_Eraser(), settings=settings
    )
    task = service._extractions.supervise(  # type: ignore[attr-defined]
        extraction(), session_id="s1", memcell_ids=["mc1"]
    )
    try:
        await started.wait()
        with pytest.raises(SessionBusyError):
            await service.delete(
                app_id="a",
                project_id="p",
                user_id="u1",
                agent_id=None,
                session_id=None,
            )
    finally:
        release.set()
        await task
        await service.aclose()
