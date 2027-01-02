"""A delete waits for an in-flight extraction before it removes memories."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest

from everos.config import Settings
from everos.core.errors import SessionBusyError
from everos.infra.persistence.factories import build_stores
from everos.memory.ports import Scope
from everos.service.memory import DeleteResult, MemorizeResult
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
    space = ("a", "p")
    async with supervisor.prepare(space):
        with pytest.raises(SessionBusyError), supervisor.fence_delete(space):
            pytest.fail("delete entered while a cut was preparing")

    entered = asyncio.Event()

    async def prepare() -> None:
        async with supervisor.prepare(space):
            entered.set()

    with supervisor.fence_delete(space):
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
        extraction(), session_id="s1", memcell_ids=["mc1"], space=("a", "p")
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
        extraction(), session_id="s1", memcell_ids=["mc1"], space=("a", "p")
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


async def test_paused_cut_blocks_only_deletes_in_the_same_app_project(stores) -> None:
    """A paused add in app A must not make app B's delete return SESSION_BUSY."""
    started = asyncio.Event()
    release = asyncio.Event()
    service = make_memory_service(stores=stores, index_eraser=_Eraser())
    memorizer = service._memorizer

    async def cut(*_: object, **__: object) -> MemorizeResult:
        started.set()
        await release.wait()
        return MemorizeResult(message_count=1, status="accumulated")

    memorizer._cut = cut  # type: ignore[method-assign]
    add = asyncio.create_task(
        memorizer.run({"session_id": "s-a", "app_id": "a", "project_id": "p"})
    )
    try:
        await started.wait()

        with pytest.raises(SessionBusyError):
            await service.delete(
                app_id="a",
                project_id="p",
                user_id="u-a",
                agent_id=None,
                session_id=None,
            )

        unrelated = await asyncio.wait_for(
            service.delete(
                app_id="b",
                project_id="p",
                user_id="u-b",
                agent_id=None,
                session_id=None,
            ),
            timeout=1.0,
        )
        assert unrelated.count == 0
    finally:
        release.set()
        await add
        await service.aclose()


async def test_running_delete_blocks_only_cuts_in_the_same_app_project(stores) -> None:
    """A delete in app B must neither block app A's add nor let B's add in."""
    entered = asyncio.Event()
    release = asyncio.Event()
    service = make_memory_service(stores=stores, index_eraser=_Eraser())

    async def slow_delete(**_: object) -> DeleteResult:
        entered.set()
        await release.wait()
        return DeleteResult(filters=["user_id"], count=0)

    service._deleter.delete = slow_delete  # type: ignore[method-assign]

    async def cut(*_: object, **__: object) -> MemorizeResult:
        return MemorizeResult(message_count=1, status="accumulated")

    service._memorizer._cut = cut  # type: ignore[method-assign]
    deleting = asyncio.create_task(
        service.delete(
            app_id="b",
            project_id="p",
            user_id="u-b",
            agent_id=None,
            session_id=None,
        )
    )
    b_add: asyncio.Task[MemorizeResult] | None = None
    try:
        await entered.wait()

        result = await asyncio.wait_for(
            service._memorizer.run(
                {"session_id": "s-a", "app_id": "a", "project_id": "p"}
            ),
            timeout=1.0,
        )
        assert result.message_count == 1

        b_add = asyncio.create_task(
            service._memorizer.run(
                {"session_id": "s-b", "app_id": "b", "project_id": "p"}
            )
        )
        await asyncio.sleep(0.05)
        assert not b_add.done()

        release.set()
        await deleting
        await asyncio.wait_for(b_add, timeout=1.0)
    finally:
        release.set()
        await deleting
        if b_add is not None:
            b_add.cancel()
            with suppress(asyncio.CancelledError):
                await b_add
        await service.aclose()


async def test_delete_does_not_wait_for_an_unrelated_space_extraction(stores) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def extraction() -> None:
        started.set()
        await release.wait()

    service = make_memory_service(stores=stores, index_eraser=_Eraser())
    task = service._extractions.supervise(  # type: ignore[attr-defined]
        extraction(), session_id="s-a", memcell_ids=["mc-a"], space=("a", "p")
    )
    try:
        await started.wait()
        deleted = await asyncio.wait_for(
            service.delete(
                app_id="b",
                project_id="p",
                user_id="u-b",
                agent_id=None,
                session_id=None,
            ),
            timeout=1.0,
        )
        assert deleted.count == 0
        assert not task.done()
    finally:
        release.set()
        await task
        await service.aclose()
