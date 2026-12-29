"""A cancelled /memory/delete still finishes its input-log cleanup."""

from __future__ import annotations

import asyncio

import pytest

from everos.config import InputLogSettings
from everos.infra.persistence.factories import build_stores
from everos.service.memory import InputLogWriter
from tests.fakes import make_memory_service
from tests.fakes.storage import Storage


async def test_cancelled_delete_still_cleans_the_session_log(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    await storage.create_schema()
    root = storage.root.root
    input_log = InputLogWriter(root=root, settings=InputLogSettings(enabled=True))
    await input_log.log_add(
        {"app_id": "a", "project_id": "p", "session_id": "s1"}, request_id="r1"
    )
    (log,) = (root / "a" / "p" / ".input_log").glob("*.jsonl")
    started = asyncio.Event()
    release = asyncio.Event()
    delete_session = input_log.delete_session

    async def pause_cleanup(**scope: str) -> None:
        started.set()
        await release.wait()
        await delete_session(**scope)

    monkeypatch.setattr(input_log, "delete_session", pause_cleanup)
    service = make_memory_service(
        stores=build_stores(storage.root, storage.sqlite), input_log=input_log
    )
    task = asyncio.create_task(
        service.delete(
            app_id="a",
            project_id="p",
            user_id=None,
            agent_id=None,
            session_id="s1",
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        await service.aclose()

    assert not log.exists()
