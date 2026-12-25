"""Built-in MCP deletion must not succeed ahead of an older write."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from everos.config import load_settings
from everos.core.locks import LOCKS, session_key
from everos.entrypoints.api.app import create_app
from everos.memory.ports import SessionKey
from everos.service import MemoryService, build_application
from tests.fakes import make_providers, memorize_llm
from tests.fakes.storage import Storage

type Server = tuple[AsyncClient, MemoryService]
_SESSION = SessionKey("default", "default", "shared")


@pytest.fixture
async def server(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Server]:
    await storage.create_schema()
    application = build_application(
        load_settings(), providers=make_providers(llm=memorize_llm())
    )
    # No lifespan: drain the real inbox by hand to control the interleaving.
    monkeypatch.setattr(application.memory._memorizer._bus, "publish", AsyncMock())
    try:
        app = create_app(application=application)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, application.memory
    finally:
        await application.aclose()


async def _delete(client: AsyncClient, **scope: str) -> dict[str, Any]:
    response = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "delete_session",
                "arguments": {"user_id": "ivy", "session_id": "shared", **scope},
            },
        },
    )
    assert response.status_code == 200
    return response.json()["result"]


async def _buffer(client: AsyncClient, sender: str, *, queued: bool = False) -> None:
    response = await client.post(
        "/api/v2/memory/add",
        json={
            "session_id": "shared",
            "async_mode": queued,
            "defer_extraction": True,
            "messages": [
                {
                    "role": "user",
                    "sender_id": sender,
                    "timestamp": 1700000000000,
                    "content": "notes from " + sender,
                }
            ],
        },
    )
    assert response.status_code == (202 if queued else 200), response.text


async def test_queued_add_blocks_only_its_session(server: Server) -> None:
    client, memory = server
    await _buffer(client, "ivy", queued=True)
    busy = await _delete(client)
    assert busy.get("isError"), busy
    assert "SESSION_BUSY" in busy["content"][0]["text"]
    assert not (await _delete(client, app_id="other")).get("isError")
    assert not (await _delete(client, project_id="other")).get("isError")
    assert not (await _delete(client, session_id="other")).get("isError")
    assert await memory._queue.drain_once() == 1
    assert (await memory._stores.session_buffer.list(_SESSION))[0].sender_id == "ivy"


async def test_buffer_needs_explicit_flush_only_for_selected_user(
    server: Server,
) -> None:
    client, memory = server
    await _buffer(client, "ivy")
    busy = await _delete(client)
    assert busy.get("isError"), busy
    message = busy["content"][0]["text"]
    assert "nothing was deleted" in message
    assert "SESSION_BUSY" not in message
    assert "/api/v2/memory/flush" in message
    assert (await memory._stores.session_buffer.list(_SESSION))[0].sender_id == "ivy"

    flushed = await client.post("/api/v2/memory/flush", json={"session_id": "shared"})
    assert flushed.status_code == 200, flushed.text
    await _buffer(client, "jo")
    retry = await _delete(client)
    assert not retry.get("isError")
    assert "Deleted 1 " in retry["content"][0]["text"]
    assert [
        m.sender_id for m in await memory._stores.session_buffer.list(_SESSION)
    ] == ["jo"]


async def test_delete_rechecks_admissions_after_waiting(server: Server) -> None:
    client, _ = server
    key = session_key("default", "default", "shared")
    waiting = asyncio.Event()
    async with LOCKS.hold("session", key):
        LOCKS.set_acquire_hook(
            lambda _, wanted, __: waiting.set() if wanted == ("session", key) else None
        )
        try:
            deletion = asyncio.create_task(_delete(client))
            deletion.add_done_callback(lambda _: waiting.set())
            await asyncio.wait_for(waiting.wait(), 5)
            await _buffer(client, "ivy", queued=True)
        finally:
            LOCKS.set_acquire_hook(None)
    busy = await deletion
    assert busy.get("isError"), busy


async def test_inline_extraction_blocks_delete_until_done(
    server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, memory = server
    await _buffer(client, "ivy")
    extracting = asyncio.Event()
    release = asyncio.Event()
    extract = memory._memorizer._extract

    async def paused(*args: Any, **kwargs: Any) -> Any:
        extracting.set()
        await release.wait()
        return await extract(*args, **kwargs)

    monkeypatch.setattr(memory._memorizer, "_extract", paused)
    flush = asyncio.create_task(
        client.post("/api/v2/memory/flush", json={"session_id": "shared"})
    )
    try:
        await asyncio.wait_for(extracting.wait(), 5)
        busy = await _delete(client)
    finally:
        release.set()
        assert (await flush).status_code == 200
    assert busy.get("isError"), busy
    assert "Deleted 1 " in (await _delete(client))["content"][0]["text"]


async def test_disconnect_does_not_let_new_admission_cross_delete(
    server: Server, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client, memory = server
    deleting = asyncio.Event()
    release = asyncio.Event()
    attempted = asyncio.Event()
    remove = memory._deleter._delete_owner_input_log

    async def paused(*args: Any, **kwargs: Any) -> Any:
        deleting.set()
        await release.wait()
        return await remove(*args, **kwargs)

    monkeypatch.setattr(memory._deleter, "_delete_owner_input_log", paused)
    deletion = asyncio.create_task(_delete(client))
    try:
        await asyncio.wait_for(deleting.wait(), 5)
        deletion.cancel()
        with pytest.raises(asyncio.CancelledError):
            await deletion
        LOCKS.set_acquire_hook(
            lambda _, wanted, __: (
                attempted.set() if wanted[0] == "session-inbox" else None
            )
        )
        new = asyncio.create_task(_buffer(client, "ivy", queued=True))
        new.add_done_callback(lambda _: attempted.set())
        await asyncio.wait_for(attempted.wait(), 5)
        assert not new.done()
    finally:
        LOCKS.set_acquire_hook(None)
        release.set()
    await asyncio.wait_for(new, 5)
    assert await memory._queue.drain_once() == 1
    assert (await memory._stores.session_buffer.list(_SESSION))[0].sender_id == "ivy"
    assert _logged_message(tmp_path) == "notes from ivy"


def _logged_message(root: Path) -> str:
    (log,) = root.rglob(".input_log/*.jsonl")
    return json.loads(log.read_text())["messages"][0]["content"]


async def test_delete_during_inline_admission(
    server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, memory = server
    logged = asyncio.Event()
    release = asyncio.Event()
    backlog = memory._has_backlog

    async def paused(payload: dict[str, Any]) -> bool:
        logged.set()
        await release.wait()
        return await backlog(payload)

    monkeypatch.setattr(memory, "_has_backlog", paused)
    add = asyncio.create_task(_buffer(client, "ivy"))
    try:
        await asyncio.wait_for(logged.wait(), 5)
        busy = await _delete(client)
        assert not (await _delete(client, project_id="other")).get("isError")
    finally:
        release.set()
        await add
    assert busy.get("isError"), busy
    assert "SESSION_BUSY" in busy["content"][0]["text"]
