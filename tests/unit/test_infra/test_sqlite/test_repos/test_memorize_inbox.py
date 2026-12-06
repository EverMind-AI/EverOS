"""Tests for :class:`MemorizeInboxRepo` — the async memorize queue table.

Pins the queue contract the worker relies on:

- **FIFO by id**: ``claim_next`` hands out the smallest-id ``queued`` row
  and flips it to ``processing`` so a second claim skips it.
- **Pending = queued + processing**: terminal rows never count toward the
  per-session / global caps.
- **Crash recovery**: ``requeue_processing`` returns stale ``processing``
  rows to ``queued`` at startup.
- **Nothing lives forever**: ``purge_expired`` deletes rows older than the
  retention window regardless of status, except rows still ``processing``.
- **Failed bodies are bounded**: ``trim_failed_payloads`` keeps the newest
  failed bodies within a byte budget and empties the older ones.
- **request_id is unique**: one HTTP request maps to at most one row.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select
from sqlmodel import SQLModel

from everos.config import SqliteSettings
from everos.core.errors import StorageError
from everos.core.utils.datetime import get_utc_now
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.sqlite import create_session_factory, create_system_engine
from everos.infra.persistence.sqlite._repos.memorize_inbox import MemorizeInboxRepo
from everos.infra.persistence.sqlite._tables import MemorizeInbox


@pytest.fixture
async def repo(tmp_path: Path) -> AsyncIterator[MemorizeInboxRepo]:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    engine = create_system_engine(mr.system_db, SqliteSettings())
    factory = create_session_factory(engine)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield MemorizeInboxRepo(session_factory=factory)
    await engine.dispose()


_SEQ = iter(range(1, 10_000))


def _row(session_id: str = "s1", **overrides: object) -> MemorizeInbox:
    fields: dict[str, object] = {
        "request_id": f"req{next(_SEQ):028d}",
        "session_id": session_id,
        "payload_json": "{}",
        "message_count": 1,
    }
    fields.update(overrides)
    return MemorizeInbox(**fields)  # type: ignore[arg-type]


async def test_claim_next_returns_rows_in_insertion_order(
    repo: MemorizeInboxRepo,
) -> None:
    first = await repo.add(_row(session_id="a"))
    second = await repo.add(_row(session_id="b"))
    third = await repo.add(_row(session_id="a"))

    claimed = [await repo.claim_next() for _ in range(3)]

    assert [r.id for r in claimed if r is not None] == [first.id, second.id, third.id]
    assert await repo.claim_next() is None


async def test_claim_and_owner_removal_have_one_order(
    repo: MemorizeInboxRepo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await repo.add(_row(payload_json='{"messages":[{"sender_id":"owner"}]}'))
    selected = asyncio.Event()
    release = asyncio.Event()
    execute = AsyncSession.execute

    async def controlled_execute(self, statement, *args, **kwargs):
        if asyncio.current_task() is removal:
            result = await execute(self, statement, *args, **kwargs)
            if isinstance(statement, Select):
                selected.set()
                await release.wait()
            return result
        if str(statement) == "BEGIN IMMEDIATE":
            await execute(self, text("PRAGMA busy_timeout = 0"))
        return await execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "execute", controlled_execute)
    removal = asyncio.create_task(
        repo.remove_owner(app_id="default", project_id="default", owner_id="owner")
    )
    try:
        await asyncio.wait_for(selected.wait(), timeout=5)
        with pytest.raises(StorageError, match="database is busy"):
            await repo.claim_next()
    finally:
        release.set()
        blocked = await removal
    assert blocked == 0
    assert await repo.claim_next() is None


async def test_claim_next_flips_row_to_processing(repo: MemorizeInboxRepo) -> None:
    row = await repo.add(_row())

    claimed = await repo.claim_next()

    assert claimed is not None and claimed.id == row.id
    assert claimed.status == "processing"
    stored = await repo.get_by_id(row.id)
    assert stored is not None and stored.status == "processing"


async def test_count_pending_counts_queued_and_processing_only(
    repo: MemorizeInboxRepo,
) -> None:
    await repo.add(_row(session_id="s1"))
    await repo.add(_row(session_id="s1", status="processing"))
    await repo.add(_row(session_id="s1", status="success"))
    await repo.add(_row(session_id="s1", status="failed"))
    await repo.add(_row(session_id="other"))

    assert await repo.count_pending(session_id="s1") == 2
    assert await repo.count_pending() == 3


async def test_mark_updates_status_attempt_and_error(
    repo: MemorizeInboxRepo,
) -> None:
    row = await repo.add(_row())
    assert row.id is not None

    await repo.mark(row.id, status="failed", attempt=3, last_error="boom")

    stored = await repo.get_by_id(row.id)
    assert stored is not None
    assert (stored.status, stored.attempt, stored.last_error) == ("failed", 3, "boom")
    assert stored.payload_json == "{}"  # untouched unless asked

    await repo.mark(row.id, status="success", payload_json="")
    stored = await repo.get_by_id(row.id)
    assert stored is not None and stored.payload_json == ""


async def test_requeue_processing_returns_stale_rows_to_queued(
    repo: MemorizeInboxRepo,
) -> None:
    await repo.add(_row(status="processing"))
    await repo.add(_row(status="processing"))
    await repo.add(_row(status="success"))

    assert await repo.requeue_processing() == (2, 0)
    assert await repo.count_pending(session_id="s1") == 2
    assert await repo.claim_next() is not None


async def test_requeue_processing_gives_up_after_max_replays(
    repo: MemorizeInboxRepo,
) -> None:
    """Each replay bumps ``attempt``; at ``max_replays`` the row is failed."""
    poison = await repo.add(_row(status="processing", attempt=2))
    fresh = await repo.add(_row(status="processing", attempt=0))

    assert await repo.requeue_processing(max_replays=2) == (1, 1)

    rows = {r.id: r for r in await repo.list_all()}
    assert rows[fresh.id].status == "queued" and rows[fresh.id].attempt == 1
    assert rows[poison.id].status == "failed"
    assert rows[poison.id].last_error is not None
    assert rows[poison.id].last_error.startswith("replayed 2 times")
    assert await repo.count_status("failed") == 1
    assert await repo.oldest_pending_created_at() == rows[fresh.id].created_at


async def test_purge_expired_deletes_old_rows_except_processing(
    repo: MemorizeInboxRepo,
) -> None:
    old = get_utc_now() - timedelta(hours=48)
    await repo.add(_row(status="success", created_at=old))
    await repo.add(_row(status="failed", created_at=old))
    await repo.add(_row(status="queued", created_at=old))
    kept_processing = await repo.add(_row(status="processing", created_at=old))
    kept_fresh = await repo.add(_row(status="success"))

    deleted, undelivered = await repo.purge_expired(
        before=get_utc_now() - timedelta(hours=24)
    )

    assert (deleted, undelivered) == (3, 1)
    remaining = {r.id for r in await repo.list_all()}
    assert remaining == {kept_processing.id, kept_fresh.id}


async def test_trim_failed_payloads_keeps_the_newest_within_the_budget(
    repo: MemorizeInboxRepo,
) -> None:
    body = "记" * 10  # 30 UTF-8 bytes, 10 characters
    oldest = await repo.add(_row(status="failed", payload_json=body))
    middle = await repo.add(_row(status="failed", payload_json=body))
    newest = await repo.add(_row(status="failed", payload_json=body))
    queued = await repo.add(_row(status="queued", payload_json=body))

    assert await repo.trim_failed_payloads(max_bytes=60) == 1

    bodies = {r.id: r.payload_json for r in await repo.list_all()}
    assert bodies == {oldest.id: "", middle.id: body, newest.id: body, queued.id: body}
    # A second pass finds nothing over the budget; 0 keeps no failed body.
    assert await repo.trim_failed_payloads(max_bytes=60) == 0
    assert await repo.trim_failed_payloads(max_bytes=0) == 2
    assert {r.id: r.status for r in await repo.list_all()}[oldest.id] == "failed"


async def test_request_id_is_unique(repo: MemorizeInboxRepo) -> None:
    await repo.add(_row(request_id="dup"))
    with pytest.raises(IntegrityError):
        await repo.add(_row(request_id="dup"))


async def test_fail_abandoned_marks_every_processing_row(
    repo: MemorizeInboxRepo,
) -> None:
    """Called only when no row is in flight: every processing row lost its write."""
    lost = await repo.add(_row(status="processing"))
    await repo.add(_row(status="queued"))
    await repo.add(_row(status="success"))

    assert await repo.fail_abandoned() == 1

    rows = {r.id: (r.status, r.last_error) for r in await repo.list_all()}
    assert rows[lost.id] == ("failed", "status write lost; outcome unknown")
    assert await repo.count_pending() == 1  # the queued row is untouched


async def test_list_tasks_scopes_filters_and_pages_newest_first(
    repo: MemorizeInboxRepo,
) -> None:
    r1 = await repo.add(_row(session_id="s1"))
    r2 = await repo.add(_row(session_id="s1", status="failed"))
    r3 = await repo.add(_row(session_id="s1", status="success"))
    await repo.add(_row(session_id="s1", app_id="other"))  # another scope
    await repo.add(_row(session_id="s2"))

    rows, total = await repo.list_tasks(session_id="s1", limit=2)
    assert total == 3 and [r.id for r in rows] == [r3.id, r2.id]
    rows, total = await repo.list_tasks(session_id="s1", offset=2, limit=2)
    assert total == 3 and [r.id for r in rows] == [r1.id]
    rows, total = await repo.list_tasks(status="failed")
    assert total == 1 and rows[0].id == r2.id
    _rows, total = await repo.list_tasks()
    assert total == 5


async def test_claim_next_skips_sessions_in_flight(repo: MemorizeInboxRepo) -> None:
    """The smallest-id queued row outside the busy sessions, or None."""
    a1 = await repo.add(_row("a"))
    b1 = await repo.add(_row("b"))
    a2 = await repo.add(_row("a"))

    first = await repo.claim_next()
    assert first is not None and first.id == a1.id
    busy = {("default", "default", "a")}
    second = await repo.claim_next(exclude_sessions=busy)
    assert second is not None and second.id == b1.id  # a2 waits for a1
    assert await repo.claim_next(exclude_sessions=busy) is None
    third = await repo.claim_next()
    assert third is not None and third.id == a2.id


async def test_fail_abandoned_spares_the_rows_in_flight(
    repo: MemorizeInboxRepo,
) -> None:
    running = await repo.add(_row("a", status="processing"))
    stuck = await repo.add(_row("b", status="processing"))
    assert running.id is not None

    failed = await repo.fail_abandoned(exclude_ids=[running.id])

    assert failed == 1
    rows = {r.id: r.status for r in await repo.list_all()}
    assert rows == {running.id: "processing", stuck.id: "failed"}
