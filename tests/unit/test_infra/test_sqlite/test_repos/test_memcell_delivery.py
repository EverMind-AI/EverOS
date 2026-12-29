"""Storage contract for #516: a memcell carries its delivery state.

These tests are written before the column exists. They pin the contract the
resume path needs: a fresh row is ``pending``, a completed delivery is
``done``, and the repo can list a session's pending rows.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlmodel import SQLModel

from everos.config import SqliteSettings
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.sqlite import create_session_factory, create_system_engine
from everos.infra.persistence.sqlite._repos.memcell import MemcellRepo
from everos.infra.persistence.sqlite._tables import Memcell


@pytest.fixture
async def repo(tmp_path: Path) -> AsyncIterator[MemcellRepo]:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    engine = create_system_engine(mr.system_db, SqliteSettings())
    factory = create_session_factory(engine)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield MemcellRepo(session_factory=factory)
    await engine.dispose()


def _memcell(memcell_id: str) -> Memcell:
    return Memcell(
        memcell_id=memcell_id,
        app_id="default",
        project_id="default",
        session_id="s_test",
        track="user_memory",
        raw_type="chat",
        message_ids_json="[]",
        sender_ids_json="[]",
        payload_json="{}",
        timestamp=datetime(2026, 5, 17, tzinfo=UTC),
    )


async def test_new_memcell_is_pending(repo: MemcellRepo) -> None:
    await repo.insert_many([_memcell("mc_pending")])

    (row,) = await repo.find_by_ids(["mc_pending"])
    assert row.delivery_state == "pending"


async def test_delivery_state_moves_to_done(repo: MemcellRepo) -> None:
    await repo.insert_many([_memcell("mc_done")])

    await repo.mark_delivery_state("mc_done", "done")

    (row,) = await repo.find_by_ids(["mc_done"])
    assert row.delivery_state == "done"


async def test_find_pending_scopes_to_the_session(repo: MemcellRepo) -> None:
    await repo.insert_many([_memcell("mc_1"), _memcell("mc_2")])
    await repo.mark_delivery_state("mc_2", "done")

    pending = await repo.find_pending("s_test", app_id="default", project_id="default")

    assert [row.memcell_id for row in pending] == ["mc_1"]
