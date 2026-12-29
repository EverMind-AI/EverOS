"""``SqliteDatabase``: one root's engine and session factory.

Building touches nothing on disk; the database directory appears with the
first connection, and ``dispose`` leaves the engine usable.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from sqlalchemy import text

from everos.config import SqliteSettings
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.sqlite import SqliteDatabase


def _database(tmp_path: Path) -> SqliteDatabase:
    return SqliteDatabase(MemoryRoot(tmp_path / "root"), SqliteSettings())


def test_building_touches_nothing_on_disk(tmp_path: Path) -> None:
    _database(tmp_path)
    assert not (tmp_path / "root").exists()


async def test_engine_points_at_the_root_system_db(tmp_path: Path) -> None:
    database = _database(tmp_path)
    assert str(tmp_path / "root") in str(database.engine.url)
    assert database.session_factory.kw["bind"] is database.engine


async def test_first_connection_creates_the_directory(tmp_path: Path) -> None:
    database = _database(tmp_path)
    async with database.engine.connect() as conn:
        await conn.execute(text("select 1"))
    assert MemoryRoot(tmp_path / "root").system_db.exists()
    await database.dispose()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
async def test_existing_persist_rollback_journal_is_private(tmp_path: Path) -> None:
    root = MemoryRoot(tmp_path / "root")
    database = SqliteDatabase(root, SqliteSettings(journal_mode="PERSIST"))
    journal = root.system_db.with_name("system.db-journal")
    try:
        await database.create_schema()
        async with database.engine.begin() as conn:
            assert (
                await conn.execute(text("PRAGMA journal_mode"))
            ).scalar() == "persist"
            await conn.execute(text("CREATE TABLE journal_probe (value TEXT)"))
            await conn.execute(text("INSERT INTO journal_probe VALUES ('committed')"))
        assert journal.exists()
        assert stat.S_IMODE(journal.stat().st_mode) == 0o600
        await database.dispose()
        journal.chmod(0o644)
        async with database.engine.connect() as conn:
            result = await conn.execute(text("SELECT value FROM journal_probe"))
            assert result.scalar_one() == "committed"
        assert stat.S_IMODE(journal.stat().st_mode) == 0o600
    finally:
        await database.dispose()


async def test_engine_is_usable_after_dispose(tmp_path: Path) -> None:
    database = _database(tmp_path)
    await database.dispose()  # nothing opened yet
    async with database.engine.connect() as conn:
        await conn.execute(text("select 1"))
    await database.dispose()
    async with database.engine.connect() as conn:
        assert (await conn.execute(text("select 1"))).scalar() == 1
    await database.dispose()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
async def test_database_and_sidecars_are_private(tmp_path: Path) -> None:
    database = _database(tmp_path)
    await database.create_schema()
    root = MemoryRoot(tmp_path / "root")
    db = root.system_db

    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(db.parent.parent.stat().st_mode) == 0o700
    for suffix in ("-wal", "-shm"):
        sidecar = db.with_name(db.name + suffix)
        if sidecar.exists():
            assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
    await database.dispose()
