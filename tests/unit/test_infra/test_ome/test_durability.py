"""Durability regression tests for OME event dispatch (#724).

Pins that emitted events cannot be silently dropped between ``engine.emit()``
and strategy completion:

1. Events queued behind a saturated ``engine_sem`` (already removed from
   APScheduler's one-shot jobstore, not yet past ``ConcurrencySlot``) must
   already have durable ``RUNNING`` rows so a restart recovers every one.
2. Stale APScheduler one-shot jobs carrying a dead process's ``engine_id``
   are pruned on recovery startup instead of logging ``no_engine_for_runner``
   and losing work.
3. Retries parked in backoff sleep between attempts keep a durable ``RUNNING``
   row so a crash during backoff resumes the retry on restart.
4. The APScheduler SQLite jobstore enables WAL mode to avoid ``SQLITE_BUSY``
   under concurrent dispatch.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from everos.infra.ome._dispatch import scheduling
from everos.infra.ome.config import OMEConfig
from everos.infra.ome.engine import OfflineEngine
from everos.infra.ome.records import RunStatus
from everos.memory.deps import MemoryDeps
from everos.memory.ports import Event, Immediate
from tests.helpers.ome import ome_strategy


class _BlockEvent(Event):
    tag: str = "block"


class _WorkEvent(Event):
    item_id: int


class _FlakyEvent(Event):
    tag: str = "flaky"


async def _simulate_hard_crash(engine: OfflineEngine) -> None:
    """Abruptly tear down an engine without draining in-flight runs."""
    if engine._scheduler is not None:
        engine._scheduler.shutdown(wait=False)
        engine._scheduler = None
    scheduling.ENGINES.pop(engine._engine_id, None)
    await engine._storage.release()
    engine._lock.release()
    engine._started = False
    engine._in_flight.disarm()


@pytest.mark.asyncio
async def test_queued_events_behind_saturated_semaphore_survive_crash_and_restart(
    tmp_path: Path,
) -> None:
    """Reproduces #724: events emitted while ``max_concurrent_runs`` is
    saturated are dequeued from APScheduler and wait on ``engine_sem``.
    Before the fix they had no ``run_record`` row yet, so a crash/restart
    silently dropped all of them."""
    db_path = tmp_path / "ome.db"
    blocker_entered = asyncio.Event()
    blocker_release = asyncio.Event()
    processed: list[int] = []

    @ome_strategy(name="blocker", trigger=Immediate(on=[_BlockEvent]), emits=[])
    async def blocker_strat(event: _BlockEvent, deps: MemoryDeps) -> list[Event]:
        blocker_entered.set()
        await blocker_release.wait()
        return []

    @ome_strategy(name="downstream", trigger=Immediate(on=[_WorkEvent]), emits=[])
    async def downstream_strat(event: _WorkEvent, deps: MemoryDeps) -> list[Event]:
        processed.append(event.item_id)
        return []

    cfg = OMEConfig(
        jobstore_path=db_path,
        max_concurrent_runs=1,
        config_watch=False,
        retry_backoff_base_seconds=0.0,
    )
    engine1 = OfflineEngine(config=cfg)
    engine1.register(blocker_strat)
    engine1.register(downstream_strat)
    await engine1.start()

    try:
        # Saturate the single engine_sem permit.
        await engine1.emit(_BlockEvent())
        await asyncio.wait_for(blocker_entered.wait(), timeout=5.0)

        # Emit a burst of downstream events while the semaphore is full.
        events = [_WorkEvent(item_id=i) for i in range(8)]
        await asyncio.gather(*(engine1.emit(e) for e in events))

        # Let APScheduler dequeue and submit the one-shot jobs into Runner,
        # where they park waiting on engine_sem.
        await asyncio.sleep(0.3)

        # None of the downstream items can have executed yet, yet all of them
        # must already be durably persisted in run_record.
        assert processed == []
        running = await engine1.running_runs()
        downstream_running = [r for r in running if r.strategy_name == "downstream"]
        assert len(downstream_running) == len(events)

        # Simulate process death before the queued runs ever acquire a slot.
        await _simulate_hard_crash(engine1)
    finally:
        blocker_release.set()
        if engine1._started:
            await engine1.stop()

    # Restart a fresh engine on the same jobstore and verify every queued
    # downstream event is recovered and executed.
    engine2 = OfflineEngine(config=cfg)
    engine2.register(blocker_strat)
    engine2.register(downstream_strat)
    await engine2.start()
    try:
        assert await engine2.wait_idle(timeout=10.0) is True
        assert sorted(processed) == list(range(8))
        runs = await engine2.list_runs("downstream", status=RunStatus.SUCCESS, limit=50)
        assert len(runs) == 8
    finally:
        await engine2.stop()


@pytest.mark.asyncio
async def test_unfired_aps_jobs_survive_restart_without_stale_engine_id_drop(
    tmp_path: Path,
) -> None:
    """If the process dies before APScheduler fires a persisted job, restarting
    must recover the work from ``run_record`` and prune the stale job carrying
    the dead ``engine_id`` without logging ``no_engine_for_runner``."""
    db_path = tmp_path / "ome.db"
    processed: list[int] = []

    @ome_strategy(name="downstream", trigger=Immediate(on=[_WorkEvent]), emits=[])
    async def downstream_strat(event: _WorkEvent, deps: MemoryDeps) -> list[Event]:
        processed.append(event.item_id)
        return []

    cfg = OMEConfig(
        jobstore_path=db_path,
        max_concurrent_runs=4,
        config_watch=False,
        retry_backoff_base_seconds=0.0,
    )
    engine1 = OfflineEngine(config=cfg)
    engine1.register(downstream_strat)
    await engine1.start()
    try:
        assert engine1._scheduler is not None
        engine1._scheduler.pause()
        await engine1.emit(_WorkEvent(item_id=42))
        await _simulate_hard_crash(engine1)
    finally:
        if engine1._started:
            await engine1.stop()

    with capture_logs() as logs:
        engine2 = OfflineEngine(config=cfg)
        engine2.register(downstream_strat)
        await engine2.start()
        try:
            assert await engine2.wait_idle(timeout=5.0) is True
        finally:
            await engine2.stop()

    assert processed == [42]
    assert not [e for e in logs if e.get("event") == "no_engine_for_runner"]


@pytest.mark.asyncio
async def test_retry_waiting_in_backoff_survives_crash_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed attempt that still has retries remaining must persist the
    queued retry before sleeping in backoff so a crash during backoff does
    not silently abandon the event."""
    db_path = tmp_path / "ome.db"
    attempts = {"n": 0}
    in_backoff = asyncio.Event()
    backoff_gate = asyncio.Event()

    @ome_strategy(
        name="flaky_durable",
        trigger=Immediate(on=[_FlakyEvent]),
        emits=[],
        max_retries=1,
    )
    async def flaky_strat(event: _FlakyEvent, deps: MemoryDeps) -> list[Event]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient first-attempt error")
        return []

    real_sleep = asyncio.sleep

    async def trap_backoff(seconds: float) -> None:
        if seconds >= 5.0:
            in_backoff.set()
            await backoff_gate.wait()
            return
        await real_sleep(seconds)

    monkeypatch.setattr("everos.infra.ome._dispatch.runner.asyncio.sleep", trap_backoff)

    cfg = OMEConfig(
        jobstore_path=db_path,
        max_concurrent_runs=4,
        config_watch=False,
        retry_backoff_base_seconds=10.0,
        retry_backoff_cap_seconds=10.0,
        retry_jitter_seconds=0.0,
    )
    engine1 = OfflineEngine(config=cfg)
    engine1.register(flaky_strat)
    await engine1.start()
    try:
        ev = _FlakyEvent()
        await engine1.emit(ev)
        await asyncio.wait_for(in_backoff.wait(), timeout=5.0)

        # While parked in backoff, a durable RUNNING retry row must already exist.
        running = await engine1.running_runs()
        assert any(r.strategy_name == "flaky_durable" for r in running)

        await _simulate_hard_crash(engine1)
    finally:
        backoff_gate.set()
        if engine1._started:
            await engine1.stop()

    monkeypatch.undo()
    cfg2 = OMEConfig(
        jobstore_path=db_path,
        max_concurrent_runs=4,
        config_watch=False,
        retry_backoff_base_seconds=0.0,
    )
    engine2 = OfflineEngine(config=cfg2)
    engine2.register(flaky_strat)
    await engine2.start()
    try:
        assert await engine2.wait_idle(timeout=5.0) is True
        runs = await engine2.list_runs("flaky_durable", status=RunStatus.SUCCESS)
        assert len(runs) == 1
        assert attempts["n"] == 2
    finally:
        await engine2.stop()


@pytest.mark.asyncio
async def test_aps_jobstore_uses_wal_mode(tmp_path: Path) -> None:
    """The APScheduler SQLite jobstore must run in WAL mode to avoid
    ``SQLITE_BUSY`` contention under concurrent event dispatch."""
    cfg = OMEConfig(jobstore_path=tmp_path / "ome.db", config_watch=False)
    engine = OfflineEngine(config=cfg)
    await engine.start()
    try:
        conn = sqlite3.connect(cfg.aps_jobstore_path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "wal"
    finally:
        await engine.stop()
