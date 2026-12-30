from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from everos.infra.ome.config import OMEConfig
from everos.infra.ome.engine import OfflineEngine
from everos.infra.ome.exceptions import (
    EngineLockHeldError,
    OMEError,
    StartupValidationError,
)
from everos.infra.ome.records import RunStatus
from everos.memory.deps import MemoryDeps
from everos.memory.ports import Cron, Event, Idle, Immediate
from tests.helpers.ome import ome_strategy


class _E(Event):
    pass


class _A(Event):
    pass


class _B(Event):
    pass


@pytest.fixture
def cfg(tmp_path: Path) -> OMEConfig:
    return OMEConfig(jobstore_path=tmp_path / "ome.db", config_watch=False)


@pytest.mark.asyncio
async def test_engine_register_and_start(cfg: OMEConfig) -> None:
    @ome_strategy(name="s", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    await engine.stop()


@pytest.mark.asyncio
async def test_engine_register_after_start_raises(cfg: OMEConfig) -> None:
    engine = OfflineEngine(config=cfg)
    await engine.start()
    try:

        @ome_strategy(name="s", trigger=Immediate(on=[_E]), emits=[])
        async def s(event: _E, deps: MemoryDeps) -> list[Event]:
            return []

        with pytest.raises(OMEError):
            engine.register(s)
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_engine_lock_prevents_double_open(cfg: OMEConfig) -> None:
    engine1 = OfflineEngine(config=cfg)
    await engine1.start()
    try:
        engine2 = OfflineEngine(config=cfg)
        with pytest.raises(EngineLockHeldError):
            await engine2.start()
    finally:
        await engine1.stop()


@pytest.mark.asyncio
async def test_engine_validates_dag_at_start(tmp_path: Path) -> None:
    cfg = OMEConfig(jobstore_path=tmp_path / "ome.db", config_watch=False)

    @ome_strategy(name="s1", trigger=Immediate(on=[_A]), emits=[_B])
    async def _s1(e: Any, deps: MemoryDeps) -> list[Event]:
        return []

    @ome_strategy(name="s2", trigger=Immediate(on=[_B]), emits=[_A])
    async def _s2(e: Any, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(_s1)
    engine.register(_s2)
    with pytest.raises(StartupValidationError, match=r"(?i)cycle"):
        await engine.start()


@pytest.mark.asyncio
async def test_engine_emit_drives_strategy(cfg: OMEConfig) -> None:
    seen: list[_E] = []

    @ome_strategy(name="collector", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        seen.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        await engine.emit(_E())
        # Poll because APScheduler offers no completion signal; retry up to ~2.5s.
        for _ in range(50):
            if seen:
                break
            await asyncio.sleep(0.05)
    finally:
        await engine.stop()
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_engine_requeues_event_when_running_record_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = OMEConfig(
        jobstore_path=tmp_path / "ome.db",
        config_watch=False,
        retry_backoff_base_seconds=0.05,
    )
    seen: list[_E] = []

    @ome_strategy(name="collector", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        seen.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    original_mark_running = engine._run_record_store.mark_running
    attempts = 0

    async def fail_once(**kwargs: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary sqlite lock")
        await original_mark_running(**kwargs)

    monkeypatch.setattr(engine._run_record_store, "mark_running", fail_once)
    try:
        await engine.emit(_E())
        assert await engine.wait_idle(timeout=5)
        runs = await engine.list_runs("collector")
    finally:
        await engine.stop()

    assert len(seen) == 1
    assert attempts == 2
    assert [run.status for run in runs] == [RunStatus.SUCCESS]


@pytest.mark.asyncio
async def test_engine_chain_emit_through_ctx(cfg: OMEConfig) -> None:
    seen_b: list = []

    @ome_strategy(name="a_to_b", trigger=Immediate(on=[_A]), emits=[_B])
    async def s_a(event: _A, deps: MemoryDeps) -> list[Event]:
        return [_B()]

    @ome_strategy(name="b_collector", trigger=Immediate(on=[_B]), emits=[])
    async def s_b(event: _B, deps: MemoryDeps) -> list[Event]:
        seen_b.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s_a)
    engine.register(s_b)
    await engine.start()
    try:
        await engine.emit(_A())
        for _ in range(50):
            if seen_b:
                break
            await asyncio.sleep(0.05)
    finally:
        await engine.stop()
    assert len(seen_b) == 1


@pytest.mark.asyncio
async def test_strategy_calling_engine_emit_directly_is_rejected(
    cfg: OMEConfig,
) -> None:
    """Strategy code must emit follow-up events through ctx.emit.

    Calling engine.emit from inside a strategy raises
    EngineCallFromStrategyError (a StrategyContractError) so Runner
    short-circuits the retry budget and dead-letters on the very first
    attempt — re-running the same buggy code can't fix a programming bug.
    """
    engine = OfflineEngine(config=cfg)

    @ome_strategy(name="bad", trigger=Immediate(on=[_A]), emits=[_B])
    async def bad_strategy(event: _A, deps: MemoryDeps) -> list[Event]:
        # Captured engine reference is the common, intended pattern for
        # external triggers; using it from INSIDE a strategy is the
        # convention violation we want to catch.
        await engine.emit(_B())
        return []

    engine.register(bad_strategy)
    await engine.start()
    try:
        await engine.emit(_A())
        for _ in range(50):
            runs = await engine.list_runs("bad")
            if runs and runs[0].status == RunStatus.DEAD_LETTER:
                break
            await asyncio.sleep(0.05)
        runs = await engine.list_runs("bad")
    finally:
        await engine.stop()

    assert runs, "expected at least one run record"
    # Permanent error → exactly one attempt, no retry.
    assert len(runs) == 1
    final = runs[0]
    assert final.status == RunStatus.DEAD_LETTER
    assert "EngineCallFromStrategyError" in (final.error or "")
    assert "emit" in (final.error or "")


# Module-level singleton — proxies the "strategy reads engine via
# globals/DI/import" pattern. Guard is contextvars-based so it catches
# this path identically to the closure case.
_MODULE_ENGINE: OfflineEngine | None = None


@pytest.mark.asyncio
async def test_strategy_reaching_engine_via_module_global_is_rejected(
    cfg: OMEConfig,
) -> None:
    """The guard is contextvars-based: it doesn't matter how the strategy
    got the engine reference (closure, module singleton, DI container).
    """
    global _MODULE_ENGINE
    _MODULE_ENGINE = OfflineEngine(config=cfg)

    @ome_strategy(name="bad_global", trigger=Immediate(on=[_A]), emits=[_B])
    async def bad_strategy(event: _A, deps: MemoryDeps) -> list[Event]:
        assert _MODULE_ENGINE is not None
        await _MODULE_ENGINE.emit(_B())
        return []

    _MODULE_ENGINE.register(bad_strategy)
    await _MODULE_ENGINE.start()
    try:
        await _MODULE_ENGINE.emit(_A())
        for _ in range(50):
            runs = await _MODULE_ENGINE.list_runs("bad_global")
            if runs and runs[0].status == RunStatus.DEAD_LETTER:
                break
            await asyncio.sleep(0.05)
        runs = await _MODULE_ENGINE.list_runs("bad_global")
    finally:
        await _MODULE_ENGINE.stop()
        _MODULE_ENGINE = None

    assert len(runs) == 1
    assert runs[0].status == RunStatus.DEAD_LETTER
    assert "EngineCallFromStrategyError" in (runs[0].error or "")


@pytest.mark.asyncio
async def test_strategy_calling_other_engine_methods_is_rejected(
    cfg: OMEConfig,
) -> None:
    """The guard covers every public engine method, not just emit —
    strategies must interact with the engine only via (event, ctx).
    """
    engine = OfflineEngine(config=cfg)

    @ome_strategy(name="bad_lookup", trigger=Immediate(on=[_A]), emits=[])
    async def bad_strategy(event: _A, deps: MemoryDeps) -> list[Event]:
        # trigger_manual is another public engine method that strategies
        # must not call directly.
        await engine.trigger_manual("bad_lookup")
        return []

    engine.register(bad_strategy)
    await engine.start()
    try:
        await engine.emit(_A())
        for _ in range(50):
            runs = await engine.list_runs("bad_lookup")
            if runs and runs[0].status == RunStatus.DEAD_LETTER:
                break
            await asyncio.sleep(0.05)
        runs = await engine.list_runs("bad_lookup")
    finally:
        await engine.stop()

    assert len(runs) == 1
    assert runs[0].status == RunStatus.DEAD_LETTER
    assert "EngineCallFromStrategyError" in (runs[0].error or "")
    assert "trigger_manual" in (runs[0].error or "")


@pytest.mark.asyncio
async def test_trigger_manual_with_default_event_uses_manual_tick(
    cfg: OMEConfig,
) -> None:
    seen: list = []

    from everos.memory.ports import ManualTick

    @ome_strategy(
        name="manual_only",
        trigger=Immediate(on=[ManualTick]),
        emits=[],
    )
    async def s(event: ManualTick, deps: MemoryDeps) -> list[Event]:
        seen.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        await engine.trigger_manual("manual_only")
        for _ in range(50):
            if seen:
                break
            await asyncio.sleep(0.05)
    finally:
        await engine.stop()
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_trigger_manual_default_tick_skips_strategy_not_listening_to_it(
    cfg: OMEConfig,
) -> None:
    # ``POST /ome/trigger`` on a business-event strategy: no ManualTick in
    # ``on`` → empty routes (``not_dispatched``), handler never sees the tick.
    seen: list = []

    @ome_strategy(name="on_e_only", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        seen.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        _, routes = await engine.trigger_manual("on_e_only")
        await asyncio.sleep(0.2)
    finally:
        await engine.stop()
    assert routes == []
    assert seen == []


@pytest.mark.asyncio
async def test_trigger_manual_force_bypasses_enabled(
    cfg: OMEConfig,
) -> None:
    seen: list = []
    from everos.memory.ports import ManualTick

    @ome_strategy(
        name="off",
        trigger=Immediate(on=[ManualTick]),
        emits=[],
        enabled=False,
    )
    async def s(event: ManualTick, deps: MemoryDeps) -> list[Event]:
        seen.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        await engine.trigger_manual("off", force=True)
        for _ in range(50):
            if seen:
                break
            await asyncio.sleep(0.05)
    finally:
        await engine.stop()
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_on_dead_letter_callback_invoked(cfg: OMEConfig) -> None:
    calls: list = []

    @ome_strategy(name="bad_dl", trigger=Immediate(on=[_E]), emits=[], max_retries=0)
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        raise RuntimeError("always-fail")

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    engine.on_dead_letter(lambda rec: calls.append(rec.run_id))
    await engine.start()
    try:
        await engine.emit(_E())
        for _ in range(50):
            if calls:
                break
            await asyncio.sleep(0.05)
    finally:
        await engine.stop()
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_inspect_dispatch_returns_routes(cfg: OMEConfig) -> None:
    @ome_strategy(name="s_t24a", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        infos = await engine.inspect_dispatch(_E())
        assert len(infos) == 1
        assert infos[0].will_run is True
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_get_run_status_and_list(cfg: OMEConfig) -> None:
    @ome_strategy(name="s_t24b", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        await engine.emit(_E())
        # Poll because APScheduler offers no completion signal; up to ~2.5s.
        for _ in range(50):
            runs = await engine.list_runs("s_t24b")
            if runs and runs[0].status.value == "success":
                break
            await asyncio.sleep(0.05)
        runs = await engine.list_runs("s_t24b")
        assert len(runs) == 1
        rec = await engine.get_run_status(runs[0].run_id)
        assert rec is not None
        assert rec.status.value == "success"
    finally:
        await engine.stop()


class _EventWithUid(Event):
    user_id: str


@pytest.mark.asyncio
async def test_engine_reschedule_cron_job_updates_aps(cfg: OMEConfig) -> None:
    @ome_strategy(name="cron_s", trigger=Cron(expr="0 3 * * *"), emits=[])
    async def s(event: Any, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        from apscheduler.triggers.cron import CronTrigger

        engine.reschedule_cron_job("cron_s", "*/5 * * * *")

        job = engine._scheduler.get_job("cron::cron_s")
        assert isinstance(job.trigger, CronTrigger)
        # CronTrigger stores parsed crontab fields; minute step=5 means "*/5".
        minute_field = next(f for f in job.trigger.fields if f.name == "minute")
        assert str(minute_field) == "*/5"
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_engine_reschedule_idle_job_updates_interval(cfg: OMEConfig) -> None:
    @ome_strategy(
        name="idle_s",
        trigger=Idle(
            on=[_EventWithUid],
            event_field="user_id",
            idle_seconds=60,
            scan_interval_seconds=30,
        ),
        emits=[],
    )
    async def s(event: Any, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        engine.reschedule_idle_job("idle_s", scan_interval_seconds=10)
        job = engine._scheduler.get_job("idle::idle_s")
        # IntervalTrigger.interval is a timedelta.
        assert job.trigger.interval.total_seconds() == 10
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_commenting_out_an_ome_toml_block_needs_no_restart(
    tmp_path: Path,
) -> None:
    """The watched file decides in both directions: a strategy it turned on is
    off again once the block is commented out.
    """

    @ome_strategy(name="s", trigger=Immediate(on=[_E]), emits=[], enabled=False)
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        return []

    ome_toml = tmp_path / "ome.toml"
    ome_toml.write_text("", encoding="utf-8")
    engine = OfflineEngine(
        config=OMEConfig(
            jobstore_path=tmp_path / "ome.db",
            config_path=ome_toml,
            config_watch_debounce_ms=50,
        )
    )
    engine.register(s)

    async def save_until(text: str, *, enabled: bool) -> None:
        # Saved again each round: the watch starts only after the first load,
        # and a save before that raises no event.
        async with asyncio.timeout(20):
            while (await engine.inspect_dispatch(_E()))[0].enabled_pass != enabled:
                ome_toml.write_text(text, encoding="utf-8")
                await asyncio.sleep(0.2)

    await engine.start()
    try:
        await save_until("[strategies.s]\nenabled = true\n", enabled=True)
        await save_until("# [strategies.s]\n# enabled = true\n", enabled=False)
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_a_save_that_empties_ome_toml_first_is_read_when_it_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the two steps of such a save, no override is in the file. A reload
    at that moment would turn a strategy on that is off before and after it.
    """
    from everos.infra.ome._background import config_reloader

    @ome_strategy(name="s", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        return []

    def toml(max_retries: int) -> str:
        return f"[strategies.s]\nenabled = false\nmax_retries = {max_retries}\n"

    ome_toml = tmp_path / "ome.toml"
    ome_toml.write_text(toml(1), encoding="utf-8")
    engine = OfflineEngine(
        config=OMEConfig(
            jobstore_path=tmp_path / "ome.db",
            config_path=ome_toml,
            config_watch_debounce_ms=50,
        )
    )
    engine.register(s)
    enabled_after_reload: list[bool] = []
    complete = asyncio.Event()
    apply_overrides = config_reloader.apply_overrides

    def apply(*args: Any) -> None:
        apply_overrides(*args)
        meta = engine._registry.get("s")
        enabled_after_reload.append(meta.enabled)
        if meta.max_retries == 3:
            complete.set()

    monkeypatch.setattr(config_reloader, "apply_overrides", apply)

    await engine.start()
    try:
        async with asyncio.timeout(20):
            # The watch starts only after the first load, and a save before that
            # raises no event. The pause leaves time for the reload of each save.
            while engine._registry.get("s").max_retries != 2:
                ome_toml.write_text(toml(2), encoding="utf-8")
                await asyncio.sleep(1)
            with ome_toml.open("w", encoding="utf-8") as file:
                await asyncio.sleep(0.15)
                file.write(toml(3))
            await complete.wait()
    finally:
        await engine.stop()

    assert not any(enabled_after_reload)


def test_reschedule_cron_job_before_start_raises(cfg: OMEConfig) -> None:
    engine = OfflineEngine(config=cfg)
    with pytest.raises(OMEError, match="engine not started"):
        engine.reschedule_cron_job("x", "* * * * *")


def test_reschedule_idle_job_before_start_raises(cfg: OMEConfig) -> None:
    engine = OfflineEngine(config=cfg)
    with pytest.raises(OMEError, match="engine not started"):
        engine.reschedule_idle_job("x", scan_interval_seconds=30)


@pytest.mark.asyncio
async def test_start_failure_cleans_up_engines_and_scheduler(
    cfg: OMEConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure between scheduler start and ``_started = True`` must roll
    back: pop from the module-level ``scheduling.ENGINES`` registry, shut the
    scheduler thread down, and release the lock so a fresh ``OfflineEngine``
    can start on the same jobstore.
    """
    from everos.infra.ome import engine as engine_mod
    from everos.infra.ome._dispatch import scheduling

    async def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("crash recovery exploded")

    monkeypatch.setattr(engine_mod, "scan_and_resume", _boom)

    engine = OfflineEngine(config=cfg)
    with pytest.raises(RuntimeError, match="crash recovery exploded"):
        await engine.start()

    assert engine._engine_id not in scheduling.ENGINES
    assert engine._scheduler is None
    assert engine._started is False
    assert engine._lock.held is False

    monkeypatch.undo()
    engine2 = OfflineEngine(config=cfg)
    await engine2.start()
    await engine2.stop()


# ── active_runs / wait_idle ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_wait_idle_returns_true_when_no_runs(cfg: OMEConfig) -> None:
    """Pre-emit idle: counter starts at 0, idle_event starts set."""
    engine = OfflineEngine(config=cfg)
    await engine.start()
    try:
        assert engine._in_flight.active == 0
        assert await engine.wait_idle(timeout=0.5) is True
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_wait_idle_blocks_until_strategy_finishes(cfg: OMEConfig) -> None:
    """A strategy mid-flight keeps active_runs > 0 and idle_event clear
    until it completes."""
    release = asyncio.Event()
    entered = asyncio.Event()

    @ome_strategy(name="slow", trigger=Immediate(on=[_E]), emits=[])
    async def slow(event: _E, deps: MemoryDeps) -> list[Event]:
        entered.set()
        await release.wait()
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(slow)
    await engine.start()
    try:
        await engine.emit(_E())
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        # Strategy is now mid-flight.
        assert engine._in_flight.active >= 1
        assert await engine.wait_idle(timeout=0.2) is False
        # Release the strategy and verify wait_idle resolves.
        release.set()
        assert await engine.wait_idle(timeout=2.0) is True
        assert engine._in_flight.active == 0
    finally:
        release.set()
        await engine.stop()


@pytest.mark.asyncio
async def test_stop_waits_for_in_flight_run_to_complete(cfg: OMEConfig) -> None:
    """stop() must not cancel in-flight strategies. Pre-fix this used
    scheduler.shutdown(wait=True) which APS 3.x AsyncIOExecutor cancels
    silently; post-fix stop() drains through wait_idle first.
    """
    completed: list[str] = []
    started = asyncio.Event()
    release = asyncio.Event()

    @ome_strategy(name="slow_to_finish", trigger=Immediate(on=[_E]), emits=[])
    async def slow(event: _E, deps: MemoryDeps) -> list[Event]:
        started.set()
        await release.wait()
        completed.append("done")
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(slow)
    await engine.start()
    await engine.emit(_E())
    await asyncio.wait_for(started.wait(), timeout=2.0)

    # Stop concurrently with the in-flight strategy; release it after a
    # tick so stop() has to actually wait.
    stop_task = asyncio.create_task(engine.stop())
    await asyncio.sleep(0.05)
    assert not stop_task.done()
    release.set()
    await asyncio.wait_for(stop_task, timeout=5.0)
    assert completed == ["done"]


@pytest.mark.asyncio
async def test_active_runs_decrements_on_strategy_exception(cfg: OMEConfig) -> None:
    """A strategy that raises (and exhausts retries → DEAD_LETTER) must
    still release its counter — dispatch_run's finally guarantees -1.
    """

    @ome_strategy(name="boom", trigger=Immediate(on=[_E]), emits=[])
    async def boom(event: _E, deps: MemoryDeps) -> list[Event]:
        raise RuntimeError("strategy boom")

    cfg2 = OMEConfig(
        jobstore_path=cfg.jobstore_path,
        config_watch=False,
        max_retries=0,
    )
    engine = OfflineEngine(config=cfg2)
    engine.register(boom)
    await engine.start()
    try:
        await engine.emit(_E())
        assert await engine.wait_idle(timeout=2.0) is True
        runs = await engine.list_runs("boom")
        assert len(runs) == 1
        assert runs[0].status == RunStatus.DEAD_LETTER
        assert engine._in_flight.active == 0
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_enqueue_run_rolls_back_counter_on_add_job_failure(
    cfg: OMEConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If APScheduler ``add_job`` raises, the matching dispatch_run never
    runs — _enqueue_run must roll back the pre-emptive +1 itself.
    """

    @ome_strategy(name="s", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("add_job exploded")

        monkeypatch.setattr(engine._scheduler, "add_job", _boom)
        with pytest.raises(RuntimeError, match="add_job exploded"):
            await engine.emit(_E())
        assert engine._in_flight.active == 0
        assert await engine.wait_idle(timeout=0.5) is True
    finally:
        monkeypatch.undo()
        await engine.stop()


@pytest.mark.asyncio
async def test_run_of_an_unregistered_strategy_is_dropped(cfg: OMEConfig) -> None:
    """A run an earlier release persisted for a strategy this one no longer
    has (a queued ``extract_foresight`` job) is dropped with a warning and
    releases its in-flight count; a registered strategy still runs."""
    ran: list[_E] = []

    @ome_strategy(name="s", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        ran.append(event)
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    await engine.start()
    try:
        engine._in_flight.enqueued()  # what the enqueue path did for the job
        with capture_logs() as logs:
            await engine.dispatch_run(
                strategy_name="extract_foresight",
                run_id="r_gone",
                event_topic="everos.memory.events:UserPipelineStarted",
                event_payload="{}",
                max_retries_snapshot=0,
            )
        (dropped,) = [
            e for e in logs if e["event"] == "ome_run_dropped_unknown_strategy"
        ]
        assert (dropped["strategy_name"], dropped["run_id"]) == (
            "extract_foresight",
            "r_gone",
        )
        assert engine._in_flight.active == 0
        assert not [e for e in logs if e["event"] == "active_runs_underflow"]

        await engine.emit(_E())
        assert await engine.wait_idle(timeout=2.0) is True
        assert len(ran) == 1
        assert [r.status for r in await engine.list_runs("s")] == [RunStatus.SUCCESS]
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_engine_emit_links_strategy_to_request_trace(cfg: OMEConfig) -> None:
    """End-to-end: emit inside a request span → the engine captures the
    traceparent at enqueue, threads it across APScheduler, and the strategy
    body runs under the SAME trace as the triggering request."""
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from everos.config.settings import ObservabilitySettings
    from everos.core.observability.tracing import (
        current_trace_ids,
        init_tracing,
        memory_span,
        shutdown_tracing,
    )

    seen_tid: list[str] = []

    @ome_strategy(name="tid_collector", trigger=Immediate(on=[_E]), emits=[])
    async def s(event: _E, deps: MemoryDeps) -> list[Event]:
        ids = current_trace_ids()  # inside the everos.ome.* span
        seen_tid.append(ids[0] if ids else "")
        return []

    engine = OfflineEngine(config=cfg)
    engine.register(s)
    shutdown_tracing()
    init_tracing(
        ObservabilitySettings(enabled=True, endpoint="http://collector.invalid"),
        span_processor=SimpleSpanProcessor(InMemorySpanExporter()),
    )
    await engine.start()
    try:
        with memory_span("everos.memory.flush", observation_type="span") as req:
            req_tid = format(req.get_span_context().trace_id, "032x")
            await engine.emit(_E())  # traceparent captured at _enqueue_run here
        for _ in range(50):
            if seen_tid:
                break
            await asyncio.sleep(0.05)
    finally:
        await engine.stop()
        shutdown_tracing()

    assert seen_tid, "strategy did not run"
    assert seen_tid[0] == req_tid  # same trace as the triggering request


@pytest.mark.parametrize("name", ["_runner_entry", "_cron_entry", "_idle_entry"])
def test_jobs_persisted_under_the_engine_module_path_still_resolve(name: str) -> None:
    """APScheduler restores a persisted job from ``<module>:<qualname>``.

    Jobs written before the entry callbacks moved to ``_dispatch.scheduling``
    name ``everos.infra.ome.engine``; if that ref stopped resolving, the
    scheduler would drop the job on restore and the run would be lost.
    """
    from apscheduler.util import ref_to_obj

    from everos.infra.ome._dispatch import scheduling

    resolved = ref_to_obj(f"everos.infra.ome.engine:{name}")
    assert resolved is getattr(scheduling, name.removeprefix("_"))


async def test_borrowed_lock_must_be_held_before_engine_start(cfg: OMEConfig) -> None:
    from everos.infra.ome import OmeLock

    lock = OmeLock(cfg.jobstore_path)
    engine = OfflineEngine(config=cfg, lock=lock)
    try:
        with pytest.raises(OMEError, match="must hold"):
            await engine.start()
        assert not cfg.jobstore_path.exists()
    finally:
        await engine.stop()


@pytest.mark.parametrize("fail", [False, True], ids=["stop", "rollback"])
async def test_engine_does_not_release_a_borrowed_lock(
    cfg: OMEConfig, fail: bool
) -> None:
    from everos.infra.ome import OmeLock

    lock = OmeLock(cfg.jobstore_path)
    engine = OfflineEngine(config=cfg, lock=lock)
    if fail:

        @ome_strategy(name="cycle", trigger=Immediate(on=[_E]), emits=[_E])
        async def cycle(event: _E, deps: MemoryDeps) -> list[Event]:
            return []

        engine.register(cycle)
    with lock.hold():
        if fail:
            with pytest.raises(StartupValidationError, match=r"(?i)cycle"):
                await engine.start()
        else:
            await engine.start()
            await engine.stop()
        assert not OmeLock(cfg.jobstore_path).is_free()
    assert OmeLock(cfg.jobstore_path).is_free()


class _Queued(Event):
    app_id: str = "app"
    project_id: str


@pytest.mark.asyncio
async def test_waiting_run_is_recoverable_before_a_slot_opens(cfg: OMEConfig) -> None:
    """The waiting event must survive a restart even after APS dequeues it."""
    from everos.core.purge_marks import PurgeMarks, PurgeScope, Tombstone
    from everos.core.utils.datetime import get_utc_now
    from everos.service.purge import PurgeRunGate

    marks = PurgeMarks()
    cfg.max_concurrent_runs = 1
    entered, release = asyncio.Event(), asyncio.Event()
    seen: list[str] = []

    @ome_strategy(name="busy", trigger=Immediate(on=[_A]), emits=[])
    async def busy(event: _A, deps: MemoryDeps) -> list[Event]:
        entered.set()
        await release.wait()
        return []

    @ome_strategy(name="collect", trigger=Immediate(on=[_Queued]), emits=[])
    async def collect(event: _Queued, deps: MemoryDeps) -> list[Event]:
        seen.append(event.event_id)
        return []

    engine = OfflineEngine(config=cfg)
    engine.set_run_gate(PurgeRunGate(marks))
    engine.register(busy)
    engine.register(collect)
    await engine.start()
    event = _Queued(project_id="keep")
    stale = _Queued(project_id="purge")
    try:
        await engine.emit(_A())
        await asyncio.wait_for(entered.wait(), timeout=5)
        await engine.emit(event)
        await engine.emit(stale)
        async with asyncio.timeout(5):
            while True:
                jobs = engine._scheduler.get_jobs()
                if len(jobs) == 2 and all(j.next_run_time is None for j in jobs):
                    break
                await asyncio.sleep(0.01)
        assert not await engine.list_runs_by_event_id(stale.event_id)
        scope = PurgeScope("project", "app", "purge", "app", "purge")
        marks.add_tombstone(Tombstone(scope, get_utc_now()))
        await engine.redact_payloads(lambda payload: stale.event_id in payload, "gone")
        (waiting,) = engine._scheduler.get_jobs()
        assert _Queued.model_validate_json(waiting.args[4]) == event
        assert not await engine.list_runs_by_event_id(event.event_id)
        assert not seen
        release.set()
        assert await engine.wait_idle(timeout=5)
        assert not engine._scheduler.get_jobs()
    finally:
        release.set()
        await engine.stop()
    assert seen == [event.event_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True])
async def test_persisted_job_is_delivered_once_by_next_server(
    cfg: OMEConfig, paused: bool
) -> None:
    """Backfill must leave a previous server's unsubmitted APS jobs alone."""
    from everos.infra.ome._dispatch import scheduling

    event = _E()
    scheduler = scheduling.launch_scheduler(cfg.aps_jobstore_path)
    scheduling.add_run_job(
        scheduler,
        engine_id="previous-server",
        strategy_name="collector",
        run_id="persisted",
        event_topic=_E.topic(),
        event_payload=event.model_dump_json(),
        max_retries=0,
        paused=paused,
    )
    scheduler.shutdown(wait=False)
    await asyncio.sleep(0)

    seen: list[str] = []

    @ome_strategy(name="collector", trigger=Immediate(on=[_E]), emits=[])
    async def collect(event: _E, deps: MemoryDeps) -> list[Event]:
        seen.append(event.event_id)
        return []

    for recover in (False, True, True):
        engine = OfflineEngine(
            config=cfg.model_copy(update={"crash_recovery_enabled": recover})
        )
        engine.register(collect)
        await engine.start()
        try:
            assert await engine.wait_idle(timeout=5)
            assert seen == ([event.event_id] if recover else [])
        finally:
            await engine.stop()
