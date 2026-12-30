"""The purge runner: nine steps, the wait, retries, budget, terminal state."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete

from everos.core import failpoints
from everos.core.errors import PurgeInProgressError
from everos.core.purge_marks import MARKS
from everos.core.utils.datetime import get_utc_now, today_with_timezone
from everos.infra.memtrace import MemTraceTracker
from everos.infra.persistence.markdown import MarkdownReader
from everos.infra.persistence.markdown._writers import EpisodeWriter
from everos.infra.persistence.sqlite import session_scope
from everos.infra.persistence.sqlite._tables import Memcell
from everos.service.purge import _runner
from tests.fakes.storage import Storage

from ._harness import (
    FakeRun,
    Purge,
    arm,
    disarm,
    make_purge,
    payload,
    release,
    seed_scope,
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    MARKS.reset()
    yield
    MARKS.reset()
    disarm(monkeypatch)


async def _confirmed(
    storage: Storage,
    *,
    scope: tuple[str, str | None, str | None] = ("project", "a1", "p1"),
    **settings: Any,
) -> tuple[Purge, str]:
    await storage.create_schema()
    p = make_purge(storage, **settings)
    await seed_scope(storage, "a1", "p1")
    await seed_scope(storage, "a1", "p2")
    p.engine.failed_payloads = {"s": payload("a1", "p1"), "o": payload("a1", "p2")}
    job = await p.service.confirm((await p.service.request(*scope)).nonce)
    return p, job.job_id


def _record(monkeypatch: pytest.MonkeyPatch, p: Purge) -> list[str]:
    """Every failpoint the runner passes, plus ``finish`` and ``lift``."""
    log: list[str] = []
    real = failpoints.afailpoint

    async def recording(name: str) -> bool:
        log.append(name)
        return await real(name)

    monkeypatch.setattr(_runner, "afailpoint", recording)
    finish, lift = p.service.jobs.finish, p.marks.lift_mark

    async def finishing(*a: Any, **k: Any) -> None:
        log.append("finish")
        await finish(*a, **k)

    def lifting() -> None:
        log.append("lift")
        lift()

    monkeypatch.setattr(p.service.jobs, "finish", finishing)
    monkeypatch.setattr(p.marks, "lift_mark", lifting)
    return log


# asyncio may fire a deadline up to one clock tick early; on Windows before
# Python 3.13 time.monotonic ticks every ~15.6 ms.
_CLOCK_SLACK_S = 0.05


async def _row(p: Purge, job_id: str):  # type: ignore[no-untyped-def]
    row = await p.service.jobs.get(job_id)
    assert row is not None
    return row


async def test_project_purge_discards_only_its_memtrace_exports(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EVEROS_MEMTRACE_ENABLED", "1")
    monkeypatch.setenv("EVEROS_MEMTRACE_DIR", str(tmp_path / "trace"))
    p, job_id = await _confirmed(storage)
    tracker = MemTraceTracker()
    await tracker.sync_now()
    assert len(list(tracker.out_dir.glob("*.json"))) == 2

    monkeypatch.delenv("EVEROS_MEMTRACE_ENABLED")
    p.service.memtrace_tracker = MemTraceTracker()
    p.service.start()
    try:
        async with asyncio.timeout(10):
            row = await _row(p, job_id)
            while row.finished_at is None:
                await asyncio.sleep(0.02)
                row = await _row(p, job_id)
        assert row.status == "succeeded"
        projects = [
            json.loads(path.read_text(encoding="utf-8"))["project_id"]
            for path in tracker.out_dir.glob("*.json")
        ]
        assert projects == ["p2"]
    finally:
        await p.service.stop()


async def test_happy_path_steps_and_order(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, job_id = await _confirmed(storage)
    log = _record(monkeypatch, p)
    assert await p.run_to_end(job_id) == "succeeded"
    steps = [n.removeprefix("purge.") for n in log if n not in ("finish", "lift")]
    first = [f"before_step{n}" for n in range(1, 7)]
    assert [s for s in steps if s.startswith("before_step")] == [
        *first,
        "before_step7",
        "before_step8",
        *first,
        "before_step9",
    ]
    assert log.index("finish") < log.index("lift")
    view = await p.service.get(job_id)
    assert {s.store: (s.state, s.deleted) for s in view.steps} == {
        "inbox": ("done", 0),
        "markdown": ("done", 2),
        "lancedb": ("done", 2),
        "sqlite": ("done", 2),
        "ome": ("done", 1),
        "md_change_state": ("done", 0),
    }
    assert p.engine.failed_payloads == {
        "s": '{"purged_by":"' + job_id + '"}',
        "o": payload("a1", "p2"),
    }
    s_left = (await p.service.request("project", "a1", "p1")).summary
    assert (s_left.markdown_total, s_left.sqlite_total, s_left.index_total) == (0, 0, 0)
    other = (await p.service.request("project", "a1", "p2")).summary
    assert (other.markdown_total, other.sqlite_total, other.index_total) == (2, 2, 2)
    assert p.marks.active_job_id is None


async def _episode_ids(
    storage: Storage, app: str = "a1", project: str = "p1"
) -> list[str]:
    writer = EpisodeWriter(storage.root)
    path = writer.path_for("u1", today_with_timezone(), app_id=app, project_id=project)
    parsed = await MarkdownReader.read(path)
    return [entry.id for entry in parsed.entries]


async def test_failed_purge_restart_does_not_reuse_episode_ids(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    before = await _episode_ids(storage)
    assert before

    arm(monkeypatch, tmp_path, "purge.after_step2b=raise:domain:1")
    assert await p.run_to_end(job_id) == "failed"
    trash = storage.root.tmp_dir / f"purge-{job_id}"
    assert trash.is_dir()

    MARKS.reset()  # the process restarted before startup cleanup
    again = make_purge(storage)
    await again.service.restore()

    assert not trash.exists()
    writer = EpisodeWriter(storage.root)
    today = writer.path_for("u1", today_with_timezone(), app_id="a1", project_id="p1")
    restored = await MarkdownReader.read(today)
    assert restored.entries == []
    assert restored.frontmatter["entry_count"] == len(before)
    new_id = await writer.append_entry(
        "u1",
        inline={"owner_id": "u1", "parent_type": "memcell", "parent_id": "mc"},
        sections={"Subject": "s", "Summary": "s", "Content": "new"},
        date=today_with_timezone(),
        app_id="a1",
        project_id="p1",
    )
    assert new_id.format() not in before


async def test_failed_purge_restores_counters_without_restart(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    before = await _episode_ids(storage)
    assert before

    arm(monkeypatch, tmp_path, "purge.after_step2b=raise:domain:1")
    assert await p.run_to_end(job_id) == "failed"
    trash = storage.root.tmp_dir / f"purge-{job_id}"
    assert trash.is_dir()

    # No restart: the failed job must put today's counters back before
    # lifting the fence, or the very next append reuses a purged id.
    p.service.refuse_writes_to("a1", "p1")
    writer = EpisodeWriter(storage.root)
    new_id = await writer.append_entry(
        "u1",
        inline={"owner_id": "u1", "parent_type": "memcell", "parent_id": "mc"},
        sections={"Subject": "s", "Summary": "s", "Content": "new"},
        date=today_with_timezone(),
        app_id="a1",
        project_id="p1",
    )
    assert new_id.format() not in before


async def test_failed_purge_fences_writes_until_counter_restore(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    before = await _episode_ids(storage)
    assert before

    owner_dirs = p.service.markdown._owner_dirs

    async def fail(*args: object, **kwargs: object) -> None:
        raise OSError("counter restore failed")

    monkeypatch.setattr(owner_dirs, "restore_today_counters", fail)
    arm(monkeypatch, tmp_path, "purge.after_step2b=raise:domain:1")
    runner = p.runner()
    runner.start()
    try:
        async with asyncio.timeout(10):
            while True:
                row = await p.service.jobs.get(job_id)
                if row is not None and row.status == "failed":
                    break
                await asyncio.sleep(0.02)
    finally:
        await runner.stop()

    assert p.marks.active_job_id == job_id
    with pytest.raises(PurgeInProgressError, match="clearing this app / project"):
        p.service.refuse_writes_to("a1", "p1")

    # A later startup restores the counters and clears the stale mark.
    MARKS.reset()
    again = make_purge(storage)
    await again.service.restore()
    writer = EpisodeWriter(storage.root)
    new_id = await writer.append_entry(
        "u1",
        inline={"owner_id": "u1", "parent_type": "memcell", "parent_id": "mc"},
        sections={"Subject": "s", "Summary": "s", "Content": "new"},
        date=today_with_timezone(),
        app_id="a1",
        project_id="p1",
    )
    assert new_id.format() not in before


async def test_restore_failure_aborts_startup_and_retries_next_start(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    before = await _episode_ids(storage)
    assert before

    arm(monkeypatch, tmp_path, "purge.after_step2b=raise:domain:1")
    assert await p.run_to_end(job_id) == "failed"
    trash = storage.root.tmp_dir / f"purge-{job_id}"
    assert trash.is_dir()

    # First startup: counter restoration fails; startup must abort and the
    # trash must stay on disk. No live write may proceed in that process.
    MARKS.reset()
    failing = make_purge(storage)
    owner_dirs = failing.service.markdown._owner_dirs

    async def fail(*args: object, **kwargs: object) -> None:
        raise OSError("counter restore failed")

    monkeypatch.setattr(owner_dirs, "restore_today_counters", fail)
    with pytest.raises(OSError, match="counter restore failed"):
        await failing.service.restore()
    assert trash.is_dir()

    # Next startup succeeds and puts the counters back before accepting writes.
    MARKS.reset()
    again = make_purge(storage)
    await again.service.restore()
    assert not trash.exists()
    writer = EpisodeWriter(storage.root)
    new_id = await writer.append_entry(
        "u1",
        inline={"owner_id": "u1", "parent_type": "memcell", "parent_id": "mc"},
        sections={"Subject": "s", "Summary": "s", "Content": "new"},
        date=today_with_timezone(),
        app_id="a1",
        project_id="p1",
    )
    assert new_id.format() not in before


async def test_retryable_error_reruns_from_step1(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.before_step3=raise:infra:1")
    assert await p.run_to_end(job_id) == "succeeded"
    row = await _row(p, job_id)
    assert (row.attempts, row.retries) == (2, 1)


@pytest.mark.parametrize("method", ["count_where", "delete"])
async def test_index_backend_error_reruns_the_attempt(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    p, job_id = await _confirmed(storage)

    class BackendDownError(Exception):  # a backend's own type, as pymilvus raises
        pass

    repo = next(iter(storage.repos.all()))
    real, calls = getattr(repo, method), []

    async def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise BackendDownError("server unavailable")
        return await real(*args, **kwargs)

    monkeypatch.setattr(repo, method, flaky)
    assert await p.run_to_end(job_id) == "succeeded"
    row = await _row(p, job_id)
    assert (row.attempts, row.retries) == (2, 1)


async def test_fast_failing_attempts_reach_failed(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.before_step3=raise:infra:99")
    assert await p.run_to_end(job_id) == "failed"
    row = await _row(p, job_id)
    assert (row.retries, row.active) == (_runner.MAX_RETRIES + 1, None)
    assert "failpoint purge.before_step3" in (row.last_error or "")


async def test_busy_retries_in_step_without_attempt(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.step3.delete=raise:busy:2")
    assert await p.run_to_end(job_id) == "succeeded"
    row = await _row(p, job_id)
    assert (row.attempts, row.retries) == (1, 0)


async def test_non_retryable_fails_and_lifts(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.before_step4=raise:domain:1")
    assert await p.run_to_end(job_id) == "failed"
    row = await _row(p, job_id)
    assert (row.attempts, row.retries) == (1, 0)
    view = await p.service.get(job_id)
    assert {s.store: s.state for s in view.steps}["sqlite"] == "pending"
    assert p.marks.active_job_id is None


async def test_budget_timeout_fails_hung_step(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The budget must outlast steps 1-2 on a slow runner (pass one has taken
    # ~1 s on Windows CI); only step 3, which never returns, may exhaust it.
    p, job_id = await _confirmed(storage, run_budget_seconds=3)
    arm(monkeypatch, tmp_path, "purge.before_step3=pause")  # never released
    assert await p.run_to_end(job_id) == "failed"
    assert "budget" in ((await _row(p, job_id)).last_error or "")
    steps = {s.store: s for s in (await p.service.get(job_id)).steps}
    # Out of time before step 3 ran: step 3 is blamed, not the done ones.
    assert (steps["inbox"].state, steps["markdown"].state) == ("done", "done")
    assert steps["lancedb"].state == "failed" and "budget" in steps["lancedb"].error


async def test_finalize_failure_keeps_mark(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.finalize=raise:sqlite_locked:2")
    marks_at_finalize: list[str | None] = []
    real = failpoints.afailpoint

    async def watching(name: str) -> bool:
        if name == "purge.finalize":
            marks_at_finalize.append(p.marks.active_job_id)
        return await real(name)

    monkeypatch.setattr(_runner, "afailpoint", watching)
    assert await p.run_to_end(job_id) == "succeeded"
    assert marks_at_finalize == [job_id, job_id, job_id]


async def test_cancelled_attempt_stays_running(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.before_step3=pause")
    runner = p.runner()
    runner.start()
    for _ in range(100):
        if (await _row(p, job_id)).status == "running":
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.1)
    await runner.stop()  # a normal shutdown mid-step (SIGTERM)
    row = await _row(p, job_id)
    assert (row.status, row.finished_at, row.active) == ("running", None, 1)
    assert p.marks.active_job_id == job_id
    release(tmp_path, "purge.before_step3")
    assert await p.run_to_end(job_id) == "succeeded"  # the next start resumes


async def test_loop_self_heals(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.runner_loop=raise:runtime:1")
    assert await p.run_to_end(job_id) == "succeeded"


async def test_poll_picks_up_without_wake(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await storage.create_schema()
    p = make_purge(storage)
    runner = p.runner(poll_seconds=0.2)
    runner.start()
    try:
        arm(monkeypatch, tmp_path, "purge.confirm_wake=skip")
        await asyncio.sleep(0.1)  # the loop is idle, waiting
        job = await p.service.confirm(
            (await p.service.request("space", None, None)).nonce
        )
        async with asyncio.timeout(5):
            while True:
                if (await _row(p, job.job_id)).status == "succeeded":
                    break
                await asyncio.sleep(0.05)
    finally:
        await runner.stop()


async def _confirm(p: Purge, *scope: Any) -> str:
    job = await p.service.confirm(
        (await p.service.request(*(scope or ("project", "a1", "p1")))).nonce
    )
    return job.job_id


async def _waited(p: Purge, job_id: str, release_after: float, undo: Any) -> float:
    """Seconds the job took to end, ``undo`` run after ``release_after``."""
    loop = asyncio.get_running_loop()
    loop.call_later(release_after, undo)
    started = loop.time()
    assert await p.run_to_end(job_id) == "succeeded"
    return loop.time() - started


async def _until_succeeded(p: Purge, job_id: str) -> None:
    async with asyncio.timeout(5):
        while True:
            if (await _row(p, job_id)).status == "succeeded":
                return
            await asyncio.sleep(0.05)


def _old() -> Any:
    return get_utc_now() - timedelta(seconds=1)


async def test_drain_ignores_runs_on_newer_input(storage: Storage) -> None:
    await storage.create_schema()
    p = make_purge(storage)
    future = get_utc_now() + timedelta(hours=1)
    p.engine.running = [FakeRun("new", "e1", future, payload("a1", "p1", future))]
    job_id = await _confirm(p)
    assert await _waited(p, job_id, 30, lambda: None) < 2


async def test_drain_waits_for_an_older_run_of_the_scope(storage: Storage) -> None:
    await storage.create_schema()
    p = make_purge(storage)
    p.engine.running = [FakeRun("old", "e1", _old(), payload("a1", "p1", _old()))]
    job_id = await _confirm(p)
    assert 0.5 <= await _waited(p, job_id, 0.5, p.engine.running.clear) < 3


async def test_drain_waits_for_an_older_unscoped_run(storage: Storage) -> None:
    """A tick (no scope) may write any scope: waited for like the scope's own."""
    await storage.create_schema()
    p = make_purge(storage)
    tick = json.dumps({"strategy_name": "reflect", "ts": _old().isoformat()})
    p.engine.running = [FakeRun("tick", "e1", _old(), tick)]
    job_id = await _confirm(p)
    assert 0.5 <= await _waited(p, job_id, 0.5, p.engine.running.clear) < 3


async def test_drain_ignores_a_tick_that_started_after_the_confirm(
    storage: Storage,
) -> None:
    """Fired before the confirm, started after it: it reads what is there
    then and is not old work, whatever its event time says."""
    await storage.create_schema()
    p = make_purge(storage)
    later = get_utc_now() + timedelta(hours=1)
    tick = json.dumps({"strategy_name": "reflect", "ts": _old().isoformat()})
    p.engine.running = [FakeRun("tick", "e1", later, tick)]
    job_id = await _confirm(p)
    assert await _waited(p, job_id, 30, lambda: None) < 2


async def test_drain_ignores_older_runs_of_other_scopes(storage: Storage) -> None:
    await storage.create_schema()
    p = make_purge(storage)
    p.engine.running = [FakeRun("o", "e1", _old(), payload("a2", "p1", _old()))]
    job_id = await _confirm(p)
    assert await _waited(p, job_id, 30, lambda: None) < 2


async def test_drain_waits_for_a_tracked_request(storage: Storage) -> None:
    await storage.create_schema()
    p = make_purge(storage)
    tracked = p.marks.track(_old())
    tracked.__enter__()
    job_id = await _confirm(p)
    with p.marks.track(get_utc_now() + timedelta(hours=1)):  # newer: not waited
        waited = await _waited(
            p, job_id, 0.5, lambda: tracked.__exit__(None, None, None)
        )
    assert 0.5 <= waited < 3


async def test_drain_waits_for_an_extraction_started_after_pass_one(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A request in flight at T may hand off its extraction only later."""
    await storage.create_schema()
    p = make_purge(storage)
    job_id = await _confirm(p)
    arm(monkeypatch, tmp_path, "purge.before_step7=pause")
    runner = p.runner()
    runner.start()
    try:
        await asyncio.sleep(0.3)  # pass one done, held before the wait
        late = p.marks.track(_old(), ("a1", "p1"))  # e.g. an extraction
        late.__enter__()
        release(tmp_path, "purge.before_step7")
        await asyncio.sleep(0.5)
        assert (await _row(p, job_id)).status == "running"
        late.__exit__(None, None, None)
        await _until_succeeded(p, job_id)
    finally:
        await runner.stop()


async def test_drain_time_counts_toward_the_budget(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persisted while it waits, so a restart does not reset it; at the
    budget the job fails and says why on the store the second pass missed.

    The budget is wall time from the start, so it must outlast pass one with
    room to spare: a pass one slower than the budget (seen at ~1 s on the
    Windows runner) ends the job before the wait and blames a pass-one step.
    The recorded time covers the whole attempt, so it reaches the budget
    however long pass one took (less one tick of a coarse Windows clock).
    """
    monkeypatch.setattr(_runner, "_DRAIN_SAVE_S", 0.05)
    p, job_id = await _confirmed(storage, run_budget_seconds=3)
    forever = p.marks.track(_old())  # never ends
    forever.__enter__()
    assert await p.run_to_end(job_id) == "failed"
    row = await _row(p, job_id)
    assert "budget" in (row.last_error or "")
    assert row.run_seconds >= 3 - _CLOCK_SLACK_S
    steps = {s.store: s for s in (await p.service.get(job_id)).steps}
    assert (steps["inbox"].state, "budget" in (steps["inbox"].error or "")) == (
        "failed",
        True,
    )


async def test_the_budget_counts_the_wait_including_its_writes(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait's time is wall time: a slow job-row write (the Windows CI
    disk, where this run once recorded 0.77 s of a 1 s budget) is not lost,
    nor pass one's own progress writes, nor the tail the budget's cancel cuts
    off: the whole budget is recorded."""
    from everos.infra.persistence.sqlite._repos.purge_job import PurgeJobRepo

    real = PurgeJobRepo.update_progress

    async def slow_write(self: Any, *args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.03)
        await real(self, *args, **kwargs)

    monkeypatch.setattr(PurgeJobRepo, "update_progress", slow_write)
    monkeypatch.setattr(_runner, "_DRAIN_SAVE_S", 0.05)
    p, job_id = await _confirmed(storage, run_budget_seconds=1)
    forever = p.marks.track(_old())  # never ends
    forever.__enter__()
    assert await p.run_to_end(job_id) == "failed"
    assert (await _row(p, job_id)).run_seconds >= 1 - _CLOCK_SLACK_S


async def test_a_job_started_too_often_ends_failed(storage: Storage) -> None:
    """D33: a job that keeps killing the server mid-step (no failure counted,
    no running time saved) stops after MAX_ATTEMPTS starts."""
    p, job_id = await _confirmed(storage)
    await p.service.jobs.update_progress(job_id, attempts=_runner.MAX_ATTEMPTS)
    assert await p.run_to_end(job_id) == "failed"
    assert "attempts" in ((await _row(p, job_id)).last_error or "")


async def test_running_time_from_before_a_restart_counts(storage: Storage) -> None:
    p, job_id = await _confirmed(storage, run_budget_seconds=30)
    await p.service.jobs.update_progress(job_id, run_seconds=30)
    assert await p.run_to_end(job_id) == "failed"
    assert "budget" in ((await _row(p, job_id)).last_error or "")


async def test_the_wait_saves_its_running_time_as_it_goes(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_runner, "_DRAIN_SAVE_S", 0.05)
    await storage.create_schema()
    p = make_purge(storage)
    tracked = p.marks.track(_old())
    tracked.__enter__()
    job_id = await _confirm(p)
    runner = p.runner()
    runner.start()
    try:
        # Establish that the first clear pass has finished before measuring
        # progress made while waiting for the tracked request.
        async with asyncio.timeout(5):
            while True:
                row = await _row(p, job_id)
                if row.status == "running" and all(
                    step["state"] == "done" for step in json.loads(row.steps_json)
                ):
                    break
                await asyncio.sleep(0.01)
        saved_before_wait = row.run_seconds
        async with asyncio.timeout(5):
            while True:
                row = await _row(p, job_id)
                assert row.status == "running"
                if row.run_seconds > saved_before_wait + 0.3:
                    break
                await asyncio.sleep(0.01)
    finally:
        tracked.__exit__(None, None, None)
        await _until_succeeded(p, job_id)
        await runner.stop()


async def test_second_pass_waits_for_projections_reading_the_scope(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await storage.create_schema()
    p = make_purge(storage)
    job_id = await _confirm(p)
    arm(monkeypatch, tmp_path, "purge.before_step8=pause")
    runner = p.runner()
    runner.start()
    try:
        await asyncio.sleep(0.3)  # waiting for in-flight work is over
        token = p.fence.register_run()  # a projection started meanwhile
        release(tmp_path, "purge.before_step8")
        await asyncio.sleep(0.5)
        assert (await _row(p, job_id)).status == "running"
        p.fence.end_run(token)
        await _until_succeeded(p, job_id)
    finally:
        await runner.stop()


async def test_rows_the_cascade_drops_after_step2_count_as_deleted(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, job_id = await _confirmed(storage)
    move = _runner.PurgeRunner._step_markdown

    async def move_then_cascade(self: Any, run: Any) -> int:
        moved = await move(self, run)
        # The cascade sees the moved files and drops their index rows (and
        # the knowledge row of a document) before step 3 gets there.
        await storage.repos.episode.delete(_runner.scope_filter(run.scope))
        async with session_scope(storage.database.session_factory) as s:
            await s.execute(delete(Memcell).where(Memcell.memcell_id == "mc_a1_p1_0"))
            await s.commit()
        return moved

    monkeypatch.setattr(_runner.PurgeRunner, "_step_markdown", move_then_cascade)
    assert await p.run_to_end(job_id) == "succeeded"
    deleted = {s.store: s.deleted for s in (await p.service.get(job_id)).steps}
    assert (deleted["lancedb"], deleted["sqlite"]) == (2, 2)


async def test_steps_deleted_accumulate_across_attempts(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    arm(monkeypatch, tmp_path, "purge.before_step4=raise:infra:1")
    assert await p.run_to_end(job_id) == "succeeded"
    view = await p.service.get(job_id)
    deleted = {s.store: s.deleted for s in view.steps}
    assert (deleted["markdown"], deleted["lancedb"], deleted["sqlite"]) == (2, 2, 2)


async def test_rerun_after_a_kill_mid_step2_succeeds(storage: Storage) -> None:
    """An attempt killed after moving S's files out (step 2b) left them in the
    job's trash; the rerun restores today's counters into place first, and
    must then still be able to move the scope out."""
    p, job_id = await _confirmed(storage)
    scope = p.service.scope_of("project", "a1", "p1")
    await p.service.markdown.move_out(scope, job_id)  # the killed attempt
    assert await p.run_to_end(job_id) == "succeeded"
    trash = storage.root.tmp_dir / f"purge-{job_id}"
    assert not trash.exists()
    s_left = (await p.service.request("project", "a1", "p1")).summary
    assert s_left.markdown_total == 0


async def test_success_requires_an_empty_source_state_and_projection(
    storage: Storage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p, job_id = await _confirmed(storage)
    real = _runner.afailpoint
    injected = False

    async def inject_residual(name: str) -> bool:
        nonlocal injected
        if name == "purge.before_verify":
            injected = True
            async with session_scope(storage.database.session_factory) as s:
                s.add(
                    Memcell(
                        memcell_id="mc_after_clear",
                        app_id="a1",
                        project_id="p1",
                        session_id="s1",
                        track="user_memory",
                        raw_type="conversation",
                        message_ids_json="[]",
                        sender_ids_json="[]",
                        payload_json="{}",
                        timestamp=get_utc_now(),
                    )
                )
                await s.commit()
        return await real(name)

    monkeypatch.setattr(_runner, "afailpoint", inject_residual)
    status = await p.run_to_end(job_id, limit_s=20)

    assert injected is True
    assert status == "failed"
    row = await p.service.jobs.get(job_id)
    assert row is not None
    assert "purge incomplete" in (row.last_error or "")
