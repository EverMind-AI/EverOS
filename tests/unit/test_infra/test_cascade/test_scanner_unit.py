"""Unit tests for :class:`CascadeScanner` lifecycle + ``_collect_scan_inputs``.

The reconcile-against-state flow is integration territory; this file
covers the no-real-DB-needed pieces: idempotent start/stop and the
sync-thread walker's resilience to broken files.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path

import pytest

from everos.infra.cascade.scanner import CascadeScanner, _collect_scan_inputs
from everos.infra.persistence import MemoryRoot
from tests.fakes import UnusedPort

_UNUSED_LEDGER = UnusedPort("md_change_state")
"""Lifecycle tests never reach the ledger."""


async def test_double_start_is_idempotent(tmp_path: Path) -> None:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    scanner = CascadeScanner(mr, _UNUSED_LEDGER, scan_interval_seconds=60.0)
    await scanner.start()
    first_task = scanner._task
    await scanner.start()  # second start: no-op
    assert scanner._task is first_task
    await scanner.stop()


async def test_stop_before_start_is_noop(tmp_path: Path) -> None:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    scanner = CascadeScanner(mr, _UNUSED_LEDGER, scan_interval_seconds=60.0)
    await scanner.stop()  # must not raise


async def test_double_stop_is_idempotent(tmp_path: Path) -> None:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    scanner = CascadeScanner(mr, _UNUSED_LEDGER, scan_interval_seconds=60.0)
    await scanner.start()
    await scanner.stop()
    await scanner.stop()  # second stop: no-op


def test_collect_scan_inputs_skips_dangling_symlinks(tmp_path: Path) -> None:
    """A symlink whose target was deleted yields ``stat`` OSError → skipped."""
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    # Build a real .md under a registered kind path (with the <app>/<project>
    # scope prefix the glob requires), then add a broken symlink next to it to
    # exercise the OSError branch.
    user_dir = (
        tmp_path / "default_app" / "default_project" / "users" / "u1" / "episodes"
    )
    user_dir.mkdir(parents=True, exist_ok=True)
    real = user_dir / "episode-2026-01-01.md"
    real.write_text("ok")
    broken = user_dir / "episode-2026-01-02.md"
    target = tmp_path / "deleted-target"
    target.write_text("temp")
    broken.symlink_to(target)
    target.unlink()  # Now ``broken`` is a dangling symlink.

    inputs = _collect_scan_inputs(tmp_path)
    paths = {i.md_path for i in inputs}
    assert real.relative_to(tmp_path).as_posix() in paths
    # Dangling symlink was silently skipped.
    assert broken.relative_to(tmp_path).as_posix() not in paths


def test_collect_scan_inputs_raises_on_transient_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-ENOENT stat errors (EMFILE / EACCES / EIO) must propagate.

    Regression guard for the 2026-05-28 incident where FD exhaustion
    during a scan made every healthy md look "deleted" to reconcile().
    The fix in ``_collect_scan_inputs`` swallows only ``FileNotFoundError``
    and re-raises any other ``OSError`` so the reconciler never sees a
    partial scan.
    """
    user_dir = (
        tmp_path / "default_app" / "default_project" / "users" / "u1" / "episodes"
    )
    user_dir.mkdir(parents=True, exist_ok=True)
    real = user_dir / "episode-2026-01-01.md"
    real.write_text("ok")

    real_stat = Path.stat

    def boom_stat(self: Path, *args, **kwargs):  # type: ignore[no-untyped-def]
        # Only fail on the .md file — let glob / directory walks succeed.
        if self.suffix == ".md":
            raise OSError(24, "Too many open files")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", boom_stat)

    with pytest.raises(OSError) as exc_info:
        _collect_scan_inputs(tmp_path)
    # errno 24 = EMFILE on every POSIX system we care about.
    assert exc_info.value.errno == 24


async def test_run_loop_swallows_scan_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure in ``scan_once`` is logged but the loop keeps going."""
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    scanner = CascadeScanner(mr, _UNUSED_LEDGER, scan_interval_seconds=0.05)

    call_count = {"n": 0}
    second_call = asyncio.Event()

    async def fake_scan() -> list:  # type: ignore[type-arg]
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("simulated scanner failure")
        second_call.set()
        return []

    monkeypatch.setattr(scanner, "scan_once", fake_scan)
    await scanner.start()
    # Wait for the second call event with a generous ceiling — CI
    # runners can eat > 100 ms on the first iteration (asyncio startup
    # + logger.exception formatting), so a fixed sleep flakes. Event
    # returns as soon as convergence hits and stays bounded on failure;
    # suppress the timeout so the assertion below surfaces the count.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(second_call.wait(), timeout=5.0)
    await scanner.stop()
    assert call_count["n"] >= 2  # second call ran despite first throwing


def test_collect_scan_inputs_raises_on_unreadable_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable owner directory must abort the scan, not vanish from it."""
    base = tmp_path / "default_app" / "default_project" / "users"
    for owner in ("u1", "u2"):
        path = base / owner / "episodes"
        path.mkdir(parents=True, exist_ok=True)
        (path / "episode-2026-01-01.md").write_text("ok")

    blocked = base / "u2"
    real_scandir = os.scandir

    def deny(path: object):  # type: ignore[no-untyped-def]
        if Path(path) == blocked:
            raise PermissionError(13, "Permission denied", blocked)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", deny)

    with pytest.raises(PermissionError):
        _collect_scan_inputs(tmp_path)


def test_collect_scan_inputs_raises_when_directory_classification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DirEntry.is_dir() errors must not be swallowed by the walk."""
    base = tmp_path / "default_app" / "default_project" / "users" / "u1"
    episodes = base / "episodes"
    episodes.mkdir(parents=True)
    (episodes / "episode-2026-01-01.md").write_text("ok")
    blocked = base
    real_scandir = os.scandir

    class FailingEntry:
        name = "episodes"
        path = str(episodes)

        def is_dir(self, *, follow_symlinks: bool = True) -> bool:
            raise OSError(5, "Input/output error")

        def is_file(self, *, follow_symlinks: bool = True) -> bool:
            return False

    class FailingScan:
        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __iter__(self):  # type: ignore[no-untyped-def]
            yield FailingEntry()

    def fake_scandir(path: object):  # type: ignore[no-untyped-def]
        if Path(path) == blocked:
            return FailingScan()
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    with pytest.raises(OSError):
        _collect_scan_inputs(tmp_path)
