"""Periodic md tree scanner.

The watcher catches realtime events but misses:

- files created while the daemon was down,
- ``cp`` / external editors that move-replace and confuse inotify,
- WSL2 / network mounts where fsevents don't propagate.

The scanner closes those gaps by walking the memory root every
``scan_interval`` seconds (default 30s, ``[cascade] scan_interval_seconds``), matching
paths against the kind registry, reading prior state, and running the
pure :func:`reconcile` function to emit the upsert plan.

Walking happens off the event loop via ``asyncio.to_thread`` since
``pathlib.Path.rglob`` is sync; the prior-state fetch + upsert calls
stay async on the loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import os
import stat
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path, PurePosixPath

from sqlmodel import select

from everos.core.observability.logging import get_logger
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.sqlite import (
    MdChangeState,
    MdChangeStateRepo,
    session_scope,
)

from .models import ReconcileDecision, ScanInput
from .reconciler import PriorState, reconcile
from .registry import KIND_REGISTRY, match_kind

logger = get_logger(__name__)


class CascadeScanner:
    """Periodic walker — owns its asyncio task."""

    def __init__(
        self,
        memory_root: MemoryRoot,
        ledger: MdChangeStateRepo,
        *,
        scan_interval_seconds: float = 30.0,
    ) -> None:
        self._memory_root = memory_root
        self._ledger = ledger
        self._interval = scan_interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run_loop(), name="cascade-scanner")
        logger.info("cascade_scanner_started", interval=self._interval)

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stop.set()
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._task
        self._task = None
        logger.info("cascade_scanner_stopped")

    async def scan_once(
        self, *, kinds: set[str] | None = None
    ) -> list[ReconcileDecision]:
        """One scan + reconcile pass; returns the decisions that were
        upserted into :class:`MdChangeState`.

        Exposed so the CLI ``cascade sync`` command can trigger a sweep
        without owning a long-lived scanner task.

        Args:
            kinds: Restrict the walk to specific md kinds (e.g.
                ``{"agent_skill"}``). ``None`` — the default — walks
                every kind in :data:`KIND_REGISTRY`, matching the
                background scanner loop's behaviour.
        """
        scan_inputs = await asyncio.to_thread(
            _collect_scan_inputs, self._memory_root.root, kinds
        )
        state = await _load_state_snapshot(self._ledger)
        if kinds is not None:
            # reconcile() emits ``deleted`` for every state row missing
            # from the scan input — with a kind-scoped scan, the state
            # snapshot must be scoped too, or non-``kinds`` rows would
            # get spuriously deleted just because we didn't look at
            # them this sweep.
            state = {p: s for p, s in state.items() if s.kind in kinds}
        decisions = reconcile(scan_inputs, state)
        decisions = await asyncio.to_thread(
            _recheck_deletions, self._memory_root.root, decisions
        )
        for decision in decisions:
            await self._ledger.upsert(
                decision.md_path,
                kind=decision.kind,
                change_type=decision.change_type,
                mtime=decision.mtime,
            )
        if decisions:
            logger.info(
                "cascade_scanner_decisions",
                count=len(decisions),
                added=sum(1 for d in decisions if d.change_type == "added"),
                modified=sum(1 for d in decisions if d.change_type == "modified"),
                deleted=sum(1 for d in decisions if d.change_type == "deleted"),
            )
        return decisions

    async def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.scan_once()
            except Exception as exc:
                logger.exception("cascade_scanner_failed", error=str(exc))
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._interval)
            except TimeoutError:
                continue


def _collect_scan_inputs(root: Path, kinds: set[str] | None = None) -> list[ScanInput]:
    """Walk ``root`` once per registered kind, returning every match.

    ``kinds`` — when non-``None`` — restricts the walk to specs whose
    ``name`` appears in the set; other kinds' md files are neither
    stat'd nor emitted. Used by kind-scoped sync callers (e.g. Phase-3
    backfill) so their sweep doesn't touch queue state for unrelated
    kinds. The paired state-snapshot filter lives in :meth:`scan_once`
    (reconcile itself is kind-agnostic) — both sides must be scoped or
    reconcile would emit spurious ``deleted`` decisions for rows the
    scan simply chose not to look at.

    ``stat()`` failure mode discrimination is **load-bearing**: the
    reconciler treats "in state but not in scan" as a deletion signal,
    so if we silently drop a path here under a *transient* OS error,
    the next reconcile sweep will emit ``change_type='deleted'`` for
    that healthy md and the handler will wipe its LanceDB rows.

    Two errno classes:

    - :class:`FileNotFoundError` (ENOENT) — the file was unlinked
      between ``glob`` and ``stat``. This is a genuine deletion; drop
      from inputs so the reconciler emits ``deleted`` (correct).
    - any other :class:`OSError` (EMFILE / ENFILE — FD exhaustion,
      EACCES — perms, EIO — disk error, etc.) — we don't know whether
      the file is gone. **Raise** to abort the whole sweep; the
      ``_run_loop`` outer ``try / except Exception`` catches and logs
      it, and we retry on the next interval. A partial scan is worse
      than no scan, because the reconciler can't tell the difference.

    Symptom this guards against (observed 2026-05-28 on LoCoMo
    benchmark conv_2): a search-time FD exhaustion bled into the
    concurrent scanner sweep, and 8 healthy md files got marked
    ``change_type=deleted, status=done`` with their LanceDB rows
    cleared — single-direction data loss until external intervention.
    """
    patterns = [
        spec.path_glob()
        for spec in KIND_REGISTRY
        if kinds is None or spec.name in kinds
    ]
    inputs: list[ScanInput] = []
    for absolute in _walk_files(root, patterns):
        try:
            rel = absolute.relative_to(root).as_posix()
        except ValueError:
            continue
        spec = match_kind(rel)
        if spec is None or (kinds is not None and spec.name not in kinds):
            continue
        try:
            mtime = absolute.stat().st_mtime
        except FileNotFoundError:
            # Race between the walk and stat; treat as a genuine deletion
            # by leaving this path out of inputs.
            continue
        # Any other OSError (EMFILE / EACCES / EIO ...) — propagate.
        # Partial inputs would trigger spurious deletes in reconcile().
        inputs.append(ScanInput(md_path=rel, mtime=mtime, kind=spec.name))
    return inputs


def _walk_files(root: Path, patterns: Sequence[str]) -> Iterator[Path]:
    """Walk only directories a scan pattern can reach, raising on access errors.

    ``Path.glob`` silences both directory enumeration failures and
    ``DirEntry.is_dir()`` failures: an unreadable or unclassifiable directory
    is simply absent from the result.  A partial scan then looks like a
    complete one, and rebuild can report success after dropping the index.
    This uses an explicit bounded-depth scandir walk so both errors propagate.

    The registry patterns are fixed-depth.  Pruning directories that cannot be
    a prefix of any pattern keeps the walk from descending into unrelated
    trees; a future recursive pattern is rejected rather than silently losing
    that safety.
    """

    pattern_parts = [PurePosixPath(pattern).parts for pattern in patterns]
    if any("**" in parts for parts in pattern_parts):
        raise ValueError("recursive scan patterns are not supported")
    allowed_prefixes: set[tuple[str, ...]] = set()
    for parts in pattern_parts:
        for end in range(1, len(parts)):
            allowed_prefixes.add(parts[:end])

    def _could_match(parts: tuple[str, ...]) -> bool:
        return any(
            len(prefix) == len(parts)
            and all(
                fnmatch.fnmatchcase(part, pattern)
                for part, pattern in zip(parts, prefix, strict=True)
            )
            for prefix in allowed_prefixes
        )

    def _walk(directory: Path, relative: tuple[str, ...]) -> Iterator[Path]:
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    is_dir = entry.is_dir(follow_symlinks=True)
                except FileNotFoundError:
                    continue
                if is_dir:
                    child_parts = (*relative, entry.name)
                    if _could_match(child_parts):
                        yield from _walk(Path(entry.path), child_parts)
                    continue
                try:
                    is_file = entry.is_file(follow_symlinks=True)
                except FileNotFoundError:
                    continue
                if is_file:
                    yield Path(entry.path)

    yield from _walk(root, ())


def _recheck_deletions(
    root: Path, decisions: list[ReconcileDecision]
) -> list[ReconcileDecision]:
    """Downgrade a tombstone when the file is present at decision time.

    The walk runs in a thread while the watcher and other writers keep the
    root changing. An editor that replaces a file by rename can hide it for
    the duration of the walk; the watcher's upsert for the landed file then
    reaches the state snapshot before reconcile runs, so a path that is on
    disk right now looks "in state, not on disk". Upserting that as
    ``deleted`` hands the worker the file's real mtime, and the reconciler
    trusts the resulting ``done/deleted`` row forever (#544).

    Re-stat only the would-be deletions. A path that exists is emitted as
    ``modified`` with its current mtime instead; a path that is still gone
    keeps the deletion. A non-ENOENT stat error aborts the sweep, matching
    :func:`_collect_scan_inputs`' all-or-nothing rule.
    """
    checked: list[ReconcileDecision] = []
    for decision in decisions:
        if decision.change_type != "deleted":
            checked.append(decision)
            continue
        path = root / decision.md_path
        try:
            info = path.stat()
        except FileNotFoundError:
            checked.append(decision)
            continue
        except OSError:
            raise
        if not stat.S_ISREG(info.st_mode):
            checked.append(decision)
            continue
        mtime = info.st_mtime
        checked.append(
            ReconcileDecision(
                md_path=decision.md_path,
                kind=decision.kind,
                change_type="modified",
                mtime=mtime,
            )
        )
    return checked


async def _load_state_snapshot(ledger: MdChangeStateRepo) -> dict[str, PriorState]:
    """Project every row in ``md_change_state`` into :class:`PriorState`."""
    async with session_scope(ledger.session_factory) as s:
        rows: Iterable[MdChangeState] = (
            (await s.execute(select(MdChangeState))).scalars().all()
        )
        return {
            row.md_path: PriorState(
                md_path=row.md_path,
                kind=row.kind,
                mtime=row.mtime,
                status=row.status,
                change_type=row.change_type,
                retryable=row.retryable,
                retry_count=row.retry_count,
            )
            for row in rows
        }
