"""Filesystem watcher — emits cascade enqueue events on md changes.

watchdog's :class:`Observer` runs in its own native thread; the
event handler callback fires there too. We bridge those events back
onto the orchestrator's asyncio loop via
:func:`asyncio.run_coroutine_threadsafe` so every state-table write
goes through the same async repo as the scanner / CLI sync paths.

The handler is intentionally cheap: pattern-match the path against
the kind registry, then enqueue. The watcher does **not** read the
file content — that's the worker's job after :meth:`claim_one`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from watchdog.events import (
    DirCreatedEvent,
    DirDeletedEvent,
    DirModifiedEvent,
    DirMovedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
    FileSystemEvent,
    FileSystemEventHandler,
)
from watchdog.observers import Observer

from everos.core.observability.logging import get_logger
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.markdown import AgentSkillFrontmatter
from everos.infra.persistence.sqlite import MdChangeStateRepo

from .registry import KindSpec, match_kind

logger = get_logger(__name__)


class CascadeWatcher:
    """Bridge watchdog → md_change_state for the configured memory root.

    The watchdog observer is started on :meth:`start` and stopped on
    :meth:`stop`. Events outside the registered kind paths are silently
    ignored — DD-7 (single whitelist layer) keeps the watcher free of
    bespoke exclusion rules.
    """

    def __init__(
        self,
        memory_root: MemoryRoot,
        loop: asyncio.AbstractEventLoop,
        ledger: MdChangeStateRepo,
        on_md_change: Callable[[str], None] | None = None,
    ) -> None:
        self._memory_root = memory_root
        self._loop = loop
        # watchdog 7 batches events for a whole ``timeout`` window before it
        # hands them over (see ``DirectoryChangeReader.get_events`` in
        # ``watchdog/observers/winapi.py``), so the default 1 s would leave a
        # full second of stale rows behind every md change. 100 ms keeps the
        # index fresh without the observer spinning on an idle tree.
        self._observer = Observer(timeout=0.1)
        self._handler = _Handler(memory_root, loop, ledger, on_md_change)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        # The memory root is created lazily by other layers; watchdog
        # rejects non-existent paths so we ensure it exists here.
        self._memory_root.ensure()
        self._observer.schedule(
            self._handler,
            str(self._memory_root.root),
            recursive=True,
            # Unused open/close events from reads can fill inotify's queue
            # and crowd out actual markdown changes.
            event_filter=[
                FileCreatedEvent,
                FileDeletedEvent,
                FileModifiedEvent,
                FileMovedEvent,
                DirCreatedEvent,
                DirDeletedEvent,
                DirModifiedEvent,
                DirMovedEvent,
            ],
        )
        self._observer.start()
        self._started = True
        logger.info("cascade_watcher_started", root=str(self._memory_root.root))

    def stop(self) -> None:
        if not self._started:
            return
        self._observer.stop()
        self._observer.join(timeout=5)
        self._started = False
        logger.info("cascade_watcher_stopped")


class _Handler(FileSystemEventHandler):
    """Watchdog callback — fires in the watchdog thread."""

    def __init__(
        self,
        memory_root: MemoryRoot,
        loop: asyncio.AbstractEventLoop,
        ledger: MdChangeStateRepo,
        on_md_change: Callable[[str], None] | None = None,
    ) -> None:
        self._memory_root = memory_root
        self._loop = loop
        self._ledger = ledger
        self._on_md_change = on_md_change
        # Upserts for one path must commit in delivery order. Each one awaits
        # the database, so left concurrent the last committer wins and a stale
        # duplicate overwrites a newer row. Windows synthesises a ``created``
        # for every file under a freshly created parent directory, handing the
        # same file to this handler four or five times; on the soak box one of
        # those duplicates landed after an atomic save's ``added`` and put the
        # first write's mtime back on the row (1 run in 4).
        self._in_order = asyncio.Lock()

    def on_created(self, event: FileSystemEvent) -> None:
        self._enqueue(event.src_path, "added")

    def on_modified(self, event: FileSystemEvent) -> None:
        self._enqueue(event.src_path, "modified")

    def on_deleted(self, event: FileSystemEvent) -> None:
        # macOS FSEvents fires a synthetic deletion for the OLD inode
        # whenever ``os.replace`` overwrites an existing file — the path
        # itself is still present, now pointing at the new inode, and the
        # paired ``on_moved`` has already enqueued the dest as 'added'.
        # Propagating this false-positive 'deleted' drives the worker to
        # call ``delete_by_md_path`` and wipe LanceDB while md is fine.
        # The stat is on the watcher thread but cheap on APFS (~µs);
        # real unlinks still surface because the path is truly gone.
        if Path(event.src_path).exists():
            return
        self._enqueue(event.src_path, "deleted")

    def on_moved(self, event: FileSystemEvent) -> None:
        # A rename emits both a `moved` for the src and effectively a
        # `created` for the dest. We materialise both sides so the
        # state table tracks the source as deleted and the destination
        # as added.
        #
        # Symmetric to ``on_deleted``: stat src first. If the path still
        # exists (e.g. macOS reports a synthetic move for the old inode
        # of an atomic-replace pair, or a hardlink survives the rename
        # so the named path is still bound), the 'deleted' enqueue
        # would wipe LanceDB while the file is intact. Real renames
        # (src genuinely gone, dest the new home) keep both legs.
        if not Path(event.src_path).exists():
            self._enqueue(event.src_path, "deleted")
        if isinstance(event, (FileMovedEvent, DirMovedEvent)):
            self._enqueue(event.dest_path, "added")

    def _enqueue(self, raw_path: str, change_type: str) -> None:
        rel = _relative_to_root(self._memory_root.root, raw_path)
        if rel is None:
            return
        if self._on_md_change is not None and rel.endswith(".md"):
            self._loop.call_soon_threadsafe(self._on_md_change, rel)
        spec = match_kind(rel)
        if spec is None:
            # A skill's indexed content includes its immediate Markdown
            # references. Their events refresh the owning main file.
            path = Path(rel)
            references = AgentSkillFrontmatter.SKILL_REFERENCES_DIR_NAME
            if path.parent.name == references and path.suffix == ".md":
                skill_dir = path.parent.parent
            elif path.name == references:
                skill_dir = path.parent
            else:
                return
            rel = (skill_dir / AgentSkillFrontmatter.SKILL_MAIN_FILENAME).as_posix()
            spec = match_kind(rel)
            raw_path = str(self._memory_root.root / rel)
            if (
                spec is None
                or spec.name != "agent_skill"
                or not Path(raw_path).is_file()
            ):
                return
            change_type = "modified"
        # A late ``added`` / ``modified`` for a path that is already gone.
        # FSEvents coalesces and reorders: a create followed by an unlink
        # inside its latency window can deliver the modified leg last, and
        # letting it through would overwrite the ``deleted`` row and
        # resurrect a file that no longer exists (until the scanner's next
        # sweep notices). Disk is the truth; record what is actually there.
        if change_type != "deleted" and not Path(raw_path).exists():
            change_type = "deleted"
        mtime = _safe_mtime(raw_path)
        asyncio.run_coroutine_threadsafe(
            self._serialised(
                _enqueue_async(self._ledger, spec, rel, change_type, mtime)
            ),
            self._loop,
        )

    async def _serialised(self, upsert: Awaitable[None]) -> None:
        async with self._in_order:
            await upsert


async def _enqueue_async(
    ledger: MdChangeStateRepo,
    spec: KindSpec,
    rel: str,
    change_type: str,
    mtime: float,
) -> None:
    """Coroutine variant — runs on the orchestrator's event loop."""
    try:
        await ledger.upsert(
            rel,
            kind=spec.name,
            change_type=change_type,
            mtime=mtime,
        )
    except Exception as exc:
        logger.warning(
            "cascade_watcher_upsert_failed",
            md_path=rel,
            kind=spec.name,
            error=str(exc),
        )


def _relative_to_root(root: Path, raw: str) -> str | None:
    """Return ``raw`` relative to ``root`` using POSIX separators.

    watchdog reports absolute paths inside the watched root (``root`` is
    already resolved by ``MemoryRoot``), so the common case is a pure string
    operation and matches the scanner's key byte for byte. ``resolve()`` on
    Windows is two ``GetFinalPathNameByHandle`` opens plus a ``stat()`` per
    event, and a per-component walk when the path is already gone — about
    40 % of the worker threads' CPU under write load (py-spy on the 2 h
    soak). It is kept for the defensive case only: a textual path that is
    not under ``root`` (an external symlink surfacing inside the tree) or
    one carrying ``..`` segments. Known residue: if ``ReadDirectoryChangesW``
    reports a file by its 8.3 short name, the key differs from the
    scanner's long-name key until the next sweep reconciles it.

    ``None`` when the path is outside the memory root even after resolving.
    """
    path = Path(raw)
    if ".." not in path.parts:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return None


def _safe_mtime(raw: str) -> float:
    """Return mtime in seconds, falling back to 0.0 on stat failure."""
    try:
        return Path(raw).stat().st_mtime
    except OSError:
        return 0.0
