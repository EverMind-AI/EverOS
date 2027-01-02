"""The extraction tasks a memorize call hands off, kept alive past the request."""

from __future__ import annotations

__all__ = ["ExtractionSupervisor", "FinishedMemcells"]

import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any

from everos.core.errors import SessionBusyError
from everos.core.observability.logging import get_logger
from everos.memory.ports import Scope, all_of, eq

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection, Coroutine, Iterator

    from everos.memory.ports import EpisodeIndex, EpisodeStore, MemcellStore

logger = get_logger("everos.service.memory")

_SUCCEEDED_KEPT = 10_000
"""How many memcells that extracted cleanly :meth:`ExtractionSupervisor.accounted_for`
remembers. It only has to outlast the episode index's lag (the cascade's
delay, seconds); older memcells are found in the index.

ponytail: a fixed count, not a time; at 15 memcells a second it still spans
ten minutes."""


class ExtractionSupervisor:
    """Owns the extraction tasks that may outlive their request.

    A request whose client went away is cancelled while its extraction
    runs; the memcell is already committed, so the extraction must finish.
    ``supervise`` keeps the task referenced until it ends and retrieves its
    outcome: a failure is logged with the memcell ids (it is not retried
    here -- the pipelines write markdown and emit events and are not
    idempotent, the same reason the async queue does not retry a failed
    delivery), and ``drain`` lets shutdown wait for what is still running
    instead of dropping it.

    A memory deletion is supervised the same way (``label`` names it in the
    logs): one cut short by a disconnect would leave a scope half deleted.
    """

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()
        self._task_spaces: dict[asyncio.Task[Any], tuple[str, str] | None] = {}
        self._running: Counter[str] = Counter()
        self._succeeded: dict[str, None] = {}  # insertion-ordered set
        self._preparing: Counter[tuple[str, str]] = Counter()
        self._delete_blocked: set[tuple[str, str]] = set()
        self._delete_changed = asyncio.Event()

    @asynccontextmanager
    async def prepare(self, space: tuple[str, str]) -> AsyncIterator[None]:
        """Enter one cut, waiting for a deletion of the same app/project.

        Other app/project spaces keep running: only the space this cut writes
        to is fenced.
        """
        while space in self._delete_blocked:
            self._delete_changed.clear()
            await self._delete_changed.wait()
        self._preparing[space] += 1
        try:
            yield
        finally:
            self._preparing[space] -= 1
            if not self._preparing[space]:
                del self._preparing[space]

    @contextmanager
    def fence_delete(self, space: tuple[str, str]) -> Iterator[None]:
        """Block cuts in one app/project while its deletion runs.

        Cuts already inside ``prepare`` or a deletion already running in the
        same space refuse; deletions of unrelated spaces are independent.
        """
        if self._preparing.get(space) or space in self._delete_blocked:
            raise SessionBusyError("memory work is running; nothing was deleted")
        self._delete_blocked.add(space)
        try:
            yield
        finally:
            self._delete_blocked.discard(space)
            self._delete_changed.set()

    def accounted_for(self, memcell_ids: Collection[str]) -> set[str]:
        """Of ``memcell_ids``, those extracting now or recently extracted here.

        Recently: among the last ``_SUCCEEDED_KEPT`` that finished without
        an error in this process.
        """
        return {m for m in memcell_ids if m in self._running or m in self._succeeded}

    def supervise[T](
        self,
        coro: Coroutine[Any, Any, T],
        *,
        session_id: str | None,
        memcell_ids: list[str],
        label: str = "memorize_extraction",
        expected: tuple[type[BaseException], ...] = (),
        space: tuple[str, str] | None = None,
    ) -> asyncio.Task[T]:
        """Run ``coro`` as a task that outlives its caller.

        A failure is logged as ``<label>_failed`` unless it is one of
        ``expected`` (an answer the caller reports itself).

        ``space`` is the ``(app_id, project_id)`` a scoped :meth:`drain` waits
        for; ``None`` is waited for by shutdown (and an unscoped drain) only.
        """
        task: asyncio.Task[T] = asyncio.ensure_future(coro)
        self._tasks.add(task)
        self._task_spaces[task] = space
        self._running.update(memcell_ids)

        def _done(t: asyncio.Task[T]) -> None:
            self._tasks.discard(t)
            self._task_spaces.pop(t, None)
            self._running.subtract(memcell_ids)
            self._running = +self._running  # drop the ids no task holds
            if not t.cancelled() and t.exception() is None:
                self._succeeded.update(dict.fromkeys(memcell_ids))
                while len(self._succeeded) > _SUCCEEDED_KEPT:
                    del self._succeeded[next(iter(self._succeeded))]
            if t.cancelled():
                logger.error(
                    f"{label}_cancelled",
                    session_id=session_id,
                    memcell_ids=memcell_ids,
                )
                return
            exc = t.exception()
            if exc is not None and not isinstance(exc, expected):
                logger.error(
                    f"{label}_failed",
                    session_id=session_id,
                    memcell_ids=memcell_ids,
                    error=f"{type(exc).__name__}: {exc}",
                )

        task.add_done_callback(_done)
        return task

    @property
    def in_flight(self) -> int:
        return len(self._tasks)

    async def drain(
        self,
        wait_seconds: float,
        *,
        exclude_current: bool = False,
        space: tuple[str, str] | None = None,
    ) -> int:
        """Wait up to ``wait_seconds`` for running tasks; return what is left.

        With ``space``, only tasks belonging to that ``(app_id, project_id)``
        count as in flight. Without it, every supervised task counts.
        """
        current = asyncio.current_task() if exclude_current else None
        pending = {
            t
            for t in self._tasks
            if t is not current
            and not t.done()
            and (space is None or self._task_spaces.get(t) == space)
        }
        if pending:
            await asyncio.wait(pending, timeout=wait_seconds)
        return sum(
            1
            for t in self._tasks
            if t is not current
            and not t.done()
            and (space is None or self._task_spaces.get(t) == space)
        )

    async def shutdown(self, wait_seconds: float) -> None:
        """:meth:`drain` for shutdown: log what runs, and what is abandoned."""
        running = self.in_flight
        if not running:
            return
        logger.info("memorize_extractions_draining", in_flight=running)
        left = await self.drain(wait_seconds)
        if left:
            logger.error(
                "memorize_extractions_abandoned",
                in_flight=left,
                waited_seconds=wait_seconds,
            )


class FinishedMemcells:
    """Which memcells a resend of their messages may be dropped for (#609).

    Finished means the memcell gets its episode without the resend: its
    extraction still runs in this process or extracted cleanly here lately
    (:meth:`ExtractionSupervisor.accounted_for`), or an episode with the
    memcell as parent is indexed (one a previous process extracted). Anything
    else -- a memcell a crash or an abandoned shutdown left without one, or
    whose extraction failed -- is not, and its messages are cut again: an
    extra memcell beats losing them.

    The one place that decides it; a delivery state kept on the memcell
    (#516) replaces it.

    ponytail: after a restart the index is the only record, and it trails the
    markdown by the cascade's delay: a memcell extracted just before a crash
    and replayed before the restarted cascade indexed its episode is cut again
    (a duplicate, as before #609). The delivery state of #516 closes it.
    """

    def __init__(
        self,
        extractions: ExtractionSupervisor,
        episodes: EpisodeIndex,
        episode_store: EpisodeStore,
        memcells: MemcellStore,
    ) -> None:
        self._extractions = extractions
        self._episodes = episodes
        self._episode_store = episode_store
        self._memcells = memcells

    async def __call__(self, memcell_ids: Collection[str]) -> set[str]:
        finished = self._extractions.accounted_for(memcell_ids)
        # A row still pending belongs to the resume path: drop the resend so
        # it cannot cut a second memcell; the startup scan owns the replay.
        states = await self._memcells.delivery_states(list(memcell_ids))
        finished |= {
            mid for mid, state in states.items() if state in {"pending", "done"}
        }
        for memcell_id in set(memcell_ids) - finished:
            parent = all_of(eq("parent_type", "memcell"), eq("parent_id", memcell_id))
            if await self._episodes.find(parent, limit=1):
                finished.add(memcell_id)
        # The index trails markdown.  Before cutting a resend again, check the
        # authoritative markdown: a partial extraction (or a crash after the
        # write but before the index caught up) must not be retried into a
        # second cell.  The agent case has its own completion stamp.
        remaining = set(memcell_ids) - finished
        if not remaining:
            return finished
        for row in await self._memcells.find_by_ids(list(remaining)):
            # Test doubles and older stores may hand back a domain cell rather
            # than the persistence row; the delivery query already covered them.
            if not hasattr(row, "sender_ids_json"):
                continue
            if getattr(row, "case_extracted_at", None) is not None:
                finished.add(row.memcell_id)
                continue
            for sender in json.loads(row.sender_ids_json):
                scope = Scope(
                    app_id=row.app_id,
                    project_id=row.project_id,
                    owner_id=sender,
                    owner_type="user",
                )
                if await self._episode_store.has_parent(scope, row.memcell_id):
                    finished.add(row.memcell_id)
                    break
        return finished
