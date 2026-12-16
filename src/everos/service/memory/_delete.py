"""The memory deletion use case behind ``POST /memory/delete``.

Five scopes, one shape: delete the source first, then the memories made
from it, then their index rows.

* only ``session_id`` -- the conversation everywhere: refused (503, nothing
  deleted) while the session has queued work or an ``add()`` holds it past
  ``delete_wait_seconds``; otherwise, under the session's memorize lock, its
  memcells, buffers and status go in one transaction, then every owner the
  memcells name loses that session's entries.
* ``user_id`` / ``agent_id`` with ``session_id`` -- that owner's entries of
  the session; the conversation stays.
* ``user_id`` / ``agent_id`` alone -- the owner's whole directory, the name
  it went by, its clusters and (for a user) its Reflection reports.

``POST /memory/delete_by_ids`` deletes single episodes by memory id, with
what was merged into them, their facts, and their cluster membership (see
:meth:`Deleter.delete_by_ids`).

Once anything is deleted, a failure is reported as incomplete (500): the
same request finishes the job. Index erasure is best-effort (the markdown
is gone; the cascade catches up).

Deletions with a session ID remove its input log before removing memories.
"""

from __future__ import annotations

__all__ = ["DeleteResult", "Deleter"]

import re
from collections.abc import Awaitable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

from everos.core.errors import (
    DeletionIncompleteError,
    PathTraversalError,
    SessionBusyError,
)
from everos.core.failpoints import failpoint
from everos.core.locks import LOCKS, session_key
from everos.core.observability.logging import get_logger
from everos.memory import user_cluster_lock
from everos.memory.models import Episode
from everos.memory.ports import MemoryRef, Scope, SessionKey

if TYPE_CHECKING:
    from everos.config import MemorizeSettings
    from everos.infra.memtrace import MemTraceTracker
    from everos.memory.deps import Stores
    from everos.memory.ports import IndexEraser, OwnerType
    from everos.service.memory._input_log import InputLogWriter

logger = get_logger("everos.service.memory")

_QUEUED = "queued work for this session; nothing was deleted, retry later"
_LOCKED = "session is busy; nothing was deleted, retry later"
_MEMORY_ID = re.compile(r"(?P<owner>.+)_(?P<entry>ep_\d{8}_\d+)")
_PREVIEW_CAP = 5
"""A cluster's preview length, as everalgo clustering keeps it (``preview_cap``
default, everalgo-clustering 0.2.1 ``clustering/algorithm.py:41``)."""

type Removed = Mapping[str, Sequence[MemoryRef]]
"""The entries one owner lost, by index table."""


@dataclass(frozen=True)
class DeleteResult:
    """What a deletion did.

    Attributes:
        filters: The scope fields the request set (``user_id`` /
            ``agent_id`` / ``session_id``).
        count: Memories removed from markdown.
    """

    filters: list[str]
    count: int


class Deleter:
    """Deletes memories by owner, by session, or both.

    Args:
        stores: Write-side stores.
        eraser: Removes the deleted entries' index rows.
        settings: ``[memorize]`` (``delete_wait_seconds``).
        input_log: Removes the raw input for deletions with a session ID.
    """

    def __init__(
        self,
        *,
        stores: Stores,
        eraser: IndexEraser,
        settings: MemorizeSettings,
        memtrace_tracker: MemTraceTracker | None = None,
        input_log: InputLogWriter | None = None,
    ) -> None:
        self._stores = stores
        self._eraser = eraser
        self._wait = settings.delete_wait_seconds
        self._memtrace_tracker = memtrace_tracker
        self._input_log = input_log

    async def delete(
        self,
        *,
        app_id: str,
        project_id: str,
        user_id: str | None,
        agent_id: str | None,
        session_id: str | None,
    ) -> DeleteResult:
        """Delete one scope; at least one of the three ids is set."""
        removed: list[tuple[Scope, Removed]] = []
        if user_id is None and agent_id is None:
            if session_id is None:
                raise ValueError("a deletion needs user_id, agent_id or session_id")
            session = SessionKey(app_id, project_id, session_id)
            removed = await self._session(session)
            count = await self._erase(removed)
            filters = ["session_id"]
        else:
            owner_type: OwnerType = "user" if user_id is not None else "agent"
            scope = Scope(
                app_id=app_id,
                project_id=project_id,
                owner_id=user_id or agent_id or "",
                owner_type=owner_type,
            )
            filters = [f"{owner_type}_id"]
            owner_id = user_id or agent_id or ""
            if session_id is None:
                # Serialise with resume: resume loads the payload under the
                # session lock, then writes it; an owner delete landing in
                # between would leave the deleted owner's episode behind.
                sessions = await self._sessions_with_owner(
                    app_id=app_id, project_id=project_id, owner_id=owner_id
                )
                async with AsyncExitStack() as stack:
                    await self._hold_sessions(
                        stack, app_id=app_id, project_id=project_id, sessions=sessions
                    )
                    await self._delete_owner_input_log(
                        app_id=app_id,
                        project_id=project_id,
                        owner_id=owner_id,
                        session_id=None,
                    )
                    await _incomplete(
                        self._stores.memcell.remove_owner(
                            app_id=app_id,
                            project_id=project_id,
                            owner_id=owner_id,
                        )
                    )
                    await self._remove_buffered_owner(
                        app_id=app_id, project_id=project_id, owner_id=owner_id
                    )
                    count = await self._owner(scope)
            else:
                await self._delete_owner_input_log(
                    app_id=app_id,
                    project_id=project_id,
                    owner_id=owner_id,
                    session_id=session_id,
                )
                await _incomplete(
                    self._stores.memcell.remove_owner(
                        app_id=app_id,
                        project_id=project_id,
                        owner_id=owner_id,
                        session_id=session_id,
                    )
                )
                await self._remove_buffered_owner(
                    app_id=app_id,
                    project_id=project_id,
                    owner_id=owner_id,
                    session_id=session_id,
                )
                removed = [
                    (scope, await _incomplete(self._remove_session(scope, session_id)))
                ]
                count = await self._erase(removed)
                filters.append("session_id")
        if self._memtrace_tracker is not None:
            await _incomplete(
                self._memtrace_tracker.forget(
                    app_id=app_id,
                    project_id=project_id,
                    owner_id=user_id or agent_id,
                    session_id=session_id,
                    memory_ids=frozenset(
                        ref.id
                        for _, tables in removed
                        for refs in tables.values()
                        for ref in refs
                    ),
                )
            )
        logger.info(
            "memory_deleted",
            app_id=app_id,
            project_id=project_id,
            filters=filters,
            count=count,
        )
        return DeleteResult(filters=filters, count=count)

    async def _sessions_with_owner(
        self, *, app_id: str, project_id: str, owner_id: str
    ) -> list[str]:
        """Sessions with an unfinished memcell that still names the owner."""
        found: set[str] = set()
        for a, p, session_id in await self._stores.memcell.pending_sessions():
            if (a, p) != (app_id, project_id):
                continue
            rows = await self._stores.memcell.find_pending_with_payload(
                session_id, app_id=a, project_id=p
            )
            for _, cell in rows:
                if any(
                    getattr(item, "sender_id", None) == owner_id
                    for item in getattr(cell, "items", ())
                ):
                    found.add(session_id)
                    break
        return sorted(found)

    async def _hold_sessions(
        self,
        stack: AsyncExitStack,
        *,
        app_id: str,
        project_id: str,
        sessions: Sequence[str],
    ) -> None:
        """Hold each session's memorize lock until ``stack`` closes."""
        for session_id in sessions:
            key = session_key(app_id, project_id, session_id)
            try:
                await stack.enter_async_context(
                    LOCKS.hold("session", key, max_wait=self._wait)
                )
            except TimeoutError:
                raise SessionBusyError(_LOCKED) from None

    async def _delete_owner_input_log(
        self,
        *,
        app_id: str,
        project_id: str,
        owner_id: str,
        session_id: str | None,
    ) -> None:
        """Remove one owner's raw lines before removing their memories."""
        if self._input_log is None:
            return
        try:
            await self._input_log.delete_owner(
                app_id=app_id,
                project_id=project_id,
                owner_id=owner_id,
                session_id=session_id,
            )
        except Exception as exc:
            raise DeletionIncompleteError(
                "input log cleanup failed; resend the deletion"
            ) from exc

    async def _remove_buffered_owner(
        self,
        *,
        app_id: str,
        project_id: str,
        owner_id: str,
        session_id: str | None = None,
    ) -> None:
        """Drop the owner's buffered input before it can be cut back in."""
        try:
            await self._stores.session_buffer.remove_owner(
                app_id=app_id,
                project_id=project_id,
                owner_id=owner_id,
                session_id=session_id,
            )
        except Exception as exc:
            raise DeletionIncompleteError(
                "buffer cleanup failed; resend the deletion"
            ) from exc

    async def _delete_input_log(self, session: SessionKey) -> None:
        """Remove raw input first so a crash cannot leave it behind."""
        if self._input_log is None:
            return
        try:
            await self._input_log.delete_session(
                app_id=session.app_id,
                project_id=session.project_id,
                session_id=session.session_id,
            )
        except Exception as exc:
            raise DeletionIncompleteError(
                "input log cleanup failed; resend the deletion"
            ) from exc

    async def _erase(self, deleted: Sequence[tuple[Scope, Removed]]) -> int:
        """Remove the deleted entries' index rows; how many entries."""
        failpoint("delete.before_index_erase")
        for scope, removed in deleted:
            await self._eraser.erase(scope, removed)
        return sum(len(refs) for _, removed in deleted for refs in removed.values())

    async def _session(self, session: SessionKey) -> list[tuple[Scope, Removed]]:
        """Delete one conversation everywhere, under its memorize lock."""
        inbox = self._stores.memorize_inbox
        if await inbox.count_pending(session):
            raise SessionBusyError(_QUEUED)
        key = session_key(session.app_id, session.project_id, session.session_id)
        try:
            async with LOCKS.hold("session", key, max_wait=self._wait):
                # A request queued while this one waited for the lock.
                if await inbox.count_pending(session):
                    raise SessionBusyError(_QUEUED)
                return await _incomplete(self._purge_session(session))
        except TimeoutError:  # only the wait for the lock raises it here
            raise SessionBusyError(_LOCKED) from None

    async def _purge_session(self, session: SessionKey) -> list[tuple[Scope, Removed]]:
        await self._delete_input_log(session)
        records = await self._stores.session_purge.purge(session)
        failpoint("delete.after_sqlite")
        senders = dict.fromkeys(s for record in records for s in record.sender_ids)
        # A sender's memories live under users/ or agents/ (the assistant side
        # of an agent trajectory); trying both costs a scan of a missing dir.
        owners = [
            Scope(
                app_id=session.app_id,
                project_id=session.project_id,
                owner_id=sender,
                owner_type=owner_type,
            )
            for sender in senders
            for owner_type in ("user", "agent")
        ] or await self._stores.owner_dir.owners_with_session(
            session.app_id, session.project_id, session.session_id
        )
        if not records:
            # On retry, both the memcells and some owners' markdown may be
            # gone already. Include their clusters to finish member cleanup.
            cluster_owners = await self._stores.cluster.list_distinct_owners()
            owners.extend(
                owner
                for owner in cluster_owners
                if owner.app_id == session.app_id
                and owner.project_id == session.project_id
                and owner.owner_type == "user"
            )
            owners = list(dict.fromkeys(owners))
        deleted: list[tuple[Scope, Removed]] = []
        for scope in owners:
            deleted.append(
                (scope, await self._remove_session(scope, session.session_id))
            )
            failpoint("delete.after_first_rewrite")
        return deleted

    async def _remove_session(self, scope: Scope, session_id: str) -> Removed:
        stores = self._stores
        if scope.owner_type == "agent":
            return {
                "agent_case": await stores.agent_case.remove_session(scope, session_id)
            }
        removed = {
            "episode": await stores.episode.remove_session(scope, session_id),
            "atomic_fact": await stores.atomic_fact.remove_session(scope, session_id),
        }
        # Scan this owner's clusters even when a retry removed no new entries.
        # A previous attempt may have stopped after rewriting the markdown.
        clusters = await stores.cluster.list_for_owner(scope, "user_memory")
        await self._prune_clusters(
            scope, {c.id for c in clusters}, {r.entry_id for r in removed["episode"]}
        )
        return removed

    async def _owner(self, scope: Scope) -> int:
        """Delete the owner's directory, name, clusters and reports; the count."""
        stores = self._stores
        try:
            deletion = await stores.owner_dir.delete(scope)
        except PathTraversalError:
            raise  # refused before anything moved
        except Exception as exc:
            raise DeletionIncompleteError(str(exc)) from exc
        await _incomplete(
            stores.sender_name.delete(scope.app_id, scope.project_id, scope.owner_id)
        )
        if scope.owner_type == "user":
            async with user_cluster_lock(
                scope.app_id, scope.project_id, scope.owner_id
            ):
                await _incomplete(stores.cluster.delete_for_owner(scope, "user_memory"))
                await _incomplete(stores.reflection_report.delete_for_owner(scope))
            tables = ["user_profile"]
        else:
            await _incomplete(stores.cluster.delete_for_owner(scope, "agent_case"))
            tables = ["agent_skill"]
        failpoint("delete.before_index_erase")
        await self._eraser.erase(scope, deletion.refs)
        await self._eraser.erase_owner(scope, tables)
        return deletion.count

    # ── by id ────────────────────────────────────────────────────────────

    async def delete_by_ids(
        self,
        *,
        app_id: str,
        project_id: str,
        memory_type: str,
        ids: Sequence[str],
        reason_code: str | None,
        note: str | None,
        user_id: str | None = None,
    ) -> int:
        """Delete episodes by memory id (``<owner_id>_<entry_id>``).

        Per owner, in this order (each step is safe to redo, so the same
        request finishes a deletion a crash cut short):

        1. the requested entries, under the owner lock -- the barrier: a
           Reflection finish marks sources only while the merged episode is
           in md, so none can be marked after this;
        2. what was merged into them, transitively (read from the merge
           marks, so it still works on a resend after step 1);
        3. the atomic facts of all of those;
        4. those episodes out of their clusters, under the clustering lock;
        5. their index rows, then their trace exports;
        6. the merge marks keyed by them, needed on a resend of steps 2-5.

        ``user_id`` optionally restricts deletion to that exact owner; other
        owners' ids are treated as absent. Returns the number of requested
        episodes removed, excluding cascade-only removals. ``note`` is never logged.
        """
        if memory_type != "episode":
            raise ValueError(f"unsupported memory_type {memory_type!r}")
        by_owner: dict[str, list[str]] = {}
        for memory_id in dict.fromkeys(ids):
            owner_id, entry_id = _split_memory_id(memory_id)
            if user_id is not None and owner_id != user_id:
                continue
            by_owner.setdefault(owner_id, []).append(entry_id)
        hit: list[str] = []
        for owner_id, entry_ids in by_owner.items():
            scope = Scope(
                app_id=app_id,
                project_id=project_id,
                owner_id=owner_id,
                owner_type="user",
            )
            removed = await _incomplete(self._delete_episodes(scope, entry_ids))
            hit += [f"{owner_id}_{e}" for e in removed]
        logger.info(
            "memory_delete_by_ids",
            app_id=app_id,
            project_id=project_id,
            reason=reason_code,
            hit=hit,
            skipped=[m for m in dict.fromkeys(ids) if m not in set(hit)],
        )
        return len(hit)

    async def _delete_episodes(self, scope: Scope, targets: Sequence[str]) -> list[str]:
        """Steps 1-6 for one owner; the requested entries that were in md."""
        episodes, facts = self._stores.episode, self._stores.atomic_fact
        requested = set(targets)
        first = await episodes.remove(scope, requested)
        failpoint("by_ids.after_step1")
        closure = set(requested)
        frontier = set(requested)
        while frontier:
            frontier = await episodes.merged_into(scope, frontier) - closure
            closure |= frontier
        merged = await episodes.remove(scope, closure - requested)
        fact_refs = await facts.remove_by_parents(scope, closure)
        failpoint("by_ids.after_step3")
        await self._detach_from_clusters(scope, closure)
        await self._eraser.erase(
            scope, {"episode": [*first, *merged], "atomic_fact": fact_refs}
        )
        # Invalidate searches that started while the index still held the rows.
        if self._memtrace_tracker is not None:
            await self._memtrace_tracker.forget(
                app_id=scope.app_id,
                project_id=scope.project_id,
                owner_id=scope.owner_id,
                memory_ids=frozenset(
                    [f"{scope.owner_id}_{entry_id}" for entry_id in closure]
                    + [ref.id for ref in fact_refs]
                ),
                match_partition=False,
            )
        failpoint("by_ids.after_step5")
        await episodes.clear_deprecations(scope, closure)
        return [ref.entry_id for ref in first]

    async def _detach_from_clusters(self, scope: Scope, gone: set[str]) -> None:
        """Take ``gone`` out of their clusters.

        The reverse lookup and the membership rewrite both happen under the
        owner's clustering lock. A clustering pass may have checked that the
        episode was alive before step 1 removed its markdown and may still be
        waiting to commit a cluster; looking up outside the lock would miss
        that cluster and leave the deleted episode in it.
        """
        await self._prune_clusters(scope, set(), gone)

    async def _prune_clusters(
        self, scope: Scope, cluster_ids: set[str], gone: set[str]
    ) -> None:
        """Reconcile membership with markdown, under the owner's clustering lock.

        ``cluster_ids`` may carry clusters found by a caller's retry scan;
        ``gone`` is re-resolved here so a cluster committed after that scan is
        included. Every writer of one owner's clusters holds the same lock, so
        the member list cannot move between the lookup and the rewrite.
        """
        clusters = self._stores.cluster
        async with user_cluster_lock(scope.app_id, scope.project_id, scope.owner_id):
            for entry_id in sorted(gone):
                found = await clusters.find_cluster_for_member(
                    scope, "episode", entry_id
                )
                if found is not None:
                    cluster_ids.add(found)
            for cluster_id in sorted(cluster_ids):
                ids = [m for m, _ in await clusters.members(cluster_id)]
                alive = await self._alive(scope, ids)
                await self._restamp(cluster_id, ids, alive, gone)

    async def _alive(self, scope: Scope, ids: Sequence[str]) -> dict[str, Episode]:
        stored = await self._stores.episode.read_many(scope, ids)
        return {s.ref.entry_id: s.item for s in stored}

    async def _restamp(
        self,
        cluster_id: str,
        ids: Sequence[str],
        alive: Mapping[str, Episode],
        gone: set[str],
    ) -> None:
        left = [alive[m] for m in ids if m not in gone and m in alive]
        clusters = self._stores.cluster
        if not left:
            await clusters.delete(cluster_id)
            return
        kept = {m for m in ids if m not in gone and m in alive}
        newest = sorted(left, key=lambda e: e.timestamp)[-_PREVIEW_CAP:]
        await clusters.detach(
            cluster_id,
            [m for m in ids if m not in kept],
            count=len(left),
            last_ts=max(e.timestamp for e in left),
            preview=[e.episode for e in newest],
        )


def _split_memory_id(memory_id: str) -> tuple[str, str]:
    """``<owner_id>_<entry_id>`` -> ``(owner_id, entry_id)`` (validated upstream)."""
    match = _MEMORY_ID.fullmatch(memory_id)
    if match is None:
        raise ValueError(f"not an episode memory id: {memory_id!r}")
    return match["owner"], match["entry"]


async def _incomplete[T](step: Awaitable[T]) -> T:
    """Await a step taken after the deletion began; a failure is incomplete."""
    try:
        return await step
    except (SessionBusyError, DeletionIncompleteError):
        raise
    except Exception as exc:
        raise DeletionIncompleteError(str(exc)) from exc
