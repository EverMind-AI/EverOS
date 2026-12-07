"""Repository for ``memorize_inbox`` — the async memorize queue.

Bound to the session factory it is built with.

Exposes the queue primitives the worker and the route need:

- :meth:`claim_next` — smallest-id ``queued`` row outside the sessions in
  flight, flipped to ``processing``.
- :meth:`mark` — land a row in a new status (attempt / error bookkeeping).
- :meth:`count_pending` — cap checks (one session, or all).
- :meth:`requeue_processing` — startup crash recovery.
- :meth:`fail_abandoned` — the stuck-row sweep.
- :meth:`purge_expired` — retention sweep.
- :meth:`trim_failed_payloads` — bound the bodies failed rows keep.
- :meth:`list_tasks` — ``GET /tasks`` (filter by session / status, paged).
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Collection
from typing import Any

from sqlalchemy import LargeBinary, cast, delete, func, select, text, update

from everos.infra.persistence.sqlite._base.repository import RepoBase
from everos.infra.persistence.sqlite._base.session import session_scope
from everos.memory.ports import LOST_STATUS_WRITE, REPLAYS_EXHAUSTED_PREFIX

from .._tables import MemorizeInbox

PENDING_STATUSES: tuple[str, ...] = ("queued", "processing")

DISCARDED_BY_DELETE = "discarded by owner deletion; do not resend"


def replays_exhausted(n: int) -> str:
    return f"{REPLAYS_EXHAUSTED_PREFIX}{n} times without finishing; giving up"


# Joins (app_id, project_id, session_id) into one comparable key in SQL.
_SCOPE_SEP = "\x1f"


class MemorizeInboxRepo(RepoBase[MemorizeInbox]):
    model = MemorizeInbox

    async def claim_next(
        self, *, exclude_sessions: Collection[tuple[str, str, str]] = ()
    ) -> MemorizeInbox | None:
        """Flip the smallest-id ``queued`` row to ``processing`` and return it.

        ``exclude_sessions`` are ``(app_id, project_id, session_id)`` scopes
        that already have a row in flight; their queued rows are skipped so a
        session never runs two batches at once and keeps its arrival order.
        """
        async with session_scope(self._factory) as s:
            # Serialize the read and status change with owner removal.
            await s.execute(text("BEGIN IMMEDIATE"))
            stmt = (
                select(MemorizeInbox)
                .where(MemorizeInbox.status == "queued")
                .order_by(MemorizeInbox.id.asc())  # type: ignore[union-attr]
                .limit(1)
            )
            if exclude_sessions:
                scope_key = (
                    MemorizeInbox.app_id  # type: ignore[operator]
                    + _SCOPE_SEP
                    + MemorizeInbox.project_id
                    + _SCOPE_SEP
                    + MemorizeInbox.session_id
                )
                stmt = stmt.where(
                    scope_key.not_in([_SCOPE_SEP.join(k) for k in exclude_sessions])
                )
            row = (await s.execute(stmt)).scalars().first()
            if row is None:
                return None
            row.status = "processing"
            await s.commit()
            await s.refresh(row)
            return row

    async def mark(
        self,
        row_id: int,
        *,
        status: str,
        attempt: int | None = None,
        last_error: str | None = None,
        payload_json: str | None = None,
    ) -> None:
        """Set ``status`` (and optionally ``attempt`` / ``last_error`` /
        ``payload_json``) on one row. A delivered row passes ``payload_json=""``
        so the request body does not sit on disk for the retention period.
        """
        values: dict[str, object] = {"status": status}
        if attempt is not None:
            values["attempt"] = attempt
        if last_error is not None:
            values["last_error"] = last_error
        if payload_json is not None:
            values["payload_json"] = payload_json
        async with session_scope(self._factory) as s:
            await s.execute(
                update(MemorizeInbox).where(MemorizeInbox.id == row_id).values(**values)
            )
            await s.commit()

    async def count_pending(
        self,
        *,
        session_id: str | None = None,
        app_id: str = "default",
        project_id: str = "default",
    ) -> int:
        """Rows still ``queued`` or ``processing``: one session's, or all."""
        where = [MemorizeInbox.status.in_(PENDING_STATUSES)]  # type: ignore[attr-defined]
        if session_id is not None:
            where += [
                MemorizeInbox.app_id == app_id,
                MemorizeInbox.project_id == project_id,
                MemorizeInbox.session_id == session_id,
            ]
        async with session_scope(self._factory) as s:
            stmt = select(func.count()).select_from(MemorizeInbox).where(*where)
            return int((await s.execute(stmt)).scalar_one())

    async def remove_owner(
        self,
        *,
        app_id: str,
        project_id: str,
        owner_id: str,
        session_id: str | None = None,
    ) -> int:
        """Drop one owner's messages from queued rows; return blocked count.

        A ``processing`` row is already in delivery; its payload may have
        been read, so it is not edited. The caller must fail closed and let
        the delivery finish or be retried before deleting.
        """
        async with session_scope(self._factory) as s:
            # A worker cannot claim a payload between this read and commit.
            await s.execute(text("BEGIN IMMEDIATE"))
            stmt = select(MemorizeInbox).where(
                MemorizeInbox.app_id == app_id,
                MemorizeInbox.project_id == project_id,
                MemorizeInbox.status.in_(PENDING_STATUSES),
            )
            if session_id is not None:
                stmt = stmt.where(MemorizeInbox.session_id == session_id)
            rows = list((await s.execute(stmt)).scalars().all())
            parsed: list[tuple[MemorizeInbox, dict[str, Any], list[Any]]] = []
            for row in rows:
                payload = json.loads(row.payload_json)
                messages = payload.get("messages") or []
                kept = [
                    message
                    for message in messages
                    if str(message.get("sender_id")) != owner_id
                ]
                if len(kept) == len(messages):
                    continue
                if row.status == "processing":
                    # Do not touch anything: the caller must fail closed and
                    # retry after this delivery finishes.
                    return 1
                parsed.append((row, payload, kept))
            for row, payload, kept in parsed:
                if not kept:
                    # The request was accepted and its request_id was already
                    # returned; keep a terminal row for GET /tasks until
                    # retention instead of making a normal poll a 404.
                    row.status = "failed"
                    row.payload_json = ""
                    row.message_count = 0
                    row.last_error = DISCARDED_BY_DELETE
                    s.add(row)
                    continue
                payload["messages"] = kept
                row.payload_json = json.dumps(payload, ensure_ascii=False)
                row.message_count = len(kept)
            await s.commit()
        return 0

    async def fail_abandoned(self, *, exclude_ids: Collection[int] = ()) -> int:
        """Mark every ``processing`` row outside ``exclude_ids`` as ``failed``.

        The worker passes the rows it is running; any other ``processing``
        row lost its status write and its outcome is unknown.
        """
        stmt = (
            update(MemorizeInbox)
            .where(MemorizeInbox.status == "processing")
            .values(status="failed", last_error=LOST_STATUS_WRITE)
        )
        if exclude_ids:
            stmt = stmt.where(MemorizeInbox.id.not_in(list(exclude_ids)))  # type: ignore[union-attr]
        async with session_scope(self._factory) as s:
            result = await s.execute(stmt)
            await s.commit()
            return int(result.rowcount or 0)

    async def requeue_processing(self, *, max_replays: int = 3) -> tuple[int, int]:
        """Startup recovery: return ``processing`` rows to ``queued``, bounded.

        A row left ``processing`` was in flight when the process died; it is
        delivered again (at-least-once) and ``attempt`` counts that replay.
        A row already replayed ``max_replays`` times is marked ``failed``
        instead, so a batch that kills the process cannot crash-loop it.
        Returns ``(requeued, given_up)``.
        """
        async with session_scope(self._factory) as s:
            gave_up = await s.execute(
                update(MemorizeInbox)
                .where(
                    MemorizeInbox.status == "processing",
                    MemorizeInbox.attempt >= max_replays,
                )
                .values(status="failed", last_error=replays_exhausted(max_replays))
            )
            requeued = await s.execute(
                update(MemorizeInbox)
                .where(MemorizeInbox.status == "processing")
                .values(status="queued", attempt=MemorizeInbox.attempt + 1)
            )
            await s.commit()
            return int(requeued.rowcount or 0), int(gave_up.rowcount or 0)

    async def count_status(self, status: str) -> int:
        async with session_scope(self._factory) as s:
            stmt = (
                select(func.count())
                .select_from(MemorizeInbox)
                .where(MemorizeInbox.status == status)
            )
            return int((await s.execute(stmt)).scalar_one())

    async def oldest_pending_created_at(self) -> dt.datetime | None:
        async with session_scope(self._factory) as s:
            stmt = select(func.min(MemorizeInbox.created_at)).where(
                MemorizeInbox.status.in_(PENDING_STATUSES)  # type: ignore[attr-defined]
            )
            return (await s.execute(stmt)).scalar_one()

    async def list_tasks(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
        app_id: str = "default",
        project_id: str = "default",
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[MemorizeInbox], int]:
        """Rows for ``GET /tasks``: newest first, plus the unpaged total.

        ``session_id`` (with its ``app_id`` / ``project_id`` scope) and
        ``status`` narrow the listing; either may be omitted.
        """
        where = []
        if session_id is not None:
            where += [
                MemorizeInbox.app_id == app_id,
                MemorizeInbox.project_id == project_id,
                MemorizeInbox.session_id == session_id,
            ]
        if status is not None:
            where.append(MemorizeInbox.status == status)
        async with session_scope(self._factory) as s:
            total = (
                await s.execute(
                    select(func.count()).select_from(MemorizeInbox).where(*where)
                )
            ).scalar_one()
            rows = (
                (
                    await s.execute(
                        select(MemorizeInbox)
                        .where(*where)
                        .order_by(MemorizeInbox.id.desc())  # type: ignore[union-attr]
                        .offset(offset)
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )
        return list(rows), int(total)

    async def purge_expired(self, *, before: dt.datetime) -> tuple[int, int]:
        """Delete rows created before ``before`` unless still ``processing``.

        Two plain DELETEs rather than one with ``RETURNING`` (SQLite < 3.35
        has no ``RETURNING``). Only the worker changes ``queued`` rows and the
        sweep runs inside it, so the split is exact. Returns
        ``(deleted, deleted_queued)``; a non-zero second value means rows
        aged out without ever being delivered (the worker was down).
        """
        expired = MemorizeInbox.created_at < before
        async with session_scope(self._factory) as s:
            undelivered = await s.execute(
                delete(MemorizeInbox).where(expired, MemorizeInbox.status == "queued")
            )
            terminal = await s.execute(
                delete(MemorizeInbox).where(
                    expired,
                    MemorizeInbox.status.in_(("success", "failed")),  # type: ignore[attr-defined]
                )
            )
            await s.commit()
            queued = int(undelivered.rowcount or 0)
            return queued + int(terminal.rowcount or 0), queued

    async def trim_failed_payloads(self, *, max_bytes: int) -> int:
        """Empty the bodies of ``failed`` rows past the newest ``max_bytes``.

        Newest by ``id``; sizes are UTF-8 bytes. The row, its status and
        ``last_error`` stay. Returns how many bodies were emptied.
        """
        size = func.length(cast(MemorizeInbox.payload_json, LargeBinary))
        newest_first = MemorizeInbox.id.desc()  # type: ignore[union-attr]
        kept = (
            select(
                MemorizeInbox.id,
                func.sum(size).over(order_by=newest_first).label("running"),
            )
            .where(MemorizeInbox.status == "failed", MemorizeInbox.payload_json != "")
            .subquery()
        )
        over_budget = select(kept.c.id).where(kept.c.running > max_bytes)
        async with session_scope(self._factory) as s:
            result = await s.execute(
                update(MemorizeInbox)
                .where(MemorizeInbox.id.in_(over_budget))  # type: ignore[union-attr]
                .values(payload_json="")
            )
            await s.commit()
            return int(result.rowcount or 0)
