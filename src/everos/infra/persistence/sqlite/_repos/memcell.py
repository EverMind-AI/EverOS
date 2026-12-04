"""Repository for ``memcell`` table.

Pure persistence: callers build the SQLModel ``Memcell`` rows (including
``message_ids_json`` / ``sender_ids_json``) and hand them in. The pipeline
is responsible for mapping algo-side messages back to everos
``message_id`` because algo's ``Message`` does not carry per-message
identifiers.
"""

from __future__ import annotations

import datetime as dt
import json

from sqlalchemy import select, update

from everos.infra.persistence.sqlite._base.repository import RepoBase
from everos.infra.persistence.sqlite._base.session import session_scope

from .._tables import Memcell

_SQLITE_IN_CHUNK = 500
"""SQL ``IN (?, ?, ...)`` parameter cap for :meth:`MemcellRepo.find_by_ids`.

SQLite's ``SQLITE_MAX_VARIABLE_NUMBER`` defaults to 999 on the shipped
amalgamation and rises to 32766 on ≥3.32; 500 stays well under the older
cap and keeps the query planner's cost estimate cheap. Callers passing
more ``memcell_ids`` than this fan out into multiple SELECTs, merged
in-memory — see the direct-path selector in
``memory/strategies/extract_user_profile.py`` where
``last_profile_ts=0`` can pull an owner's entire episode history."""


class MemcellRepo(RepoBase[Memcell]):
    model = Memcell

    async def insert_many(self, rows: list[Memcell]) -> list[Memcell]:
        """Insert MemCell rows in one transaction; rows are constructed by caller."""
        async with session_scope(self._factory) as s:
            s.add_all(rows)
            await s.commit()
            for r in rows:
                await s.refresh(r)
        return rows

    async def find_by_ids(self, memcell_ids: list[str]) -> list[Memcell]:
        """Bulk fetch rows by primary key list — preserves caller order.

        Chunked at ``_SQLITE_IN_CHUNK`` to protect against
        ``SQLITE_MAX_VARIABLE_NUMBER`` blowups on large id lists.

        Used by offline strategies that pull every memcell in a cluster
        (membership lives in :class:`ClusterMember` and is supplied to
        the strategy via :class:`everalgo.clustering.Cluster.members`).
        """
        if not memcell_ids:
            return []
        by_id: dict[str, Memcell] = {}
        async with session_scope(self._factory) as s:
            for start in range(0, len(memcell_ids), _SQLITE_IN_CHUNK):
                chunk = memcell_ids[start : start + _SQLITE_IN_CHUNK]
                stmt = select(Memcell).where(Memcell.memcell_id.in_(chunk))
                rows = (await s.execute(stmt)).scalars().all()
                by_id.update((r.memcell_id, r) for r in rows)
        return [by_id[mid] for mid in memcell_ids if mid in by_id]

    async def remove_owner(
        self,
        *,
        app_id: str,
        project_id: str,
        owner_id: str,
        session_id: str | None = None,
    ) -> None:
        """Drop one owner from every unfinished memcell payload.

        A pending memcell is a retry unit: resume replays its payload after a
        crash. If the owner is deleted first, replaying it would recreate
        that owner's episode. Remove the owner's items (and their message
        ids) from the payload; remove the row when no item is left.
        """
        stmt = select(Memcell).where(
            Memcell.app_id == app_id,
            Memcell.project_id == project_id,
            Memcell.delivery_state != "done",
        )
        if session_id is not None:
            stmt = stmt.where(Memcell.session_id == session_id)
        async with session_scope(self._factory) as s:
            rows = (await s.execute(stmt)).scalars().all()
            for row in rows:
                cell = json.loads(row.payload_json)
                items = cell.get("items", [])
                kept = [i for i in items if i.get("sender_id") != owner_id]
                if len(kept) == len(items):
                    continue
                if not kept:
                    await s.delete(row)
                    continue
                kept_ids = {i.get("id") for i in kept}
                cell["items"] = kept
                row.payload_json = json.dumps(cell)
                row.sender_ids_json = json.dumps(
                    [x for x in json.loads(row.sender_ids_json) if x != owner_id]
                )
                row.message_ids_json = json.dumps(
                    [x for x in json.loads(row.message_ids_json) if x in kept_ids]
                )
                s.add(row)
            await s.commit()

    async def mark_delivery_state(self, memcell_id: str, state: str) -> None:
        """Move one memcell's delivery state; an unknown id updates nothing."""
        stmt = (
            update(Memcell)
            .where(Memcell.memcell_id == memcell_id)
            .values(delivery_state=state)
        )
        async with session_scope(self._factory) as s:
            await s.execute(stmt)
            await s.commit()

    async def find_pending(
        self, session_id: str, *, app_id: str, project_id: str
    ) -> list[Memcell]:
        """Rows of one session and space whose extraction is not ``done``."""
        stmt = select(Memcell).where(
            Memcell.session_id == session_id,
            Memcell.app_id == app_id,
            Memcell.project_id == project_id,
            Memcell.delivery_state != "done",
        )
        async with session_scope(self._factory) as s:
            rows = (await s.execute(stmt)).scalars().all()
        return list(rows)

    async def delivery_states(self, memcell_ids: list[str]) -> dict[str, str]:
        if not memcell_ids:
            return {}
        stmt = select(Memcell.memcell_id, Memcell.delivery_state).where(
            Memcell.memcell_id.in_(memcell_ids)
        )
        async with session_scope(self._factory) as s:
            rows = (await s.execute(stmt)).all()
        return {row[0]: row[1] for row in rows}

    async def pending_sessions(self) -> list[tuple[str, str, str]]:
        """Distinct ``(app_id, project_id, session_id)`` with unfinished rows."""
        stmt = (
            select(Memcell.app_id, Memcell.project_id, Memcell.session_id)
            .where(Memcell.delivery_state != "done")
            .distinct()
        )
        async with session_scope(self._factory) as s:
            rows = (await s.execute(stmt)).all()
        return [(row[0], row[1], row[2]) for row in rows]

    async def mark_case_extracted(
        self,
        memcell_id: str,
        *,
        extracted_at: dt.datetime,
        skip_reason: str | None,
        skip_detail_json: str | None,
    ) -> None:
        """Stamp the agent-case extraction outcome; an unknown id updates nothing."""
        stmt = (
            update(Memcell)
            .where(Memcell.memcell_id == memcell_id)
            .values(
                case_extracted_at=extracted_at,
                case_skip_reason=skip_reason,
                case_skip_detail_json=skip_detail_json,
            )
        )
        async with session_scope(self._factory) as s:
            await s.execute(stmt)
            await s.commit()
