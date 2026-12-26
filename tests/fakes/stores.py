"""In-memory implementations of the write-side store ports.

Each double keeps what was written in plain attributes so a test asserts on
data instead of on calls. Methods no strategy test needs raise
``NotImplementedError`` rather than pretending to work.
"""

from __future__ import annotations

__all__ = [
    "InMemoryAgentCaseStore",
    "InMemoryAgentSkillStore",
    "InMemoryAtomicFactStore",
    "InMemoryClusterStore",
    "InMemoryEpisodeStore",
    "InMemoryMemcellStore",
    "InMemoryProfileStore",
    "InMemoryReflectionReportStore",
    "InMemorySenderNameStore",
    "UnusedPort",
]

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from everos.memory.models import (
    AgentCase,
    AgentSkill,
    AtomicFact,
    Cluster,
    ClusterKind,
    ClusterMemberType,
    Episode,
    MemCell,
    MemcellRecord,
    Profile,
    ReflectionReport,
)
from everos.memory.ports import (
    MemoryRef,
    NoSourceCheck,
    Scope,
    SessionKey,
    SourceCheck,
    Stored,
)


class UnusedPort:
    """Stands in for a port the code under test must not touch.

    Args:
        name: The port's name, for the error message.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        raise NotImplementedError(f"{self._name}.{attr} is not faked")


class _DailyLog[T]:
    """Append-only records per scope, with ``<prefix>_<date>_<seq>`` entry ids.

    Args:
        prefix: Entry-id prefix of the kind.
        folder: Kind folder inside the owner directory.
    """

    def __init__(self, prefix: str, folder: str) -> None:
        self._prefix = prefix
        self._folder = folder
        self.records: list[Stored[T]] = []
        self.deprecated: dict[str, dict[str, str]] = defaultdict(dict)

    def items_for(self, owner_id: str) -> list[T]:
        """Everything written under ``owner_id``, in write order."""
        return [s.item for s in self.records if s.scope.owner_id == owner_id]

    async def _append_many(
        self,
        scope: Scope,
        items: Sequence[T],
        only_if: SourceCheck | NoSourceCheck,
    ) -> list[MemoryRef]:
        if not items or not await _alive(only_if):
            return []
        refs = []
        for item in items:
            entry_id = f"{self._prefix}_20260101_{len(self.records) + 1:04d}"
            ref = MemoryRef(
                id=f"{scope.owner_id}_{entry_id}",
                entry_id=entry_id,
                md_path=(
                    f"{scope.owner_type}s/{scope.owner_id}/{self._folder}/2026-01-01.md"
                ),
            )
            self.records.append(Stored(ref=ref, scope=scope, item=item))
            refs.append(ref)
        return refs

    async def _deprecate(
        self,
        *,
        entries: Sequence[tuple[str, str]],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> bool:
        if not await _alive(only_if):
            return False
        for md_path, entry_id in entries:
            self.deprecated[md_path][entry_id] = replaced_by
        return True

    async def remove_session(self, scope: Scope, session_id: str) -> list[MemoryRef]:
        return self._remove(
            scope, lambda item: getattr(item, "session_id", None) == session_id
        )

    def _remove(self, scope: Scope, drop: Any) -> list[MemoryRef]:
        gone = [s for s in self.records if s.scope == scope and drop(s.item)]
        self.records = [s for s in self.records if s not in gone]
        return [s.ref for s in gone]


async def _alive(only_if: SourceCheck | NoSourceCheck) -> bool:
    return isinstance(only_if, NoSourceCheck) or await only_if()


class InMemoryEpisodeStore(_DailyLog[Episode]):
    def __init__(self) -> None:
        super().__init__("ep", "episodes")

    async def append(
        self,
        scope: Scope,
        episode: Episode,
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> MemoryRef | None:
        refs = await self._append_many(scope, [episode], only_if)
        return refs[0] if refs else None

    async def append_many(
        self,
        scope: Scope,
        episodes: Sequence[Episode],
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> list[MemoryRef]:
        return await self._append_many(scope, episodes, only_if)

    async def deprecate(
        self,
        scope: Scope,
        *,
        entries: Sequence[tuple[str, str]],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> bool:
        return await self._deprecate(
            entries=entries, replaced_by=replaced_by, only_if=only_if
        )

    async def replace_summary(
        self, scope: Scope, entry_id: str, *, expected: str, summary: str
    ) -> bool:
        for i, stored in enumerate(self.records):
            if stored.scope != scope or stored.ref.entry_id != entry_id:
                continue
            if not expected or stored.item.summary != expected:
                return False
            item = stored.item.model_copy(update={"summary": summary})
            self.records[i] = Stored(ref=stored.ref, scope=scope, item=item)
            return True
        return False

    async def has_parent(self, scope: Scope, parent_id: str) -> bool:
        return any(
            stored.scope == scope and stored.item.parent_id == parent_id
            for stored in self.records
        )

    async def exists(
        self, scope: Scope, entry_ids: Collection[str], *, active_only: bool = False
    ) -> set[str]:
        wanted = set(entry_ids)
        return {
            s.ref.entry_id
            for s in self.records
            if s.scope == scope
            and s.ref.entry_id in wanted
            and (
                not active_only
                or s.ref.entry_id not in self.deprecated.get(s.ref.md_path, {})
            )
        }

    async def read_many(
        self, scope: Scope, entry_ids: Collection[str]
    ) -> list[Stored[Episode]]:
        wanted = set(entry_ids)
        return [
            s for s in self.records if s.scope == scope and s.ref.entry_id in wanted
        ]

    async def remove(self, scope: Scope, entry_ids: Collection[str]) -> list[MemoryRef]:
        wanted = set(entry_ids)
        gone = [
            s for s in self.records if s.scope == scope and s.ref.entry_id in wanted
        ]
        self.records = [s for s in self.records if s not in gone]
        return [s.ref for s in gone]

    async def merged_into(self, scope: Scope, targets: Collection[str]) -> set[str]:
        prefix = f"{scope.owner_type}s/{scope.owner_id}/"
        return {
            key
            for md_path, marks in self.deprecated.items()
            if md_path.startswith(prefix)
            for key, merged in marks.items()
            if merged in targets
        }

    async def clear_deprecations(self, scope: Scope, keys: Collection[str]) -> None:
        prefix = f"{scope.owner_type}s/{scope.owner_id}/"
        for md_path, marks in self.deprecated.items():
            if md_path.startswith(prefix):
                for key in set(keys) & marks.keys():
                    del marks[key]

    def seed(self, scope: Scope, entry_id: str, episode: Episode) -> None:
        """Put an episode under a chosen entry id (as if read from md)."""
        ref = MemoryRef(
            id=f"{scope.owner_id}_{entry_id}",
            entry_id=entry_id,
            md_path=f"{scope.owner_type}s/{scope.owner_id}/episodes/2026-01-01.md",
        )
        self.records.append(Stored(ref=ref, scope=scope, item=episode))


class InMemoryAtomicFactStore(_DailyLog[AtomicFact]):
    def __init__(self) -> None:
        super().__init__("af", ".atomic_facts")

    async def deprecate_by_parents(
        self,
        scope: Scope,
        *,
        parent_ids: Collection[str],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> int:
        parents = set(parent_ids)
        entries = [
            (s.ref.md_path, s.ref.entry_id)
            for s in self.records
            if s.scope == scope
            and s.item.parent_id in parents
            and s.ref.entry_id not in self.deprecated.get(s.ref.md_path, {})
        ]
        if entries and await self.deprecate(
            scope, entries=entries, replaced_by=replaced_by, only_if=only_if
        ):
            return len(entries)
        return 0

    async def remove_by_parents(
        self, scope: Scope, parent_ids: Collection[str]
    ) -> list[MemoryRef]:
        parents = set(parent_ids)
        return self._remove(scope, lambda fact: fact.parent_id in parents)

    async def append_many(
        self,
        scope: Scope,
        facts: Sequence[AtomicFact],
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> list[MemoryRef]:
        return await self._append_many(scope, facts, only_if)

    async def deprecate(
        self,
        scope: Scope,
        *,
        entries: Sequence[tuple[str, str]],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> bool:
        return await self._deprecate(
            entries=entries, replaced_by=replaced_by, only_if=only_if
        )


class InMemoryAgentCaseStore(_DailyLog[AgentCase]):
    def __init__(self) -> None:
        super().__init__("ac", ".agent_cases")

    async def has_parent(self, scope: Scope, parent_id: str) -> bool:
        return any(
            stored.scope == scope and stored.item.parent_id == parent_id
            for stored in self.records
        )

    async def append(
        self,
        scope: Scope,
        case: AgentCase,
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> MemoryRef | None:
        refs = await self._append_many(scope, [case], only_if)
        return refs[0] if refs else None


class InMemoryProfileStore:
    """One profile per scope; ``writes`` records every write in order."""

    def __init__(self) -> None:
        self.profiles: dict[Scope, Profile] = {}
        self.writes: list[tuple[Scope, Profile]] = []

    async def read(self, scope: Scope) -> Profile | None:
        return self.profiles.get(scope)

    async def write(self, scope: Scope, profile: Profile) -> MemoryRef:
        self.profiles[scope] = profile
        self.writes.append((scope, profile))
        return MemoryRef(
            id=scope.owner_id,
            entry_id=f"profile_{scope.owner_id}",
            md_path=f"users/{scope.owner_id}/user.md",
        )


class InMemoryAgentSkillStore:
    """Skills per scope keyed by name; the name doubles as the entry id."""

    def __init__(self) -> None:
        self.skills: dict[Scope, dict[str, AgentSkill]] = defaultdict(dict)
        self.deleted: list[tuple[Scope, str]] = []

    def seed(self, scope: Scope, *skills: AgentSkill) -> None:
        for skill in skills:
            self.skills[scope][skill.name] = skill

    async def list_by_cluster(
        self, scope: Scope, cluster_id: str
    ) -> list[Stored[AgentSkill]]:
        return [
            Stored(ref=self._ref(scope, s), scope=scope, item=s)
            for s in self.skills[scope].values()
            if s.cluster_id == cluster_id
        ]

    async def write(
        self, scope: Scope, skill: AgentSkill, *, disambiguate: bool = False
    ) -> MemoryRef:
        if disambiguate:
            base_name = skill.name
            suffix = 2
            while (
                (prior := self.skills[scope].get(skill.name)) is not None
                and prior.id != skill.id
                and prior.model_copy(update={"id": skill.id}) != skill
            ):
                skill = skill.model_copy(update={"name": f"{base_name}_{suffix}"})
                suffix += 1
        self.skills[scope][skill.name] = skill
        return self._ref(scope, skill)

    async def delete(self, scope: Scope, skill_name: str) -> bool:
        self.deleted.append((scope, skill_name))
        return self.skills[scope].pop(skill_name, None) is not None

    @staticmethod
    def _ref(scope: Scope, skill: AgentSkill) -> MemoryRef:
        return MemoryRef(
            id=skill.id,
            entry_id=skill.name,
            md_path=f"agents/{scope.owner_id}/skills/skill_{skill.name}/SKILL.md",
        )


class InMemoryMemcellStore:
    """Memcells by id."""

    def __init__(self) -> None:
        self.cells: dict[str, MemCell] = {}
        self.case_marks: dict[str, tuple[str | None, dict[str, Any]]] = {}
        self.delivery: dict[str, str] = {}
        self.sessions: dict[str, tuple[str, str, str]] = {}

    def seed(self, memcell_id: str, cell: MemCell) -> None:
        self.cells[memcell_id] = cell

    async def insert_many(
        self, session: SessionKey, records: Sequence[MemcellRecord]
    ) -> None:
        for record in records:
            self.cells[record.memcell_id] = record.cell
            self.delivery[record.memcell_id] = "pending"
            self.sessions[record.memcell_id] = (
                session.app_id,
                session.project_id,
                session.session_id,
            )

    async def find_by_ids(self, memcell_ids: Sequence[str]) -> list[MemCell]:
        return [self.cells[i] for i in memcell_ids if i in self.cells]

    async def remove_owner(
        self,
        *,
        app_id: str,
        project_id: str,
        owner_id: str,
        session_id: str | None = None,
    ) -> None:
        for memcell_id, cell in list(self.cells.items()):
            if self.delivery.get(memcell_id) == "done":
                continue
            if session_id is not None and self.sessions.get(memcell_id) != (
                app_id,
                project_id,
                session_id,
            ):
                continue
            kept = [i for i in cell.items if getattr(i, "sender_id", None) != owner_id]
            if len(kept) == len(cell.items):
                continue
            if not kept:
                del self.cells[memcell_id]
                self.delivery.pop(memcell_id, None)
                self.sessions.pop(memcell_id, None)
            else:
                self.cells[memcell_id] = cell.model_copy(update={"items": kept})

    async def mark_delivery_state(self, memcell_id: str, state: str) -> None:
        self.delivery[memcell_id] = state

    async def find_pending_with_payload(
        self, session_id: str, *, app_id: str, project_id: str
    ) -> list[tuple[str, MemCell]]:
        return [
            (memcell_id, self.cells[memcell_id])
            for memcell_id, meta in self.sessions.items()
            if meta == (app_id, project_id, session_id)
            and memcell_id in self.cells
            and self.delivery.get(memcell_id) != "done"
        ]

    async def find_pending_ids(
        self, session_id: str, *, app_id: str, project_id: str
    ) -> list[str]:
        return [
            memcell_id
            for memcell_id, meta in self.sessions.items()
            if meta == (app_id, project_id, session_id)
            and self.delivery.get(memcell_id) != "done"
        ]

    async def delivery_states(self, memcell_ids: Sequence[str]) -> dict[str, str]:
        return {
            memcell_id: self.delivery.get(memcell_id, "pending")
            for memcell_id in memcell_ids
            if memcell_id in self.cells
        }

    async def pending_sessions(self) -> list[tuple[str, str, str]]:
        return sorted(
            {
                meta
                for memcell_id, meta in self.sessions.items()
                if self.delivery.get(memcell_id) != "done"
            }
        )

    async def mark_case_extracted(
        self,
        memcell_id: str,
        *,
        skip_reason: str | None,
        skip_detail: Mapping[str, Any],
    ) -> None:
        self.case_marks[memcell_id] = (skip_reason, dict(skip_detail))


class InMemorySenderNameStore:
    """Latest name per ``(app_id, project_id, sender_id)``."""

    def __init__(self) -> None:
        self.names: dict[tuple[str, str, str], str] = {}

    async def get_many(
        self, app_id: str, project_id: str, sender_ids: Collection[str]
    ) -> Mapping[str, str]:
        return {
            sender_id: self.names[(app_id, project_id, sender_id)]
            for sender_id in sender_ids
            if (app_id, project_id, sender_id) in self.names
        }

    async def upsert_many(
        self, app_id: str, project_id: str, names: Mapping[str, str]
    ) -> None:
        for sender_id, name in names.items():
            self.names[(app_id, project_id, sender_id)] = name

    async def delete(self, app_id: str, project_id: str, sender_id: str) -> None:
        self.names.pop((app_id, project_id, sender_id), None)


class InMemoryClusterStore:
    """Clusters with their scope, kind and typed membership."""

    def __init__(self) -> None:
        self.clusters: dict[str, Cluster] = {}
        self.owners: dict[str, tuple[Scope, ClusterKind]] = {}
        self.member_types: dict[str, dict[str, str]] = defaultdict(dict)
        self.upserts: list[Cluster] = []

    def seed(self, scope: Scope, kind: ClusterKind, *clusters: Cluster) -> None:
        for cluster in clusters:
            assert cluster.id is not None
            self.clusters[cluster.id] = cluster
            self.owners[cluster.id] = (scope, kind)

    async def list_for_owner(self, scope: Scope, kind: ClusterKind) -> list[Cluster]:
        return [
            c for cid, c in self.clusters.items() if self.owners[cid] == (scope, kind)
        ]

    async def get(self, cluster_id: str) -> Cluster | None:
        return self.clusters.get(cluster_id)

    async def upsert(
        self,
        scope: Scope,
        kind: ClusterKind,
        cluster: Cluster,
        *,
        member_type: ClusterMemberType,
    ) -> None:
        assert cluster.id is not None
        self.clusters[cluster.id] = cluster
        self.owners[cluster.id] = (scope, kind)
        for member in cluster.members:
            self.member_types[cluster.id].setdefault(member, member_type)
        self.upserts.append(cluster)

    async def find_cluster_for_member(
        self, scope: Scope, member_type: ClusterMemberType, member_id: str
    ) -> str | None:
        raise NotImplementedError

    async def members(self, cluster_id: str) -> list[tuple[str, str]]:
        cluster = self.clusters.get(cluster_id)
        if cluster is None:
            return []
        types = self.member_types[cluster_id]
        return [(m, types.get(m, "episode")) for m in cluster.members]

    async def replace_members(
        self,
        cluster_id: str,
        *,
        removed: Collection[str],
        added: str,
        member_type: ClusterMemberType,
        centroid: Sequence[float],
        count: int,
        last_ts: int,
        preview: Sequence[str],
    ) -> None:
        cluster = self.clusters[cluster_id]
        kept = [m for m in cluster.members if m not in removed]
        self.clusters[cluster_id] = cluster.model_copy(
            update={
                "members": [*kept, added],
                "centroid": tuple(centroid),
                "count": count,
                "last_ts": last_ts,
                "preview": list(preview),
            }
        )
        self.member_types[cluster_id][added] = member_type

    async def detach(
        self,
        cluster_id: str,
        member_ids: Collection[str],
        *,
        count: int,
        last_ts: int,
        preview: Sequence[str],
    ) -> None:
        cluster = self.clusters[cluster_id]
        self.clusters[cluster_id] = cluster.model_copy(
            update={
                "members": [m for m in cluster.members if m not in member_ids],
                "count": count,
                "last_ts": last_ts,
                "preview": list(preview),
            }
        )

    async def delete(self, cluster_id: str) -> None:
        self.clusters.pop(cluster_id, None)
        self.owners.pop(cluster_id, None)
        self.member_types.pop(cluster_id, None)

    async def delete_for_owner(self, scope: Scope, kind: ClusterKind) -> int:
        ids = [cid for cid, owner in self.owners.items() if owner == (scope, kind)]
        for cid in ids:
            await self.delete(cid)
        return len(ids)

    async def list_distinct_owners(self) -> list[Scope]:
        return list(dict.fromkeys(scope for scope, _ in self.owners.values()))


class InMemoryReflectionReportStore:
    """Reflection reports in creation order."""

    def __init__(self) -> None:
        self.reports: list[ReflectionReport] = []

    async def create(self, report: ReflectionReport) -> None:
        self.reports.append(report)

    async def reflected_cluster_ids(self, scope: Scope) -> set[str]:
        return {
            r.cluster_id
            for r in self.reports
            if (r.owner_id, r.app_id, r.project_id)
            == (scope.owner_id, scope.app_id, scope.project_id)
        }

    async def delete_for_owner(self, scope: Scope) -> int:
        mine = (scope.owner_id, scope.app_id, scope.project_id)
        kept = [r for r in self.reports if (r.owner_id, r.app_id, r.project_id) != mine]
        removed = len(self.reports) - len(kept)
        self.reports = kept
        return removed
