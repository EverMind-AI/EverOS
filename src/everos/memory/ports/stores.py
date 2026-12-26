"""Write-side storage ports: the truth (markdown) and the system state (SQLite).

Each protocol is what the domain needs from one kind of record, in domain
types only. Infra adapters implement them; the domain never sees a file
format, a row model, or a path.
"""

from __future__ import annotations

__all__ = [
    "LOST_STATUS_WRITE",
    "NO_SOURCE_CHECK",
    "REPLAYS_EXHAUSTED_PREFIX",
    "AgentCaseStore",
    "AgentSkillStore",
    "AtomicFactStore",
    "ClusterStore",
    "EpisodeStore",
    "KnowledgeCatalog",
    "KnowledgeStore",
    "MemcellStore",
    "MemorizeInboxStore",
    "NoSourceCheck",
    "OwnerDirDeletion",
    "OwnerDirStore",
    "ProfileStore",
    "ReflectionReportStore",
    "SenderNameStore",
    "SessionBufferStore",
    "SessionPurgeStore",
    "SourceCheck",
    "WrittenDocument",
]

import datetime as dt
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, final, runtime_checkable

from everos.memory.models import (
    AgentCase,
    AgentSkill,
    AtomicFact,
    CanonicalMessage,
    Cluster,
    ClusterKind,
    ClusterMemberType,
    Episode,
    KnowledgeCategory,
    KnowledgeDocument,
    KnowledgeMemory,
    KnowledgeTopic,
    MemCell,
    MemcellRecord,
    MemorizeTask,
    Profile,
    ReflectionReport,
)
from everos.memory.ports.query import (
    MemoryRef,
    Page,
    PageResult,
    Scope,
    SessionKey,
    Stored,
)

# ── Source checks ────────────────────────────────────────────────────────

type SourceCheck = Callable[[], Awaitable[bool]]
"""Whether everything a derived write was made from still exists.

The daily-log stores run it under the owner's write lock, right before the
write, and skip the write when it returns ``False``: a deletion that removed
a source first and then took the same lock cannot be followed by a write
derived from that source. It may read markdown and SQLite; it must not take
the owner lock again (not reentrant), call a model or touch an index.
"""


@final
class NoSourceCheck:
    """The ``only_if`` of a write that has no deletable source to check."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_SOURCE_CHECK"


NO_SOURCE_CHECK: Final = NoSourceCheck()


# ── User-track daily logs ────────────────────────────────────────────────


@runtime_checkable
class EpisodeStore(Protocol):
    """Episode truth: append-only daily logs per owner.

    Every write that adds or retires entries takes ``only_if`` (no default,
    so no writer can forget it): a skipped write returns ``None`` / an empty
    list / ``False``. :meth:`replace_summary` rewrites an existing entry in
    place, so it needs none: an entry that is gone simply does not match.
    """

    async def append(
        self,
        scope: Scope,
        episode: Episode,
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> MemoryRef | None: ...

    async def append_many(
        self,
        scope: Scope,
        episodes: Sequence[Episode],
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> list[MemoryRef]: ...

    async def deprecate(
        self,
        scope: Scope,
        *,
        entries: Sequence[tuple[str, str]],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> bool:
        """Retire ordered ``(md_path, entry_id)`` references in favor of one entry.

        The adapter groups references for storage; failures propagate after any
        earlier writes, without an all-or-nothing guarantee.

        Returns:
            Whether the references were marked (``False``: ``only_if`` failed).
        """
        ...

    async def replace_summary(
        self, scope: Scope, entry_id: str, *, expected: str, summary: str
    ) -> bool:
        """Set one entry's summary to ``summary`` if it still reads ``expected``.

        A compare-and-set under the owner lock, like every write: a summary
        changed since the caller read it (an edit, an earlier replacement)
        is left alone, and nothing else of the entry or its file changes. An
        entry with no summary never matches.

        Returns:
            Whether the summary was replaced.
        """
        ...

    async def has_parent(self, scope: Scope, parent_id: str) -> bool:
        """Whether an episode of this scope points at ``parent_id``.

        Resume uses it as an idempotency guard: a memcell whose episode was
        already written must not get a second one after a crash.
        """
        ...

    async def exists(
        self, scope: Scope, entry_ids: Collection[str], *, active_only: bool = False
    ) -> set[str]:
        """The ``entry_ids`` still in the owner's files.

        Set ``active_only`` to exclude episodes already replaced by a merge.
        Reads the files without the owner lock, so a source check running
        under it may call this.
        """
        ...

    async def read_many(
        self, scope: Scope, entry_ids: Collection[str]
    ) -> list[Stored[Episode]]:
        """The episodes of ``entry_ids`` still in md (no lock)."""
        ...

    async def remove_session(self, scope: Scope, session_id: str) -> list[MemoryRef]:
        """Remove the owner's entries of ``session_id``; their refs.

        Takes the owner lock once first (a barrier), then rewrites each file
        under it. The caller deletes the session's memcells before.
        """
        ...

    async def remove(self, scope: Scope, entry_ids: Collection[str]) -> list[MemoryRef]:
        """Remove these entries, each file under the owner lock; their refs."""
        ...

    async def merged_into(self, scope: Scope, targets: Collection[str]) -> set[str]:
        """Entries the owner's files mark as merged into one of ``targets``."""
        ...

    async def clear_deprecations(self, scope: Scope, keys: Collection[str]) -> None:
        """Drop ``keys`` from the owner's ``deprecated_entries`` marks."""
        ...


@runtime_checkable
class AtomicFactStore(Protocol):
    """Atomic-fact truth: append-only daily logs per owner (``only_if``: above)."""

    async def append_many(
        self,
        scope: Scope,
        facts: Sequence[AtomicFact],
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> list[MemoryRef]: ...

    async def deprecate(
        self,
        scope: Scope,
        *,
        entries: Sequence[tuple[str, str]],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> bool:
        """Retire ordered ``(md_path, entry_id)`` references in favor of one entry.

        The adapter groups references for storage; failures propagate after any
        earlier writes, without an all-or-nothing guarantee.

        Returns:
            Whether the references were marked (``False``: ``only_if`` failed).
        """
        ...

    async def remove_session(self, scope: Scope, session_id: str) -> list[MemoryRef]:
        """Remove the owner's entries of ``session_id``; their refs.

        Takes the owner lock once first (a barrier), then rewrites each file
        under it. The caller deletes the session's memcells before.
        """
        ...

    async def deprecate_by_parents(
        self,
        scope: Scope,
        *,
        parent_ids: Collection[str],
        replaced_by: str,
        only_if: SourceCheck | NoSourceCheck,
    ) -> int:
        """Retire this owner's live facts of the given episodes in the logs.

        Return the number newly marked, including facts awaiting indexing.
        """
        ...

    async def remove_by_parents(
        self, scope: Scope, parent_ids: Collection[str]
    ) -> list[MemoryRef]:
        """Remove the owner's facts of these parent episodes; their refs."""
        ...


@runtime_checkable
class ProfileStore(Protocol):
    """The single profile document of one user."""

    async def read(self, scope: Scope) -> Profile | None: ...

    async def write(self, scope: Scope, profile: Profile) -> MemoryRef: ...


# ── Agent track ──────────────────────────────────────────────────────────


@runtime_checkable
class AgentCaseStore(Protocol):
    """Agent-case truth: append-only daily logs per agent (``only_if``: above)."""

    async def has_parent(self, scope: Scope, parent_id: str) -> bool:
        """Whether an agent case of this scope points at ``parent_id``."""
        ...

    async def append(
        self,
        scope: Scope,
        case: AgentCase,
        *,
        only_if: SourceCheck | NoSourceCheck,
    ) -> MemoryRef | None: ...

    async def remove_session(self, scope: Scope, session_id: str) -> list[MemoryRef]:
        """Remove the owner's entries of ``session_id``; their refs.

        Takes the owner lock once first (a barrier), then rewrites each file
        under it. The caller deletes the session's memcells before.
        """
        ...


@runtime_checkable
class AgentSkillStore(Protocol):
    """One document per agent skill, addressed by its name.

    A skill's ``MemoryRef.entry_id`` is the storage-safe form of its name.
    """

    async def list_by_cluster(
        self, scope: Scope, cluster_id: str
    ) -> list[Stored[AgentSkill]]: ...

    async def write(
        self, scope: Scope, skill: AgentSkill, *, disambiguate: bool = False
    ) -> MemoryRef:
        """Save a skill; disambiguate names occupied by a different skill."""
        ...

    async def delete(self, scope: Scope, skill_name: str) -> bool: ...


@dataclass(frozen=True)
class OwnerDirDeletion:
    """What deleting one owner's directory removed.

    Attributes:
        refs: The daily-log entries, by index table (``episode``,
            ``atomic_fact``, ``agent_case``).
        count: Entries, plus one per skill directory, plus one for
            ``user.md``.
    """

    refs: Mapping[str, Sequence[MemoryRef]]
    count: int


@runtime_checkable
class OwnerDirStore(Protocol):
    """Whole owner directories: deletion and its crash recovery."""

    async def delete(self, scope: Scope) -> OwnerDirDeletion:
        """Remove the owner's directory, keeping today's id counters."""
        ...

    async def sweep_trash(self, *, skip: Callable[[Scope], bool] | None = None) -> int:
        """Finish deletions a crash interrupted; how many it finished.

        A trash folder whose owner ``skip`` accepts is left as it is.
        """
        ...

    async def owners_with_session(
        self, app_id: str, project_id: str, session_id: str
    ) -> list[Scope]:
        """Every user and agent whose files mention ``session_id`` (slow path)."""
        ...


# ── Conversation state ───────────────────────────────────────────────────


@runtime_checkable
class SessionBufferStore(Protocol):
    """Messages received but not yet cut into memcells, per session, and the
    cut that turns some of them into memcells."""

    async def list(self, session: SessionKey) -> list[CanonicalMessage]: ...

    async def keep(
        self,
        session: SessionKey,
        messages: Sequence[CanonicalMessage],
        *,
        last_message_ts: dt.datetime,
    ) -> None:
        """Make ``messages`` the whole buffer and stamp ``last_message_ts``,
        in one transaction."""
        ...

    async def cut(
        self,
        session: SessionKey,
        records: Sequence[MemcellRecord],
        *,
        tail: Sequence[CanonicalMessage],
        last_memcell_ts: dt.datetime | None,
    ) -> None:
        """Record the memcells the buffer was cut into, stamp
        ``last_memcell_ts`` (when given) and leave only ``tail`` buffered,
        in one transaction: a failure writes none of it."""
        ...

    async def quarantine(
        self, session: SessionKey, extra: Sequence[CanonicalMessage]
    ) -> int:
        """Set the buffer (plus ``extra``) aside; return how many moved."""
        ...

    async def held_by(
        self, session: SessionKey, message_ids: Sequence[str]
    ) -> dict[str, str]:
        """The memcell of the session holding each of ``message_ids`` one holds."""
        ...


@runtime_checkable
class MemcellStore(Protocol):
    """Boundary-detected conversation slices."""

    async def insert_many(
        self, session: SessionKey, records: Sequence[MemcellRecord]
    ) -> None: ...

    async def find_by_ids(self, memcell_ids: Sequence[str]) -> list[MemCell]: ...

    async def delivery_states(self, memcell_ids: Sequence[str]) -> Mapping[str, str]:
        """Delivery state per known id; missing ids are omitted."""
        ...

    async def pending_sessions(self) -> list[tuple[str, str, str]]:
        """Distinct spaces/sessions that still have unfinished memcells."""
        ...

    async def find_pending_with_payload(
        self, session_id: str, *, app_id: str, project_id: str
    ) -> list[tuple[str, MemCell]]:
        """Read unfinished IDs and payloads together, omitting deleted rows."""
        ...

    async def find_pending_ids(
        self, session_id: str, *, app_id: str, project_id: str
    ) -> list[str]:
        """Ids of one session's rows whose delivery is not ``done``."""
        ...

    async def remove_owner(
        self,
        *,
        app_id: str,
        project_id: str,
        owner_id: str,
        session_id: str | None = None,
    ) -> None:
        """Drop one owner's items from every unfinished memcell payload."""
        ...

    async def mark_delivery_state(self, memcell_id: str, state: str) -> None:
        """Move one memcell's delivery state; unknown ids are a no-op."""
        ...

    async def mark_case_extracted(
        self,
        memcell_id: str,
        *,
        skip_reason: str | None,
        skip_detail: Mapping[str, Any],
    ) -> None:
        """Record that agent-case extraction ran for a memcell, and why it
        produced nothing if it did not.

        "Extracted" means the extraction ran to completion, not that it
        produced a case: ``skip_reason`` is ``None`` exactly when a case came
        out. A gated trajectory is a successful run with no output, so this
        stamp is the only place its reason survives. An unknown
        ``memcell_id`` is a no-op.
        """
        ...


# ── Clusters ─────────────────────────────────────────────────────────────


@runtime_checkable
class ClusterStore(Protocol):
    """Clusters of related memories and their membership."""

    async def list_for_owner(self, scope: Scope, kind: ClusterKind) -> list[Cluster]:
        """Every cluster of one kind the owner has, each with its members."""
        ...

    async def get(self, cluster_id: str) -> Cluster | None:
        """One cluster with its members, or ``None`` when it does not exist."""
        ...

    async def upsert(
        self,
        scope: Scope,
        kind: ClusterKind,
        cluster: Cluster,
        *,
        member_type: ClusterMemberType,
    ) -> None:
        """Record a clustering decision: the snapshot plus any new members."""
        ...

    async def find_cluster_for_member(
        self, scope: Scope, member_type: ClusterMemberType, member_id: str
    ) -> str | None:
        """The cluster a memory already belongs to, or ``None``."""
        ...

    async def members(self, cluster_id: str) -> list[tuple[str, str]]:
        """``(member_id, member_type)`` pairs in the order they joined."""
        ...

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
        """Fold ``removed`` members into the merged memory ``added``.

        The cluster's snapshot (centroid, count, latest timestamp, preview)
        is restamped in the same step, so membership and snapshot never
        disagree.
        """
        ...

    async def detach(
        self,
        cluster_id: str,
        member_ids: Collection[str],
        *,
        count: int,
        last_ts: int,
        preview: Sequence[str],
    ) -> None:
        """Remove members and restamp count / last_ts / preview; the
        centroid stays."""
        ...

    async def delete(self, cluster_id: str) -> None:
        """Delete a cluster with its members."""
        ...

    async def delete_for_owner(self, scope: Scope, kind: ClusterKind) -> int:
        """Delete every cluster of the owner of this kind; how many."""
        ...

    async def list_distinct_owners(self) -> list[Scope]:
        """Every owner that has at least one cluster."""
        ...


# ── Operational state ────────────────────────────────────────────────────


LOST_STATUS_WRITE = "status write lost; outcome unknown"
"""``last_error`` an inbox store writes on a row whose status write was lost."""
REPLAYS_EXHAUSTED_PREFIX = "replayed "
"""``last_error`` prefix an inbox store writes on a row it stopped replaying."""


@runtime_checkable
class MemorizeInboxStore(Protocol):
    """Durable queue of accepted asynchronous memorize requests."""

    async def enqueue(
        self,
        session: SessionKey,
        *,
        request_id: str,
        is_final: bool,
        defer_extraction: bool,
        payload_json: str,
        message_count: int,
    ) -> MemorizeTask: ...

    async def claim_next(
        self, *, exclude_sessions: Collection[SessionKey] = ()
    ) -> MemorizeTask | None:
        """Move the oldest queued task outside ``exclude_sessions`` to processing."""
        ...

    async def mark(
        self,
        task_id: int,
        *,
        status: str,
        attempt: int | None = None,
        last_error: str | None = None,
        payload_json: str | None = None,
    ) -> None: ...

    async def count_pending(self, session: SessionKey | None = None) -> int: ...

    async def count_status(self, status: str) -> int: ...

    async def fail_abandoned(self, *, exclude_ids: Collection[int] = ()) -> int: ...

    async def requeue_processing(self, *, max_replays: int = 3) -> tuple[int, int]:
        """Requeue tasks left processing; return ``(requeued, given_up)``."""
        ...

    async def oldest_pending_at(self) -> dt.datetime | None: ...

    async def list_tasks(
        self,
        *,
        session: SessionKey | None = None,
        status: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> PageResult[MemorizeTask]: ...

    async def get_task(self, request_id: str) -> MemorizeTask | None: ...

    async def purge_expired(self, *, before: dt.datetime) -> tuple[int, int]:
        """Delete finished and stale tasks; return ``(deleted, never_delivered)``."""
        ...

    async def trim_failed_payloads(self, *, max_bytes: int) -> int:
        """Empty failed tasks' bodies past the newest ``max_bytes``; return how many."""
        ...


@runtime_checkable
class ReflectionReportStore(Protocol):
    """Audit trail of Reflection merges."""

    async def create(self, report: ReflectionReport) -> None: ...

    async def reflected_cluster_ids(self, scope: Scope) -> set[str]: ...

    async def delete_for_owner(self, scope: Scope) -> int:
        """Delete every report of the owner; how many."""
        ...


@runtime_checkable
class SessionPurgeStore(Protocol):
    """A session's conversation state, for deleting the session."""

    async def purge(self, session: SessionKey) -> list[MemcellRecord]:
        """Delete the session's memcells, buffers and status in one
        transaction, and blank its failed queued requests' bodies.

        Returns the deleted memcells (their senders name the owners whose
        memories came from the session).
        """
        ...


@runtime_checkable
class SenderNameStore(Protocol):
    """The latest display name each sender went by, per ``(app, project)``.

    Lets a message that arrives without ``sender_name`` carry the name its
    sender used before, so the memcells, the episode narratives written from
    them and the profile name one person the same way.
    """

    async def get_many(
        self, app_id: str, project_id: str, sender_ids: Collection[str]
    ) -> Mapping[str, str]:
        """The known name of each of ``sender_ids``; unknown ones are absent."""
        ...

    async def upsert_many(
        self, app_id: str, project_id: str, names: Mapping[str, str]
    ) -> None:
        """Record each sender's name, replacing an older one."""
        ...

    async def delete(self, app_id: str, project_id: str, sender_id: str) -> None:
        """Forget the sender's name (the sender's memories are being deleted)."""
        ...


# ── Knowledge base ───────────────────────────────────────────────────────
#
# Knowledge is project-level: records are addressed by ``(app_id,
# project_id)`` and their own ids, never by an owner ``Scope``.


@dataclass(frozen=True)
class WrittenDocument:
    """Where a knowledge document landed -- the storage side of its identity.

    The domain ``KnowledgeDocument`` carries no path; the store finds a
    document by its id, and this value object hands the location to whoever
    keeps a record of it (the catalog), as ``MemoryRef`` does for owner
    memories.

    Attributes:
        location: The document's directory, as an absolute path.
        md_path: The document's ``index.md``, relative to the memory root.
        original_file_path: The stored copy of the uploaded file, when one
            exists.
    """

    location: str
    md_path: str
    original_file_path: str | None


@runtime_checkable
class KnowledgeStore(Protocol):
    """Knowledge truth: one markdown directory per document, plus the taxonomy.

    Every file-system detail of the knowledge tree lives behind this port:
    directory layout, frontmatter, the uploaded originals, the backup a
    replacement keeps until it succeeds.
    """

    async def categories(self, app_id: str, project_id: str) -> list[KnowledgeCategory]:
        """The project's taxonomy, created with its defaults on first use."""
        ...

    async def write_document(
        self,
        app_id: str,
        project_id: str,
        memories: Sequence[KnowledgeMemory],
        *,
        source_name: str | None,
        source_type: str | None,
        original: bytes | None,
    ) -> WrittenDocument:
        """Write a document's topic tree, keeping ``original`` under its name.

        Raises:
            InvalidInputError: ``source_name`` cannot hold ``original``.
            PathTraversalError: ``source_name`` would escape the document.
        """
        ...

    async def replace_document(
        self,
        previous: KnowledgeDocument,
        memories: Sequence[KnowledgeMemory],
        *,
        source_name: str | None,
        source_type: str | None,
        original: bytes | None,
    ) -> WrittenDocument:
        """Write over ``previous``; on any failure its files come back."""
        ...

    async def delete_document(self, app_id: str, project_id: str, doc_id: str) -> int:
        """Remove every directory of ``doc_id``; returns the topic files removed."""
        ...

    async def read_document(
        self, app_id: str, project_id: str, doc_id: str
    ) -> KnowledgeDocument | None:
        """The document as its ``index.md`` records it; ``None`` when absent."""
        ...

    async def update_document(
        self, document: KnowledgeDocument, *, previous_category_id: str
    ) -> WrittenDocument:
        """Write ``document``'s title / category to its markdown.

        A category other than ``previous_category_id`` moves the directory.

        Returns:
            Where the document is afterwards.

        Raises:
            DocumentNotFoundError: The document is not on disk.
            PathTraversalError: The category would leave the knowledge tree.
        """
        ...

    async def original_file(self, document: KnowledgeDocument) -> str | None:
        """Absolute path of the stored upload, when it exists."""
        ...


@runtime_checkable
class KnowledgeCatalog(Protocol):
    """Knowledge state: the document and topic records the cascade keeps.

    Reads serve the document / topic APIs and search; the one write records a
    metadata patch at once instead of waiting for the cascade.
    """

    async def get_document(self, doc_id: str) -> KnowledgeDocument | None: ...

    async def get_documents(
        self, doc_ids: Collection[str]
    ) -> list[KnowledgeDocument]: ...

    async def document_exists(self, doc_id: str) -> bool: ...

    async def list_documents(
        self,
        app_id: str,
        project_id: str,
        *,
        category_id: str | None,
        page: Page,
    ) -> PageResult[KnowledgeDocument]:
        """``page.sort_by`` is ``created_at``, ``updated_at`` or ``title``."""
        ...

    async def count_by_category(
        self, app_id: str, project_id: str
    ) -> dict[str, int]: ...

    async def record_document(
        self, document: KnowledgeDocument, *, md_path: str
    ) -> None:
        """Insert or update ``document``, stored at ``md_path`` (its ``index.md``)."""
        ...

    async def get_topics(self, topic_ids: Sequence[str]) -> list[KnowledgeTopic]: ...

    async def topics_of(self, doc_id: str) -> list[KnowledgeTopic]: ...

    async def forget_document(
        self, *, app_id: str, project_id: str, doc_id: str
    ) -> None:
        """Remove the scoped document and its topic rows from the catalog now."""
        ...

    async def count_topics(self, doc_id: str) -> int: ...
