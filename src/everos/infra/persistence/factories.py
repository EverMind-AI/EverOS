"""Construction of the storage adapters behind the memory ports.

The application bootstrap builds its connections, stores and indexes here
and injects them into domain objects; nothing in the domain constructs an
adapter.
"""

from __future__ import annotations

__all__ = [
    "build_derived_index",
    "build_indexes",
    "build_stores",
    "read_embedding_endpoint_warning",
]

import asyncio

from everos.config import EmbeddingSettings, Settings
from everos.memory.deps import Indexes, Stores

from .index import DerivedIndex
from .index.adapters import (
    AgentCaseIndexAdapter,
    AgentSkillIndexAdapter,
    AtomicFactIndexAdapter,
    EpisodeIndexAdapter,
    KnowledgeTopicIndexAdapter,
    ProfileIndexAdapter,
)
from .lancedb import LanceDbConnection, LanceIndexBackend
from .markdown import (
    MarkdownAgentCaseStore,
    MarkdownAgentSkillStore,
    MarkdownAtomicFactStore,
    MarkdownEpisodeStore,
    MarkdownOwnerDirStore,
    MarkdownProfileStore,
)
from .memory_root import MemoryRoot
from .sqlite import (
    SqliteClusterStore,
    SqliteMemcellStore,
    SqliteMemorizeInboxStore,
    SqliteReflectionReportStore,
    SqliteRepos,
    SqliteSenderNameStore,
    SqliteSessionBufferStore,
    SqliteSessionPurgeStore,
)


def build_stores(root: MemoryRoot, sqlite: SqliteRepos) -> Stores:
    """Markdown truth under ``root`` plus the SQLite state behind ``sqlite``."""
    return Stores(
        episode=MarkdownEpisodeStore(root),
        atomic_fact=MarkdownAtomicFactStore(root),
        profile=MarkdownProfileStore(root),
        agent_case=MarkdownAgentCaseStore(root),
        agent_skill=MarkdownAgentSkillStore(root),
        session_buffer=SqliteSessionBufferStore(
            sqlite.unprocessed_buffer, sqlite.session_cut
        ),
        memcell=SqliteMemcellStore(sqlite.memcell),
        cluster=SqliteClusterStore(sqlite.cluster),
        memorize_inbox=SqliteMemorizeInboxStore(sqlite.memorize_inbox),
        reflection_report=SqliteReflectionReportStore(sqlite.reflection_report),
        owner_dir=MarkdownOwnerDirStore(root),
        session_purge=SqliteSessionPurgeStore(sqlite.session_purge),
        sender_name=SqliteSenderNameStore(sqlite.sender_name),
    )


def build_derived_index(settings: Settings, root: MemoryRoot) -> DerivedIndex:
    """The derived index of the engine ``settings.index.backend`` selects.

    Builds the engine's connection and backend; nothing connects until the
    index is first used. This is the one place the vector width
    (``[embedding] dim``) reaches the derived index: the backend builds every
    vector column at it.
    """
    if settings.index.backend == "milvus":
        # Deferred: pymilvus is an optional extra, needed only when selected.
        from .milvus import MilvusConnection, MilvusIndexBackend

        backend = MilvusIndexBackend(
            MilvusConnection(settings.milvus), dim=settings.embedding.dim
        )
    else:
        backend = LanceIndexBackend(
            LanceDbConnection(root, settings.lancedb), dim=settings.embedding.dim
        )
    return DerivedIndex(backend, embedding_dim=settings.embedding.dim)


def build_indexes(index: DerivedIndex) -> Indexes:
    """The domain's index readers over ``index``'s repositories."""
    repos = index.repositories
    return Indexes(
        episode=EpisodeIndexAdapter(repos.episode),
        atomic_fact=AtomicFactIndexAdapter(repos.atomic_fact),
        agent_case=AgentCaseIndexAdapter(repos.agent_case),
        agent_skill=AgentSkillIndexAdapter(repos.agent_skill),
        profile=ProfileIndexAdapter(repos.user_profile),
        knowledge_topic=KnowledgeTopicIndexAdapter(repos.knowledge_topic),
    )


_ENDPOINT_LOOKUP_TIMEOUT_SECONDS = 2.0


async def read_embedding_endpoint_warning(
    settings: Settings, root: MemoryRoot, embedding: EmbeddingSettings
) -> str | None:
    """Inspect existing endpoint history with no startup, probes or writes.

    Failures deliberately return a fixed safe message: backend errors may carry
    credentials or a sensitive URL path. The timeout also bounds remote outages.
    """
    from .index import (
        ENDPOINT_HISTORY_UNAVAILABLE,
        embedding_endpoint_fingerprint,
        embedding_endpoint_warnings,
    )

    anonymous = (
        getattr(embedding, "auth", None) == "none"
        and getattr(embedding, "headers", None) is not None
    )
    has_key = bool(embedding.api_key and embedding.api_key.get_secret_value())
    if not embedding.model or not embedding.base_url or not (anonymous or has_key):
        return None
    try:
        async with asyncio.timeout(_ENDPOINT_LOOKUP_TIMEOUT_SECONDS):
            recorded = await _read_embedding_endpoint(settings, root)
        findings = embedding_endpoint_warnings(
            recorded, embedding_endpoint_fingerprint(embedding.base_url)
        )
        return findings[0] if findings else None
    except Exception:
        return ENDPOINT_HISTORY_UNAVAILABLE


async def _read_embedding_endpoint(settings: Settings, root: MemoryRoot) -> str | None:
    if settings.index.backend == "milvus":
        from .milvus import read_existing_embedding_endpoint

        return await read_existing_embedding_endpoint(
            settings.milvus, budget_seconds=_ENDPOINT_LOOKUP_TIMEOUT_SECONDS
        )
    from .lancedb import read_existing_embedding_endpoint

    return await read_existing_embedding_endpoint(root)
