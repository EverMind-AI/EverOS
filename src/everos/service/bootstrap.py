"""Application assembly: the one place EverOS's objects are built and wired.

:func:`build_application` turns :class:`~everos.config.Settings` into an
:class:`Application` -- four facades (:class:`MemoryService`,
:class:`KnowledgeService`, :class:`OpsService`, :class:`PurgeService`) plus
the snapshot of which
optional providers were configured. Everything below the facades is built
here and nowhere else: providers, storage adapters, the OME engine with every
strategy registered, the event bus, the cascade orchestrator, the domain
pipelines and managers. Entry points (HTTP, CLI) hold one ``Application`` and
call facade methods.

Building has no side effect beyond configuring the process-wide tracing and
metrics backends: no file is written and no connection opened. Those happen in
:meth:`Application.start`, which the server runs and the CLI does not --
a CLI command opens storage per command through
:meth:`OpsService.index_session`. Either way the caller ends with
:meth:`Application.aclose`, which undoes exactly what was started and shuts
tracing down.

An unconfigured optional provider becomes ``None``; whoever needs it decides
what that means (search degrades, knowledge uploads refuse, the server's
:meth:`~Application.start` refuses to run without an extraction LLM).
"""

from __future__ import annotations

__all__ = [
    "RERANK_SCENARIOS",
    "Application",
    "ArchiveExportResult",
    "ArchiveFileEntry",
    "ArchiveImportResult",
    "ArchiveManifest",
    "ArchiveRebuildError",
    "ArchiveVerifyResult",
    "LLMTaskResolution",
    "Providers",
    "build_application",
    "build_providers",
    "build_replay_engine",
    "check_model_routes",
    "configure_process",
    "describe_llm_tasks",
    "describe_multimodal_tasks",
    "embedding_endpoint_warning",
    "export_memory_root",
    "import_memory_archive",
    "resolve_embedding_settings",
    "resolve_rerank_settings",
    "verify_memory_archive",
]

import asyncio
import contextlib
import dataclasses
import datetime as dt
import functools
import os
from collections.abc import Awaitable, Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from types import TracebackType
from zoneinfo import ZoneInfo

from everalgo.boundary import BoundaryDetector
from everalgo.llm import LLMClient
from pydantic import ValidationError

from everos.component.embedding import (
    EmbeddingProvider,
    build_embedding_provider,
    resolve_embedding_settings,
)
from everos.component.llm import (
    LLMCaseJudge,
    LLMNotConfiguredError,
    LLMTaskResolution,
    build_llm_task_providers,
    llm_client_config,
    observer_for,
    resolve_llm_tasks,
    resolve_multimodal_tasks,
)
from everos.component.parser import (
    MultimodalClients,
    ParserClient,
    aparse_file,
    build_raw_file,
    parser_available,
)
from everos.component.preflight import check_model_routes
from everos.component.rerank import (
    RERANK_SCENARIOS,
    RerankProvider,
    build_rerank_provider,
    resolve_rerank_settings,
)
from everos.component.tokenizer import Tokenizer, build_tokenizer
from everos.config import (
    RETIRED_LLM_TASKS,
    EmbeddingSettings,
    OmeSettings,
    Settings,
    load_settings,
    resolve_root,
)
from everos.config.search_runtime import SearchConfigSource
from everos.core.errors import (
    ArchiveConflictError,
    ArchiveIntegrityError,
    ArchiveRebuildError,
    MemoryRootLockedError,
    NotFoundError,
)
from everos.core.observability.logging import configure_logging, get_logger
from everos.core.observability.metrics import configure_metrics
from everos.core.observability.tracing import (
    configure_tracing,
    init_score_sink,
    shutdown_score_sink,
    shutdown_tracing,
)
from everos.core.purge_marks import MARKS, PurgeMarks
from everos.infra.cascade import (
    DEFAULT_OPTIMIZE_PRUNE_RETENTION_SECONDS,
    CascadeAdmin,
    CascadeConfig,
    CascadeOrchestrator,
    DeleteFence,
    FencedIndexEraser,
)
from everos.infra.memtrace import MemTraceTracker
from everos.infra.ome import (
    OfflineEngine,
    OMEConfig,
    OmeEventBus,
    OmeLock,
    to_ome_strategy,
)
from everos.infra.persistence import (
    LockError,
    MemoryRoot,
    app_dir_name,
    memory_root_lock,
    project_dir_name,
    purge_scope,
)
from everos.infra.persistence.archive import (
    ArchiveExportResult,
    ArchiveFileEntry,
    ArchiveImportResult,
    ArchiveManifest,
    ArchiveVerifyResult,
    assert_no_interrupted_import,
    export_archive,
    extract_archive,
    is_root_empty,
    verify_archive,
)
from everos.infra.persistence.factories import (
    build_derived_index,
    build_indexes,
    build_stores,
    read_embedding_endpoint_warning,
)
from everos.infra.persistence.index import (
    EmbeddingProvenance,
    ProjectionVectorBackfill,
)
from everos.infra.persistence.markdown import (
    MarkdownAgentSkillStore,
    MarkdownKnowledgeStore,
    MarkdownScopePurger,
)
from everos.infra.persistence.sqlite import (
    SqliteDatabase,
    SqliteKnowledgeCatalog,
    SqliteRepos,
)
from everos.memory.custom_instructions import CustomInstructions
from everos.memory.deps import Indexes, LLMClients, MemoryDeps
from everos.memory.extract.boundary import BoundaryDetection
from everos.memory.extract.pipeline import AgentMemoryPipeline, UserMemoryPipeline
from everos.memory.get import GetManager
from everos.memory.ports import EventBus, IndexEraser, StrategySpec
from everos.memory.profile_batcher import ProfileBatcher
from everos.memory.search.manager import SearchManager
from everos.memory.search.recall import (
    AgentCaseRecaller,
    AgentSkillRecaller,
    AtomicFactRecaller,
    EpisodeRecaller,
    KnowledgeTopicRecaller,
    ProfileRecaller,
    RecallerDeps,
)
from everos.memory.strategies import STRATEGY_SPECS
from everos.service._warmup import warm_token_counter
from everos.service.knowledge import KnowledgeExtractor, KnowledgeService
from everos.service.memory import (
    ExtractionSupervisor,
    FinishedMemcells,
    InputLogWriter,
    MemoryService,
)
from everos.service.ops import BackfillDeps, Capabilities, OpsService
from everos.service.purge import PurgeRunGate, PurgeService

logger = get_logger(__name__)

_CONFIG_ROOT = Path(__file__).resolve().parent.parent / "config"
"""Bundled custom instructions (``src/everos/config/``), shipped in the wheel."""


@dataclasses.dataclass(frozen=True)
class Providers:
    """The swappable providers an application is built over; ``None`` = absent.

    ``llms`` -- one LLM client per task -- is always present:
    :func:`build_providers` refuses settings without an LLM. Built from
    settings by :func:`build_providers`; a test that needs a fake constructs
    its own.
    """

    llms: LLMClients
    multimodal_llm: ParserClient | None
    embedding: EmbeddingProvider | None
    rerank: RerankProvider | None
    rerank_overrides: dict[str, RerankProvider | None] = dataclasses.field(
        default_factory=dict
    )

    def rerank_for(self, scenario: str) -> RerankProvider | None:
        """Return the scenario client or the shared client for untouched routes."""
        return self.rerank_overrides.get(scenario, self.rerank)


@dataclasses.dataclass
class _Lifecycle:
    closing: asyncio.Task[None] | None = None


@dataclasses.dataclass(frozen=True)
class Application:
    """What an entry point holds: four facades plus the provider snapshot.

    ``start`` brings up what a long-running server needs -- system DB (and
    the purge tombstones, before anything replays), index, cascade, OME, the
    ``async_mode`` queue, the purge runner -- in that order.
    ``aclose`` stops whatever was started in reverse, closes the storage
    connections whether or not ``start`` ran (a CLI command opens them
    without starting), and shuts tracing down; it is idempotent and safe
    after a failed ``start``. ``async with application:`` closes on exit.
    """

    memory: MemoryService
    knowledge: KnowledgeService
    ops: OpsService
    purge: PurgeService
    capabilities: Capabilities
    _settings: Settings = dataclasses.field(repr=False)
    _root: MemoryRoot = dataclasses.field(repr=False)
    _admin: CascadeAdmin = dataclasses.field(repr=False)
    _engine: OfflineEngine = dataclasses.field(repr=False)
    _root_lock: OmeLock = dataclasses.field(repr=False)
    _memtrace_tracker: MemTraceTracker | None = dataclasses.field(
        default=None, repr=False
    )
    _stack: contextlib.AsyncExitStack = dataclasses.field(
        default_factory=contextlib.AsyncExitStack, repr=False
    )
    _lifecycle: _Lifecycle = dataclasses.field(default_factory=_Lifecycle, repr=False)

    async def __aenter__(self) -> Application:
        # Offline CLI commands enter the application context without calling
        # start(); they must not open a half-imported memory root either.
        await asyncio.to_thread(assert_no_interrupted_import, self._root)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def start(self) -> None:
        """Bring the application up for serving.

        The order is load-bearing: the token counter is warmed before any
        storage is opened, so a host that cannot fetch its encoding fails
        with nothing to unwind; the OME engine starts before the queue
        worker (the worker's deliveries publish into the engine), and the
        stack unwinds in reverse, so the worker stops -- and running
        extractions are waited for -- before the engine they publish to.
        """
        # Refuse a second server before opening or recovering shared storage.
        self._root_lock.acquire()
        try:
            await self._start_components()
        except BaseException:
            await self.aclose()
            raise

    async def _start_components(self) -> None:
        # A killed archive import leaves the old and new roots mixed together.
        # Refuse before opening SQLite, the index, or the queue on that state.
        await asyncio.to_thread(assert_no_interrupted_import, self._root)
        tracker = self._memtrace_tracker
        if tracker is not None:
            logger.info(
                "memtrace_tracker_status",
                enabled=tracker.enabled,
                out_dir=str(tracker.out_dir),
                smartcomment_available=tracker.smartcomment_available,
            )
        scores = await init_score_sink(self._settings.observability)
        self._stack.push_async_callback(_shielded("score_sink", shutdown_score_sink))
        logger.info("tracing_score_sink_ready", enabled=scores)

        await warm_token_counter()

        self._root.ensure()
        tables = await self._admin.create_schema()
        logger.info("sqlite_schema_ready", tables=tables)
        # Before anything replays: every purge's tombstone is known before
        # OME crash recovery and the async queue re-run what they hold.
        await self.purge.restore()
        # Before anything writes: a whole-owner deletion a crash cut short
        # still has today's id counters to put back; one inside a running
        # purge's scope is left to that purge.
        await self.memory.finish_interrupted_deletions(skip=self.purge.covers_trash)

        await self._admin.start_index()
        if self._admin.backend == "lancedb":
            await _log_unbackfilled_hint(self._admin)
        logger.info("derived_index_ready", backend=self._admin.backend)
        # Before the cascade scans: a kind a release removed (foresight) left
        # an index table and daily logs nothing reads, purges or deletes.
        retired = await self._admin.retire_removed_kinds(self._root.root)
        if retired["tables"] or retired["folders"]:
            logger.warning("retired_kind_data_removed", **retired)

        if tracker is not None:
            tracker.start()
        await self.ops.start()
        self._stack.push_async_callback(_shielded("cascade", self.ops.aclose))

        self._root.ome_db.parent.mkdir(parents=True, exist_ok=True)
        await self._engine.start()
        self._stack.push_async_callback(_shielded("ome", self._engine.stop))
        logger.info("ome_engine_started")

        await self.memory.start()
        self._stack.push_async_callback(_shielded("memory", self.memory.aclose))

        self.purge.start()
        self._stack.push_async_callback(_shielded("purge", self.purge.stop))
        logger.info("application_started")

    async def aclose(self) -> None:
        """Stop what :meth:`start` started, close the storage, shut tracing down.

        Idempotent: a second call does nothing.
        """
        if self._lifecycle.closing is None:
            self._lifecycle.closing = asyncio.create_task(self._close_components())
        closing = self._lifecycle.closing
        cancelled = False
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                # The caller may stop waiting only after writers and storage stop.
                cancelled = True
        closing.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _close_components(self) -> None:
        try:
            await self._stack.aclose()
            if self._memtrace_tracker is not None:
                await _shielded("memtrace", self._memtrace_tracker.sync_now)()
            await _shielded("index", self._admin.close_index)()
            await _shielded("sqlite", self._admin.dispose)()
            shutdown_tracing()
        finally:
            self._root_lock.release()
        logger.info("application_closed")


def configure_process(settings: Settings) -> None:
    """Configure process-wide logging, tracing and metrics from ``settings``.

    The one place a process's observability is set up: building the
    application calls it, and so do commands that never build one. Calling
    it again replaces the previous configuration.
    """
    configure_logging(settings.logging.level)
    configure_tracing(settings.observability)
    configure_metrics()


def build_providers(settings: Settings) -> Providers:
    """Build the providers ``settings`` configures.

    Every task's LLM is required -- memory extraction is what the application
    is for -- so a task without a usable one fails the build. Every other
    provider is optional and ``None`` when not configured.

    Raises:
        LLMNotConfiguredError: A task's resolved LLM lacks ``api_key`` or
            ``base_url`` (with only ``[llm]`` configured: ``[llm]`` does); the
            message names the toml section to edit.
    """
    return _build_providers(settings, resolve_embedding_settings(settings))


def _build_providers(settings: Settings, embedding: EmbeddingSettings) -> Providers:
    shared_limit = asyncio.Semaphore(settings.rerank.max_concurrent)
    return Providers(
        llms=_build_llm_clients(settings),
        multimodal_llm=_multimodal_clients(settings),
        embedding=_embedding_or_none(embedding),
        rerank=_rerank_or_none(settings, shared_limit),
        rerank_overrides={
            kind: _rerank_or_none(settings, shared_limit, kind)
            for kind in RERANK_SCENARIOS
            if getattr(settings.rerank, kind).model_fields_set
        },
    )


def describe_llm_tasks(settings: Settings) -> list[LLMTaskResolution]:
    """Each task's effective LLM settings and the section each field came from.

    What the application would build its LLM clients from, without building
    them or checking credentials -- for ``everos config show``.
    """
    return list(resolve_llm_tasks(settings).values())


def describe_multimodal_tasks(settings: Settings) -> list[LLMTaskResolution]:
    """Describe each parser destination without constructing any clients."""
    return list(resolve_multimodal_tasks(settings).values())


async def embedding_endpoint_warning(
    settings: Settings, root: Path, embedding: EmbeddingSettings
) -> str | None:
    """Compare the current embedding endpoint with the existing index metadata."""
    return await read_embedding_endpoint_warning(settings, MemoryRoot(root), embedding)


# ── portable memory archive ────────────────────────────────────────────────


def export_memory_root(
    output: Path,
    *,
    root: Path | None = None,
    include_input_log: bool = False,
    force: bool = False,
) -> ArchiveExportResult:
    """Export a memory root's source-of-truth Markdown and configs to ``.tar.gz``.

    Works offline without requiring LLM or embedding configuration. Excludes
    derived ``.index/`` state, runtime files, and (by default) ``.input_log/``.
    """
    import everos

    memory_root = MemoryRoot(resolve_root(str(root) if root is not None else None))
    result = export_archive(
        memory_root,
        output,
        everos_version=everos.__version__,
        include_input_log=include_input_log,
        force=force,
    )
    logger.info(
        "memory_archive_exported",
        root=str(memory_root.root),
        archive=str(result.archive_path),
        files=result.file_count,
        includes_input_log=include_input_log,
    )
    return result


def verify_memory_archive(archive: Path) -> ArchiveVerifyResult:
    """Verify a portable archive's manifest, layout, checksums, and entry counts.

    Runs without touching any live memory root or loading application config.
    """
    result = verify_archive(archive)
    logger.info(
        "memory_archive_verified",
        archive=str(result.archive_path),
        files=result.file_count,
        entries=sum(result.entry_counts.values()),
    )
    return result


def _load_settings_for_root(memory_root: MemoryRoot) -> Settings:
    """Load effective settings for ``memory_root`` without mutating process env."""
    previous_root = os.environ.get("EVEROS_ROOT")
    os.environ["EVEROS_ROOT"] = str(memory_root.root)
    load_settings.cache_clear()
    try:
        return load_settings()
    finally:
        if previous_root is None:
            os.environ.pop("EVEROS_ROOT", None)
        else:
            os.environ["EVEROS_ROOT"] = previous_root
        load_settings.cache_clear()


async def _rebuild_restored_index(
    memory_root: MemoryRoot,
    *,
    settings: Settings,
    embedding: EmbeddingProvider | None,
    expected_counts: dict[str, int],
) -> tuple[int, dict[str, int]]:
    """Rebuild SQLite + derived index from restored Markdown without an LLM."""
    tokenizer = build_tokenizer(settings.tokenizer)
    embedding_settings = resolve_embedding_settings(settings)
    effective_embedding = (
        embedding if embedding is not None else _embedding_or_none(embedding_settings)
    )
    database = SqliteDatabase(memory_root, settings.sqlite)
    sqlite = SqliteRepos.over(database)
    index = build_derived_index(settings, memory_root)
    admin = CascadeAdmin(
        database=database,
        ledger=sqlite.md_change_state,
        index=index,
        provenance=EmbeddingProvenance(
            embedding_settings, configured=effective_embedding is not None
        ),
    )
    fence = DeleteFence(warn_entries=settings.cascade.delete_fence_warn_entries)
    cascade = CascadeOrchestrator(
        memory_root=memory_root,
        tokenizer=tokenizer,
        embedding=effective_embedding,
        index=index,
        sqlite=sqlite,
        config=CascadeConfig.from_settings(settings.cascade),
        watcher_enabled=False,
        fence=fence,
    )
    ome_lock = OmeLock(memory_root.ome_db)
    with ome_lock.hold():
        await admin.create_schema()
        try:
            await admin.open_index(verify=False, ensure=False, may_attest=True)
            await admin.reset_ledger()
            await admin.drop_index_tables()
            await admin.ensure_index()
            memory_root.ensure()
            processed = await cascade.drain_fully()
            summary = await admin.queue_summary()
            index_rows = await admin.count_index_rows()
            index_rows["knowledge_document"] = await sqlite.knowledge_document.count()
            if summary.pending or summary.failed_permanent or summary.failed_retryable:
                raise ArchiveIntegrityError(
                    "index rebuild after import did not complete cleanly "
                    f"(pending={summary.pending}, "
                    f"failed_retryable={summary.failed_retryable}, "
                    f"failed_permanent={summary.failed_permanent})"
                )
            mismatches = {
                kind: (expected_count, index_rows.get(kind))
                for kind, expected_count in expected_counts.items()
                if index_rows.get(kind) != expected_count
            }
            if mismatches:
                raise ArchiveIntegrityError(
                    f"rebuilt index row counts do not match archive manifest: "
                    f"{mismatches}"
                )
            if effective_embedding is not None:
                await admin.attest_rebuilt_embedding()
        finally:
            await admin.close_index()
            await admin.dispose()

    return processed, index_rows


def _cleanup_fresh_failed_root(memory_root: MemoryRoot) -> None:
    """Remove lock/empty root created only for an import that failed before commit."""
    memory_root.lock_file.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        if memory_root.root.is_dir() and not any(memory_root.root.iterdir()):
            memory_root.root.rmdir()


def _resolve_existing_archive(archive: Path) -> Path:
    resolved = archive.expanduser().resolve()
    if not resolved.exists():
        raise NotFoundError(f"archive does not exist: {resolved}")
    if not resolved.is_file():
        raise ArchiveIntegrityError(f"archive path is not a file: {resolved}")
    return resolved


async def import_memory_archive(
    archive: Path,
    *,
    root: Path | None = None,
    force: bool = False,
    rebuild: bool = True,
    settings: Settings | None = None,
    embedding: EmbeddingProvider | None = None,
) -> ArchiveImportResult:
    """Verify and restore a portable archive into ``root``, then rebuild its index.

    Streams and verifies the archive once into ``<root>/.tmp/`` before replacing
    any existing entry in ``root``. Non-empty target roots are refused unless
    ``force=True`` (which replaces rather than merges). Index rebuild runs
    without requiring LLM credentials and verifies all 7 registered kinds
    (including SQLite ``knowledge_document`` rows) against the manifest.
    """
    resolved_archive = await asyncio.to_thread(_resolve_existing_archive, archive)

    memory_root = MemoryRoot(resolve_root(str(root) if root is not None else None))

    # 1. Refuse if a live server holds the target root's OME lock.
    ome_lock_path = Path(str(memory_root.ome_db) + ".lock")
    if await asyncio.to_thread(ome_lock_path.is_file):
        is_free = await asyncio.to_thread(OmeLock(memory_root.ome_db).is_free)
        if not is_free:
            raise MemoryRootLockedError(
                f"another process holds this memory root's OME lock at {ome_lock_path}"
            )

    # 2. Refuse an interrupted archive swap before the generic non-empty-root
    # conflict. A half-installed root is not something --force should overwrite
    # before the operator inspects the recovery material.
    await asyncio.to_thread(assert_no_interrupted_import, memory_root)
    if not await asyncio.to_thread(is_root_empty, memory_root) and not force:
        raise ArchiveConflictError(
            f"target memory root is not empty (pass --force to overwrite): "
            f"{memory_root.root}"
        )

    # 3. Single-pass stream + stage + swap under the root-level exclusive lock,
    # then release it before rebuilding the derived index (LanceDB's own schema
    # operations acquire memory_root_lock internally; rebuild holds OmeLock).
    root_existed = await asyncio.to_thread(memory_root.root.exists)
    extracted_ok = False
    try:
        async with memory_root_lock(memory_root, blocking=False):
            verified, files_restored, restored_counts = await asyncio.to_thread(
                extract_archive,
                resolved_archive,
                memory_root,
                force=force,
                preserve_names=frozenset({".lock"}),
            )
            extracted_ok = True
    except LockError as exc:
        raise MemoryRootLockedError(str(exc)) from exc
    finally:
        if not extracted_ok and not root_existed:
            await asyncio.to_thread(_cleanup_fresh_failed_root, memory_root)

    processed = 0
    index_rows: dict[str, int] = {}
    if rebuild:
        try:
            effective_settings = (
                settings
                if settings is not None
                else await asyncio.to_thread(_load_settings_for_root, memory_root)
            )
            processed, index_rows = await _rebuild_restored_index(
                memory_root,
                settings=effective_settings,
                embedding=embedding,
                expected_counts=verified.entry_counts,
            )
        except MemoryRootLockedError:
            raise
        except (ArchiveIntegrityError, ValidationError, ValueError, OSError) as exc:
            raise ArchiveRebuildError(
                f"restored Markdown files are in place at {memory_root.root}, "
                f"but rebuilding the derived index failed: {exc}\n"
                "  Inspect everos.toml / filesystem permissions and run "
                "`everos cascade rebuild --yes` to finish indexing."
            ) from exc

    logger.info(
        "memory_archive_imported",
        archive=str(verified.archive_path),
        root=str(memory_root.root),
        files_restored=files_restored,
        rebuilt=rebuild,
        processed_md_files=processed,
    )
    return ArchiveImportResult(
        archive_path=verified.archive_path,
        target_root=memory_root.root,
        manifest=verified.manifest,
        files_restored=files_restored,
        entry_counts_before=dict(verified.entry_counts),
        entry_counts_after=restored_counts,
        rebuilt=rebuild,
        processed_md_files=processed,
        index_rows=index_rows,
        warnings=verified.warnings,
    )


def build_application(
    settings: Settings, *, providers: Providers | None = None
) -> Application:
    """Assemble the application ``settings`` describes.

    Args:
        settings: Application settings.
        providers: Providers to build over; ``None`` builds them from
            ``settings``.

    Raises:
        LLMNotConfiguredError: ``providers`` is ``None`` and ``settings``
            configures no extraction LLM.
    """
    configure_process(settings)
    embedding_settings = resolve_embedding_settings(settings)
    providers = providers or _build_providers(settings, embedding_settings)
    tokenizer = build_tokenizer(settings.tokenizer)
    root = MemoryRoot(resolve_root())
    database = SqliteDatabase(root, settings.sqlite)
    sqlite = SqliteRepos.over(database)
    index = build_derived_index(settings, root)
    stores = build_stores(root, sqlite)
    memtrace_tracker = MemTraceTracker(episode_store=stores.episode)
    memtrace_tracker.set_memcell_repo(sqlite.memcell)
    indexes = build_indexes(index)
    deps = MemoryDeps(
        llms=providers.llms,
        profile_batcher=ProfileBatcher(settings.profile.max_episodes_per_call),
        embedding=providers.embedding,
        stores=stores,
        indexes=indexes,
        instructions=CustomInstructions(_CONFIG_ROOT),
        case_judge=_case_judge(settings, providers.llms.agent_case),
        tz=ZoneInfo(settings.memory.timezone),
    )
    ome_lock = OmeLock(root.ome_db)
    engine = _build_engine(root, deps, settings.ome, lock=ome_lock)
    capabilities = _capabilities(settings, providers)
    admin = CascadeAdmin(
        database=database,
        ledger=sqlite.md_change_state,
        index=index,
        provenance=EmbeddingProvenance(
            embedding_settings, configured=providers.embedding is not None
        ),
    )
    fence = DeleteFence(warn_entries=settings.cascade.delete_fence_warn_entries)
    cascade = CascadeOrchestrator(
        memory_root=root,
        tokenizer=tokenizer,
        embedding=providers.embedding,
        index=index,
        sqlite=sqlite,
        config=CascadeConfig.from_settings(settings.cascade),
        watcher_enabled=settings.cascade.watcher_enabled,
        fence=fence,
        on_md_change=memtrace_tracker.note_md_change
        if memtrace_tracker.enabled
        else None,
    )
    eraser = FencedIndexEraser(index.repositories, fence, sqlite.md_change_state)
    marks = MARKS.for_root(root.root)
    input_log = InputLogWriter(
        root=root.root,
        settings=settings.memorize.input_log,
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    memory = _build_memory_service(
        settings,
        providers,
        deps,
        tokenizer,
        OmeEventBus(engine),
        eraser,
        marks,
        input_log,
        memtrace_tracker,
    )
    engine.set_run_gate(PurgeRunGate(marks))
    purge = PurgeService(
        settings=settings.purge,
        root=root.root,
        scope_of=purge_scope,
        jobs=sqlite.purge_job,
        scope_repo=sqlite.scope_purge,
        markdown=MarkdownScopePurger(root, stores.owner_dir),
        index=index.repositories,
        index_store=settings.index.backend,
        engine=engine,
        fence=fence,
        input_log=input_log,
        memtrace_tracker=memtrace_tracker,
    )
    vector_tables = index.repositories.with_vectors()
    return Application(
        memory=memory,
        knowledge=_build_knowledge_service(
            settings, root, providers, indexes, sqlite, tokenizer, capabilities
        ),
        ops=OpsService(
            root=root,
            admin=admin,
            cascade=cascade,
            run_cascade=settings.cascade.enabled,
            engine=engine,
            ome_lock=ome_lock,
            inbox=stores.memorize_inbox,
            backfill=BackfillDeps(
                embedding=providers.embedding,
                vectors=ProjectionVectorBackfill(
                    vector_tables,
                    tokenizer=tokenizer,
                    prune_retention=dt.timedelta(
                        seconds=DEFAULT_OPTIMIZE_PRUNE_RETENTION_SECONDS
                    ),
                ),
                vector_tables=vector_tables,
                clusters=stores.cluster,
                skills=indexes.agent_skill,
                skill_files=MarkdownAgentSkillStore(root),
                engine_for=functools.partial(
                    build_replay_engine, root, deps, settings.ome
                ),
                ensure_schema=admin.create_schema,
                cascade=cascade,
                ome_lock=ome_lock,
            ),
            capabilities=capabilities,
            queue_health=memory.queue_health,
        ),
        purge=purge,
        capabilities=capabilities,
        _memtrace_tracker=memtrace_tracker,
        _settings=settings,
        _root=root,
        _admin=admin,
        _engine=engine,
        _root_lock=ome_lock,
    )


# ── providers ──────────────────────────────────────────────────────────────


def _case_judge(settings: Settings, llm: LLMClient) -> LLMCaseJudge | None:
    """The agent-case gate's judge, when the gate is on."""
    if not settings.agent_memory.case_gate_enabled:
        return None
    return LLMCaseJudge(llm)


def _build_llm_clients(settings: Settings) -> LLMClients:
    """One client per task; tasks configured alike share one."""
    resolutions = resolve_llm_tasks(settings)
    _log_llm_tasks(resolutions.values())
    for task in settings.llm.retired_tasks:
        logger.warning(
            "llm.task.retired",
            task=task,
            reason=RETIRED_LLM_TASKS[task],
            hint=f"[llm.{task}] is ignored: delete it "
            f"(and any EVEROS_LLM__{task.upper()}__* variable)",
        )
    providers = build_llm_task_providers(
        {task: llm_client_config(r) for task, r in resolutions.items()},
        observer=observer_for(settings),
    )
    return LLMClients(**{task.value: llm for task, llm in providers.items()})


def _log_llm_tasks(resolutions: Iterable[LLMTaskResolution]) -> None:
    """Log where each task's LLM settings came from; never the key itself."""
    for resolution in resolutions:
        logger.info(
            "llm.task.resolved",
            task=str(resolution.task),
            model=resolution.settings.model,
            host=resolution.host,
            sources=dict(resolution.sources),
        )
        if resolution.deprecated_fields:
            logger.warning(
                "llm.decider.deprecated_section",
                fields=list(resolution.deprecated_fields),
                hint="the LLM keys of [decider] are deprecated: move them to "
                "[llm.decider] (EVEROS_DECIDER__<KEY> -> EVEROS_LLM__DECIDER__<KEY>)",
            )


def _multimodal_clients(settings: Settings) -> ParserClient | None:
    routes = resolve_multimodal_tasks(settings)
    configs = {}
    for task, route in routes.items():
        try:
            configs[task] = llm_client_config(route)
        except LLMNotConfiguredError as exc:
            if route.headers is not None:
                raise
            if task == "vision":
                logger.warning(
                    "llm_not_configured", role="multimodal_llm", reason=str(exc)
                )
    if not configs:
        return None
    providers = build_llm_task_providers(configs, observer=observer_for(settings))
    if len(configs) == len(routes) and all(
        client is providers["vision"] for client in providers.values()
    ):
        return providers["vision"]
    return MultimodalClients(providers)


def _embedding_or_none(settings: EmbeddingSettings) -> EmbeddingProvider | None:
    try:
        return build_embedding_provider(settings)
    except ValueError as exc:
        if settings.provider_ref:
            raise
        # Inline configurations historically surface as a 422 later;
        # this line is the only place an operator can tell them apart.
        logger.warning("embedding_capability_build_failed", reason=str(exc))
        return None


def _rerank_or_none(
    settings: Settings, shared_limit: asyncio.Semaphore, scenario: str | None = None
) -> RerankProvider | None:
    rerank = resolve_rerank_settings(settings, scenario)
    try:
        return build_rerank_provider(rerank, shared_limit=shared_limit)
    except ValueError as exc:
        if rerank.provider_ref:
            raise
        logger.warning("rerank_capability_build_failed", reason=str(exc))
        return None


def _capabilities(settings: Settings, providers: Providers) -> Capabilities:
    available = frozenset(
        kind for kind in RERANK_SCENARIOS if providers.rerank_for(kind) is not None
    )
    return Capabilities(
        embedding=providers.embedding is not None,
        rerank=bool(available),
        rerank_scenarios=available,
        multimodal_llm=providers.multimodal_llm is not None,
        # Resolving it once here also pays the optional parser's heavy import
        # at startup rather than inside a request.
        parser=parser_available(),
        index_backend=settings.index.backend,
    )


# ── engine and facades ─────────────────────────────────────────────────────


def _build_engine(
    root: MemoryRoot, deps: MemoryDeps, ome: OmeSettings, *, lock: OmeLock | None = None
) -> OfflineEngine:
    """The OME engine with every strategy registered over ``deps``.

    Strategies that need an embedding provider return no events when
    ``deps.embedding`` is ``None``; providers are resolved once, so a tier
    change needs a restart.
    """
    engine = OfflineEngine(
        config=OMEConfig(
            jobstore_path=root.ome_db,
            config_path=root.ome_config,
            max_concurrent_runs=ome.max_concurrent_runs,
            run_timeout_seconds=ome.run_timeout_seconds,
        ),
        lock=lock,
    )
    for spec in STRATEGY_SPECS:
        engine.register(to_ome_strategy(spec, deps))
    return engine


def build_replay_engine(
    root: MemoryRoot,
    deps: MemoryDeps,
    ome: OmeSettings,
    specs: Sequence[StrategySpec],
) -> OfflineEngine:
    """An unstarted, throw-away engine running only ``specs`` (backfill's replay).

    It shares the server's jobstore, so while a server runs on the same root
    its start fails on the file lock instead of racing it. Without
    ``config_path`` it never depends on ``ome.toml``. Crash recovery is off:
    this engine knows only ``specs``, so re-enqueueing a server's stale
    RUNNING row for any other strategy would fail on dispatch and lose the
    event for good; the next server start, which knows every strategy,
    resumes those rows.
    """
    root.ome_db.parent.mkdir(parents=True, exist_ok=True)
    engine = OfflineEngine(
        config=OMEConfig(
            jobstore_path=root.ome_db,
            crash_recovery_enabled=False,
            max_concurrent_runs=ome.max_concurrent_runs,
            run_timeout_seconds=ome.run_timeout_seconds,
        )
    )
    for spec in specs:
        engine.register(to_ome_strategy(spec, deps))
    return engine


def _build_memory_service(
    settings: Settings,
    providers: Providers,
    deps: MemoryDeps,
    tokenizer: Tokenizer,
    bus: EventBus,
    index_eraser: IndexEraser,
    purge_marks: PurgeMarks,
    input_log: InputLogWriter,
    memtrace_tracker: MemTraceTracker,
) -> MemoryService:
    stores, indexes = deps.stores, deps.indexes
    recaller_deps = RecallerDeps(tokenizer=tokenizer)
    extractions = ExtractionSupervisor()
    return MemoryService(
        extractions=extractions,
        index_eraser=index_eraser,
        memtrace_tracker=memtrace_tracker,
        purge_marks=purge_marks,
        input_log=input_log,
        raw_file_builder=partial(build_raw_file, settings_source=load_settings),
        settings=settings,
        boundary=BoundaryDetection(
            detector=BoundaryDetector(llm=providers.llms.boundary),
            instructions=deps.instructions,
            session_buffer=stores.session_buffer,
            settings=settings.boundary_detection,
            attempt_timeout=settings.memorize.session_lock_timeout_seconds,
            tz=deps.tz,
            finished=FinishedMemcells(
                extractions, indexes.episode, stores.episode, stores.memcell
            ),
        ),
        multimodal_llm=providers.multimodal_llm,
        stores=stores,
        user_pipeline=UserMemoryPipeline(
            episode_store=stores.episode,
            memcell_store=stores.memcell,
            instructions=deps.instructions,
            language_llm=providers.llms.language,
            episode_llm=providers.llms.episode,
            tz=deps.tz,
        ),
        agent_pipeline=AgentMemoryPipeline(),
        bus=bus,
        search_manager=SearchManager(
            episode_recaller=EpisodeRecaller(recaller_deps, indexes.episode),
            atomic_fact_recaller=AtomicFactRecaller(recaller_deps, indexes.atomic_fact),
            agent_case_recaller=AgentCaseRecaller(recaller_deps, indexes.agent_case),
            agent_skill_recaller=AgentSkillRecaller(recaller_deps, indexes.agent_skill),
            profile_recaller=ProfileRecaller(indexes.profile),
            session_buffer=stores.session_buffer,
            cluster_store=stores.cluster,
            embedding=providers.embedding,
            reranker=providers.rerank,
            rerank_for=providers.rerank_for,
            llm_client=providers.llms.search,
            decider_client=providers.llms.decider,
            tuning_source=SearchConfigSource().tuning,
            trace_path_source=SearchConfigSource().trace_path,
            tz=deps.tz,
        ),
        get_manager=GetManager(
            episode_index=indexes.episode,
            agent_case_index=indexes.agent_case,
            agent_skill_index=indexes.agent_skill,
            profile_index=indexes.profile,
        ),
    )


def _build_knowledge_service(
    settings: Settings,
    root: MemoryRoot,
    providers: Providers,
    indexes: Indexes,
    sqlite: SqliteRepos,
    tokenizer: Tokenizer,
    capabilities: Capabilities,
) -> KnowledgeService:
    return KnowledgeService(
        store=MarkdownKnowledgeStore(root),
        catalog=SqliteKnowledgeCatalog(
            sqlite.knowledge_document, sqlite.knowledge_topic
        ),
        extractor=_knowledge_extractor(providers.llms.knowledge),
        embedding=providers.embedding,
        reranker=providers.rerank_for("knowledge_topic"),
        recaller=KnowledgeTopicRecaller(
            RecallerDeps(tokenizer=tokenizer), indexes.knowledge_topic
        ),
        search_config=settings.knowledge.search,
        parse_file=functools.partial(
            aparse_file, llm=providers.multimodal_llm, ingress="knowledge"
        ),
        parser_available=capabilities.parser,
        max_upload_bytes=settings.knowledge.max_upload_bytes,
    )


def _knowledge_extractor(llm: LLMClient) -> KnowledgeExtractor:
    # Deferred: everalgo.knowledge is heavy and only knowledge uploads need it.
    from everalgo.knowledge import KnowledgeExtractor as AlgoKnowledgeExtractor

    return AlgoKnowledgeExtractor(llm=llm)


# ── start helpers ──────────────────────────────────────────────────────────


async def _log_unbackfilled_hint(admin: CascadeAdmin) -> None:
    """Warn at startup when memory rows still lack a vector.

    The vector column has no scalar index, so this is a full count per
    table; a cheaper "probe first" variant was measured to cost the same on
    a clean store and twice as much on a dirty one.
    """
    total = await admin.count_unbackfilled_rows()
    if total > 0:
        get_logger("everos.cli.server").warning(
            "unbackfilled_memory_rows",
            count=total,
            hint="Run `everos cascade backfill` to include them in "
            "vector/hybrid search (optional).",
        )


def _shielded(
    name: str, stop: Callable[[], Awaitable[None]]
) -> Callable[[], Awaitable[None]]:
    """``stop`` with its failure logged instead of aborting the rest of shutdown."""

    async def _run() -> None:
        try:
            await stop()
        except Exception:
            logger.exception("application_stop_failed", component=name)

    return _run
