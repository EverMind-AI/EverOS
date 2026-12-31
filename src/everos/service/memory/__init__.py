"""MemoryService -- the memory read / write use cases behind one facade.

One method per use case: :meth:`MemoryService.add` (``/add``),
:meth:`~MemoryService.flush` (``/flush``), :meth:`~MemoryService.search` and
:meth:`~MemoryService.get`; ``add`` and ``flush`` run inline or hand the
request to the ``async_mode`` queue.

The add cycle lives in ``_memorize`` (lock, cut, extract, publish);
``_extraction`` keeps an extraction alive past a cancelled request, and
``_queue`` is the ``async_mode`` worker (steps in ``_queue_steps``, data in
``_queue_models``).
Everything is injected by :func:`everos.service.build_application`; the
service owns only those two background collaborators (extraction supervisor,
queue worker) and their lifecycle (:meth:`~MemoryService.start` /
:meth:`~MemoryService.aclose`).
"""

from __future__ import annotations

__all__ = [
    "TASK_STATUSES",
    "DeleteResult",
    "ExtractionSupervisor",
    "FinishedMemcells",
    "FlushResult",
    "InputLogWriter",
    "MemorizeResult",
    "MemoryService",
    "QueueHealth",
    "Queued",
    "TaskItem",
    "TaskPage",
    "to_task_item",
]

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from everos.core.context import resolve_request_id
from everos.core.errors import (
    InvalidInputError,
    SessionBusyError,
)
from everos.core.locks import LOCKS, session_key
from everos.core.observability.logging import get_logger
from everos.core.utils.datetime import get_utc_now
from everos.memory import DeviceLine, project_device_batch
from everos.memory.extract.trace import collect_construction_trace
from everos.memory.ports import SessionKey
from everos.memory.search.trace import collect_search_trace

from ._delete import Deleter
from ._delete import DeleteResult as DeleteResult
from ._extraction import ExtractionSupervisor as ExtractionSupervisor
from ._extraction import FinishedMemcells as FinishedMemcells
from ._input_log import InputLogWriter
from ._memorize import Memorizer, flush_payload
from ._models import FlushResult as FlushResult
from ._models import MemorizeResult as MemorizeResult
from ._models import Queued as Queued
from ._queue import MemorizeQueueWorker
from ._queue_models import TASK_STATUSES as TASK_STATUSES
from ._queue_models import QueueHealth as QueueHealth
from ._queue_models import TaskItem as TaskItem
from ._queue_models import TaskPage as TaskPage
from ._queue_models import to_task_item as to_task_item

if TYPE_CHECKING:
    from everos.component.parser import ParserClient, RawFileBuilder
    from everos.config import Settings
    from everos.core.purge_marks import PurgeMarks
    from everos.memory.deps import Stores
    from everos.memory.extract.boundary import BoundaryDetection
    from everos.memory.extract.pipeline import Pipeline
    from everos.memory.get import GetManager, GetRequest, GetResponse
    from everos.memory.ports import EventBus, IndexEraser, Scope
    from everos.memory.search import SearchRequest, SearchResponse
    from everos.memory.search.manager import SearchManager

logger = get_logger(__name__)

_DRAIN_TIMEOUT_SECONDS = 30.0
"""How long :meth:`MemoryService.aclose` waits for extractions still running."""


def _input_key(payload: dict[str, Any]) -> str:
    return session_key(
        payload.get("app_id", "default"),
        payload.get("project_id", "default"),
        payload["session_id"],
    )


class MemoryService:
    """Memorize, flush, search and get, over injected domain objects and ports.

    Args:
        settings: Application settings (``[memorize]``).
        boundary: Cuts each session's buffered messages into memcells.
        multimodal_llm: Parses non-text content; ``None`` when
            ``[multimodal]`` is not configured.
        stores: Write-side stores (session buffer, memcells, memorize inbox).
        user_pipeline: The user-memory track, run on every cell.
        agent_pipeline: The agent-memory track, run on every cell in agent mode.
        bus: Where each cell's events are published.
        search_manager: Answers :meth:`search`.
        get_manager: Answers :meth:`get`.
        raw_file_builder: Host file hydration capability for ingestion.
        index_eraser: Removes deleted memories' index rows (:meth:`delete`).
        memtrace_tracker: Optional execution-graph recorder injected by bootstrap.
        purge_marks: The root's purge marks: the async queue drops rows a
            purge superseded; each delivery and each extraction is registered
            while it runs, so a purge can wait for it. ``None`` ignores purges.
        extractions: Keeps extractions alive past their request; bootstrap
            shares it with ``boundary``, which asks which memcells are still
            extracting. A fresh one when omitted.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        boundary: BoundaryDetection,
        multimodal_llm: ParserClient | None,
        stores: Stores,
        user_pipeline: Pipeline,
        agent_pipeline: Pipeline,
        bus: EventBus,
        search_manager: SearchManager,
        get_manager: GetManager,
        raw_file_builder: RawFileBuilder,
        index_eraser: IndexEraser,
        memtrace_tracker: Any = None,
        purge_marks: PurgeMarks | None = None,
        input_log: InputLogWriter | None = None,
        extractions: ExtractionSupervisor | None = None,
    ) -> None:
        self._memtrace_tracker = memtrace_tracker
        self._search_manager = search_manager
        self._get_manager = get_manager
        self._input_log = input_log
        self._adding: Counter[str] = Counter()
        self._extractions = extractions or ExtractionSupervisor()
        self._stores = stores
        self._resume_budget = settings.memorize.resume_total_budget_seconds
        self._resume_session_timeout = settings.memorize.resume_session_timeout_seconds
        self._resume_health: dict[str, Any] | None = None
        self._deleter = Deleter(
            stores=stores,
            eraser=index_eraser,
            settings=settings.memorize,
            memtrace_tracker=memtrace_tracker,
            input_log=input_log,
        )
        self._memorizer = Memorizer(
            settings=settings,
            boundary=boundary,
            multimodal_llm=multimodal_llm,
            user_pipeline=user_pipeline,
            agent_pipeline=agent_pipeline,
            bus=bus,
            extractions=self._extractions,
            raw_file_builder=raw_file_builder,
            sender_names=stores.sender_name,
            memcells=stores.memcell,
            episodes=stores.episode,
            agent_cases=stores.agent_case,
            purge_marks=purge_marks,
        )
        queue_cfg = settings.memorize.async_queue
        self._queue = MemorizeQueueWorker(
            queue_cfg,
            inbox=stores.memorize_inbox,
            deliver=self._memorize,
            accept_async=queue_cfg.enabled,
            marks=purge_marks,
        )

    # ── lifecycle ──────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Resume unfinished extractions, then start the async queue."""
        await self.resume_pending()
        if self._input_log is not None:
            await self._input_log.sweep_retention()
        if not self._queue.accepting:
            logger.info("memorize_queue_not_accepting_async")
        await self._queue.start()

    async def aclose(self) -> None:
        """Stop the queue, then wait (bounded) for extractions still running."""
        await self._queue.stop()
        await self._extractions.shutdown(_DRAIN_TIMEOUT_SECONDS)

    # ── read use cases ─────────────────────────────────────────────────────

    async def search(self, req: SearchRequest) -> SearchResponse:
        """Hybrid retrieval across the configured memory backends."""
        tracker = getattr(self, "_memtrace_tracker", None)
        if tracker is None or not tracker.enabled:
            return await self._search_manager.search(req)

        request_id = resolve_request_id()
        revision = getattr(tracker, "revision", None)
        with collect_search_trace() as stages:
            try:
                resp = await self._search_manager.search(req)
            except Exception as exc:
                if getattr(tracker, "revision", None) == revision:
                    await tracker.on_search_error(
                        req, stages=stages, error=exc, request_id=request_id
                    )
                raise
        if getattr(tracker, "revision", None) == revision:
            await tracker.on_search(req, resp, stages=stages, request_id=request_id)
        return resp

    async def get(self, req: GetRequest) -> GetResponse:
        """Paginated listing over the requested ``memory_type``."""
        return await self._get_manager.get(req)

    # ── delete use cases ───────────────────────────────────────────────────

    async def delete(
        self,
        *,
        app_id: str,
        project_id: str,
        user_id: str | None,
        agent_id: str | None,
        session_id: str | None,
        require_settled: bool = False,
    ) -> DeleteResult:
        """Delete one scope of memories (``/delete``).

        Runs to completion even if the caller goes away: a deletion cut in
        half would leave the scope half deleted. Built-in MCP requires a
        settled user session; HTTP owner deletions keep their existing scope.
        """

        if require_settled:
            if not user_id or not session_id or agent_id is not None:
                raise ValueError("require_settled needs a user and session")
            guard = self._settled_user_session(
                SessionKey(app_id, project_id, session_id), user_id
            )
        else:
            guard = nullcontext()

        async def perform() -> DeleteResult:
            # The supervised task must hold the locks even on disconnect.
            async with guard:
                return await self._deleter.delete(
                    app_id=app_id,
                    project_id=project_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                )

        task = self._extractions.supervise(
            perform(),
            session_id=session_id,
            memcell_ids=[],
            label="memory_delete",
            expected=(SessionBusyError, InvalidInputError),
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            logger.warning(
                "memory_delete_continues_after_cancel", session_id=session_id
            )
            raise

    @asynccontextmanager
    async def _settled_user_session(
        self, session: SessionKey, user_id: str
    ) -> AsyncIterator[None]:
        async with self._deleter.idle_session(session):
            key = session_key(session.app_id, session.project_id, session.session_id)
            if self._adding[key]:
                raise SessionBusyError(
                    "add in progress; nothing was deleted, retry later"
                )
            # Inline extraction outlives the cut's session lock. Failed
            # cells with no active extractor can be cleaned up as usual.
            ids = await self._stores.memcell.find_pending_ids(
                session.session_id, app_id=session.app_id, project_id=session.project_id
            )
            if self._extractions.running(ids):
                raise SessionBusyError(
                    "extraction in progress; nothing was deleted, retry later"
                )
            buffered = await self._stores.session_buffer.list(session)
            if any(m.sender_id == user_id for m in buffered):
                raise InvalidInputError(
                    f"unflushed input for this user in session {session.session_id!r}; "
                    "nothing was deleted. Waiting alone will not flush it. "
                    "To extract the whole session buffer, use POST "
                    "/api/v2/memory/flush in the same app and project, "
                    "wait for completion, then retry."
                )
            yield

    async def delete_by_ids(
        self,
        *,
        app_id: str,
        project_id: str,
        memory_type: str,
        ids: list[str],
        reason_code: str | None,
        note: str | None,
        user_id: str | None = None,
    ) -> int:
        """Delete single memories by id (``/delete_by_ids``), shielded like
        :meth:`delete`."""
        task = self._extractions.supervise(
            self._deleter.delete_by_ids(
                app_id=app_id,
                project_id=project_id,
                memory_type=memory_type,
                ids=ids,
                reason_code=reason_code,
                note=note,
                user_id=user_id,
            ),
            session_id=None,
            memcell_ids=[],
            label="memory_delete_by_ids",
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            logger.warning("memory_delete_by_ids_continues_after_cancel")
            raise

    async def finish_interrupted_deletions(
        self, *, skip: Callable[[Scope], bool] | None = None
    ) -> int:
        """Finish whole-owner deletions a crash cut short (startup).

        ``skip`` leaves the trash of owners it accepts (a running purge's).
        """
        return await self._stores.owner_dir.sweep_trash(skip=skip)

    # ── async_mode queue ───────────────────────────────────────────────────

    @property
    def accepts_async(self) -> bool:
        """Whether new ``async_mode`` requests are accepted onto the queue."""
        return self._queue.accepting

    async def has_queued(
        self,
        *,
        session_id: str,
        app_id: str = "default",
        project_id: str = "default",
    ) -> bool:
        """True when the session has queued requests not yet delivered."""
        return await self._queue.has_pending(
            session_id=session_id, app_id=app_id, project_id=project_id
        )

    async def enqueue(
        self,
        payload: dict[str, Any],
        *,
        request_id: str,
        is_final: bool,
        defer_extraction: bool,
    ) -> int:
        """Persist one request for the queue; return the session's backlog.

        Raises:
            PayloadTooLargeError: The body is over the configured limit.
            QueueSaturatedError: The session or the whole queue is at its cap.
            InvalidInputError: The body is not valid UTF-8.
        """
        return await self._queue.enqueue(
            payload,
            request_id=request_id,
            is_final=is_final,
            defer_extraction=defer_extraction,
        )

    async def queue_health(self) -> QueueHealth | None:
        """The queue's health probe; ``None`` while the queue is not started."""
        if not self._queue.started:
            return None
        return await self._queue.health()

    # ── write use cases ────────────────────────────────────────────────────

    async def log_add(self, payload: dict[str, Any], *, request_id: str) -> None:
        """Attempt to log a validated memory add before queue admission."""
        if self._input_log is not None:
            # Don't let a new request lose its log to an ongoing deletion.
            async with LOCKS.hold("session-inbox", _input_key(payload)):
                await self._input_log.log_add(payload, request_id=request_id)

    async def add(
        self,
        payload: dict[str, Any],
        *,
        request_id: str,
        async_mode: bool,
        defer_extraction: bool,
    ) -> MemorizeResult | Queued:
        """Run one ``/add`` inline, or queue it.

        Queued when the caller asked for ``async_mode`` and the queue takes
        async work, **or** the session already has queued requests: running
        inline then would overtake requests the client was told are
        accepted.

        Raises:
            PayloadTooLargeError: Queued, and the body is over the limit.
            QueueSaturatedError: Queued, and the session or queue is full.
        """
        # A logged add may still be choosing between the inbox and an inline
        # cut. Neither the pending-row count nor the session lock sees it yet.
        key = _input_key(payload)
        self._adding[key] += 1
        try:
            if (async_mode and self.accepts_async) or await self._has_backlog(payload):
                return await self._queue_request(
                    payload,
                    request_id=request_id,
                    is_final=False,
                    defer_extraction=defer_extraction,
                )
            return await self._memorize(payload, defer_extraction=defer_extraction)
        finally:
            self._adding[key] -= 1
            if not self._adding[key]:
                del self._adding[key]

    async def add_device(
        self,
        *,
        device_id: str,
        session_id: str,
        app_id: str,
        project_id: str,
        lines: Sequence[DeviceLine],
        request_id: str,
        async_mode: bool,
    ) -> tuple[MemorizeResult | Queued | None, list[str]]:
        """One device batch: a sender per person (:mod:`everos.memory.device`),
        then :meth:`add`.

        Returns the add's outcome -- ``None`` when every speaker declined and
        nothing was written or queued -- and the per-person owners written to.
        """
        batch = project_device_batch(device_id, lines)
        if not batch.messages:
            return None, []
        payload = {
            "session_id": session_id,
            "app_id": app_id,
            "project_id": project_id,
            "messages": batch.messages,
        }
        # The device batch enters the same write path as /add; record the
        # normalized messages, not the raw device envelope.
        await self.log_add(payload, request_id=request_id)
        result = await self.add(
            payload,
            request_id=request_id,
            async_mode=async_mode,
            defer_extraction=False,
        )
        return result, batch.owners

    async def flush(
        self,
        *,
        session_id: str,
        request_id: str,
        app_id: str = "default",
        project_id: str = "default",
    ) -> FlushResult | Queued:
        """Run one ``/flush`` inline, or queue it behind the session's backlog.

        A flush has no ``async_mode`` (the Cloud API has none either); it is
        queued only when earlier requests of the session still are.

        Raises:
            QueueSaturatedError: Queued, and the session or queue is full.
        """
        payload = flush_payload(session_id, app_id, project_id)
        if await self._has_backlog(payload):
            return await self._queue_request(
                payload, request_id=request_id, is_final=True, defer_extraction=False
            )
        return await self._flush_inline(
            session_id=session_id, app_id=app_id, project_id=project_id
        )

    async def resume_session(
        self, *, app_id: str, project_id: str, session_id: str
    ) -> int:
        """Resume unfinished memcell extraction for one session.

        Returns the number of pending/failed rows examined.
        """
        return await self._memorizer.resume(
            app_id=app_id, project_id=project_id, session_id=session_id
        )

    async def resume_pending(self) -> int:
        """Resume unfinished sessions within the startup budget."""
        started = get_utc_now()
        completed = 0
        timed_out_sessions = 0
        failed_sessions = 0
        budget_exhausted = False
        error = None
        counts = None
        try:
            async with asyncio.timeout(self._resume_budget):
                sessions = await self._stores.memcell.pending_sessions()
                for app_id, project_id, session_id in sessions:
                    try:
                        async with asyncio.timeout(self._resume_session_timeout):
                            await self.resume_session(
                                app_id=app_id,
                                project_id=project_id,
                                session_id=session_id,
                            )
                    except TimeoutError:
                        timed_out_sessions += 1
                        error = "Session resume timed out"
                    except Exception as exc:
                        failed_sessions += 1
                        logger.warning(
                            "startup_resume_session_failed",
                            app_id=app_id,
                            project_id=project_id,
                            session_id=session_id,
                            error=repr(exc)[:200],
                        )
                        error = f"Session resume failed: {type(exc).__name__}"
                    else:
                        completed += 1
                pending = failed = 0
                for (
                    app_id,
                    project_id,
                    session_id,
                ) in await self._stores.memcell.pending_sessions():
                    ids = await self._stores.memcell.find_pending_ids(
                        session_id, app_id=app_id, project_id=project_id
                    )
                    states = await self._stores.memcell.delivery_states(ids)
                    pending += sum(state == "pending" for state in states.values())
                    failed += sum(state == "failed" for state in states.values())
                counts = (pending, failed)
                if error is None:
                    if failed:
                        error = "Memcell extraction failed"
                    elif pending:
                        error = "Pending memcells remain"
        except TimeoutError:
            budget_exhausted = True
            error = "Startup resume budget exhausted"
        self._resume_health = {
            "status": "incomplete" if error or counts != (0, 0) else "complete",
            "timed_out_sessions": timed_out_sessions,
            "failed_sessions": failed_sessions,
            "budget_exhausted": budget_exhausted,
            "last_started_at": started,
            "last_finished_at": get_utc_now(),
            "last_error": error,
            "pending_memcells": counts[0] if counts is not None else None,
            "failed_memcells": counts[1] if counts is not None else None,
        }
        return completed

    def resume_health(self) -> dict[str, Any] | None:
        return self._resume_health

    async def _has_backlog(self, payload: dict[str, Any]) -> bool:
        return await self.has_queued(
            session_id=payload["session_id"],
            app_id=payload.get("app_id", "default"),
            project_id=payload.get("project_id", "default"),
        )

    async def _queue_request(
        self,
        payload: dict[str, Any],
        *,
        request_id: str,
        is_final: bool,
        defer_extraction: bool,
    ) -> Queued:
        pending = await self.enqueue(
            payload,
            request_id=request_id,
            is_final=is_final,
            defer_extraction=defer_extraction,
        )
        return Queued(message_count=len(payload["messages"]), pending=pending)

    async def _flush_inline(
        self,
        *,
        session_id: str,
        app_id: str = "default",
        project_id: str = "default",
    ) -> FlushResult:
        """Force boundary detection over the session's whole buffer."""
        result = await self._memorize(
            flush_payload(session_id, app_id, project_id), is_final=True
        )
        return FlushResult(
            status="extracted" if result.status == "extracted" else "no_extraction"
        )

    async def _memorize(
        self,
        payload: dict[str, Any],
        *,
        is_final: bool = False,
        defer_extraction: bool = False,
    ) -> MemorizeResult:
        """Execute one add cycle; see :meth:`Memorizer.run`.

        Args:
            payload: ``{"session_id", "messages": [...]}`` — entrypoints DTO
                dumped to dict.
            is_final: ``True`` only for flush (algo guarantees ``tail=[]``).
            defer_extraction: Persist fresh messages to the unprocessed buffer
                but skip boundary detection and both extraction pipelines.
        """
        request_id = resolve_request_id()
        tracker = getattr(self, "_memtrace_tracker", None)
        revision = getattr(tracker, "revision", None)
        context = (
            collect_construction_trace()
            if tracker is not None and getattr(tracker, "enabled", False)
            else nullcontext([])
        )
        with context as events:
            try:
                result = await self._memorizer.run(
                    payload, is_final=is_final, defer_extraction=defer_extraction
                )
            except BaseException as exc:
                if (
                    tracker is not None
                    and getattr(tracker, "revision", None) == revision
                ):
                    await tracker.on_memorize_error(
                        payload,
                        is_final=is_final,
                        defer_extraction=defer_extraction,
                        error=exc,
                        request_id=request_id,
                        **({"construction_events": events} if events else {}),
                    )
                raise
            if tracker is not None and getattr(tracker, "revision", None) == revision:
                await tracker.on_memorize(
                    payload,
                    is_final=is_final,
                    defer_extraction=defer_extraction,
                    result=result,
                    request_id=request_id,
                    **({"construction_events": events} if events else {}),
                )
            return result
