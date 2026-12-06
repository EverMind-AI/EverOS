"""The memorize use case: cut a session's messages into memcells, extract them.

Memorize, end to end::

    payload { session_id, messages[] }
        -> ingest -> BoundaryDetection (buffer / merge / boundary / tail)
        -> for each cell: UserMemoryPipeline.run_cell
                          (+ AgentMemoryPipeline.run_cell in agent mode)
                          -> publish that cell's events on the EventBus
        -> merge the pipelines' statuses -> MemorizeResult

Boundary detection owns buffer / merge / boundary / tail, so the same cells
feed both pipelines in agent mode. Publishing is this use case's job:
pipelines and strategies return events, and each cell's are published as
soon as the cell is done, so a failing cell never takes an earlier cell's
events with it.
"""

from __future__ import annotations

__all__ = ["Memorizer", "flush_payload"]

import asyncio
from typing import TYPE_CHECKING, Any, Literal

from everalgo.llm import LLMOutputError

from everos.core.context import resolve_request_id
from everos.core.errors import LLMServiceError
from everos.core.locks import LOCKS, session_key
from everos.core.observability.logging import get_logger
from everos.core.observability.tracing import memory_span
from everos.core.purge_marks import origin_or_now
from everos.memory.extract.ingest import process as ingest_process
from everos.memory.extract.pipeline import PipelineOutcome, PreparedCell
from everos.memory.extract.trace import record_construction
from everos.memory.models import IngestResult, MemcellDeliveryState
from everos.memory.ports import Scope
from everos.service.memory._extraction import ExtractionSupervisor
from everos.service.memory._models import MemorizeResult

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from datetime import datetime

    from everalgo.llm import LLMClient

    from everos.component.parser import RawFileBuilder
    from everos.config import Settings
    from everos.core.purge_marks import PurgeMarks
    from everos.memory import IngestResult
    from everos.memory.extract.boundary import BoundaryDetection, BoundaryOutcome
    from everos.memory.extract.pipeline import CellOutcome, Pipeline
    from everos.memory.ports import (
        AgentCaseStore,
        EpisodeStore,
        EventBus,
        MemcellStore,
        SenderNameStore,
    )

logger = get_logger("everos.service.memory")

Mode = Literal["chat", "agent"]
TrackStatus = Literal["accumulated", "extracted", "skipped"]


async def _tracked[T](
    work: Coroutine[Any, Any, T],
    marks: PurgeMarks,
    origin: datetime,
    where: tuple[str, str],
) -> T:
    """Run ``work`` registered with the purge as in-flight work on ``where``."""
    with marks.track(origin, where):
        return await work


class Memorizer:
    """Runs memorize calls, one session at a time, over injected domain objects.

    Args:
        settings: Application settings (``[memorize]``).
        boundary: Cuts each session's buffered messages into memcells.
        multimodal_llm: Parses non-text content; ``None`` when
            ``[multimodal]`` is not configured.
        user_pipeline: The user-memory track, run on every cell.
        agent_pipeline: The agent-memory track, run on every cell in agent mode.
        bus: Where each cell's events are published.
        extractions: Keeps extractions alive past a cancelled request.
        raw_file_builder: Host file hydration capability for ingestion.
        sender_names: The latest name each sender went by, read and kept
            current by ingestion.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        boundary: BoundaryDetection,
        multimodal_llm: LLMClient | None,
        user_pipeline: Pipeline,
        agent_pipeline: Pipeline,
        bus: EventBus,
        extractions: ExtractionSupervisor,
        raw_file_builder: RawFileBuilder,
        sender_names: SenderNameStore,
        memcells: MemcellStore,
        episodes: EpisodeStore,
        agent_cases: AgentCaseStore,
        purge_marks: PurgeMarks | None = None,
    ) -> None:
        self._purge_marks = purge_marks
        self._raw_file_builder = raw_file_builder
        self._sender_names = sender_names
        self._memcells = memcells
        self._episodes = episodes
        self._agent_cases = agent_cases
        self._settings = settings
        self._boundary = boundary
        self._multimodal_llm = multimodal_llm
        self._user_pipeline = user_pipeline
        self._agent_pipeline = agent_pipeline
        self._bus = bus
        self._extractions = extractions

    async def run(
        self,
        payload: dict[str, Any],
        *,
        is_final: bool = False,
        defer_extraction: bool = False,
    ) -> MemorizeResult:
        """Execute one add cycle. Dispatched concurrently across pipelines.

        Args:
            payload: ``{"session_id", "messages": [...]}`` — entrypoints DTO
                dumped to dict.
            is_final: ``True`` only for flush (algo guarantees ``tail=[]``).
            defer_extraction: Persist fresh messages to the unprocessed buffer
                but skip boundary detection and both extraction pipelines.
                Intended for clients that batch work and call ``/flush`` on
                idle or thresholds.

        Concurrency: serialised per ``(app_id, project_id, session_id)`` on
        the ``"session"`` lock of :data:`everos.core.locks.LOCKS`. The lock
        spans the read-merge-boundary-write cycle: two unserialised calls
        would both read the same buffer rows, cut their own slice, and the
        later buffer write would drop the earlier call's tail messages
        (they never reached a memcell either).

        ``settings.memorize.session_lock_timeout_seconds`` bounds the two
        places a call can hang while something else waits on the lock: the
        wait for the lock itself, and the boundary LLM call. It no longer
        cancels the call as a whole: once the boundary has decided, the
        writes that make the cells durable and the extraction of those cells
        run to completion. A timeout that landed after the memcell row was
        committed and the buffer consumed used to cancel the extraction, and
        nothing retried it -- the cell stayed without an episode for good
        (found by the concurrent-memorize property test). Extraction runs
        after the lock is released; it only reads memcells, never the buffer.
        It is handed to the supervisor before the release, so a resend that
        takes the lock next already sees its memcells as extracting.
        """
        mode = self._settings.memorize.mode
        session_id = payload["session_id"]

        span_name = (
            "everos.memory.flush"
            if is_final
            else "everos.memory.buffer"
            if defer_extraction
            else "everos.memory.add"
        )
        with memory_span(
            span_name,
            observation_type="span",
            session_id=session_id,
            metadata={
                "mode": mode,
                "is_final": is_final,
                "defer_extraction": defer_extraction,
                "request_id": resolve_request_id(),
            },
        ):
            # Buffers and memcells are scoped by app / project, so two sessions
            # that merely share a session_id across projects must not wait on
            # each other (the queue runs them side by side).
            lock_key = session_key(
                payload.get("app_id", "default"),
                payload.get("project_id", "default"),
                session_id,
            )
            timeout_s = self._settings.memorize.session_lock_timeout_seconds
            async with (
                self._extractions.prepare(),
                LOCKS.hold("session", lock_key, max_wait=timeout_s),
            ):
                prepared = await self._cut(
                    payload,
                    mode=mode,
                    is_final=is_final,
                    defer_extraction=defer_extraction,
                )
                if isinstance(prepared, MemorizeResult):
                    return prepared
                ingested, boundary = prepared
                # The cells exist, so their extraction must not die with a
                # cancelled request (a client that went away). The task is
                # owned by the supervisor, which keeps it, retrieves its
                # outcome and waits for it at shutdown; the request only
                # shields it. Handed over under the lock: see the docstring.
                work = self._extract(payload, ingested, boundary, mode=mode)
                if self._purge_marks is not None:
                    # Tracked so a purge of the scope waits for it, even after
                    # the request is gone.
                    where = (
                        payload.get("app_id", "default"),
                        payload.get("project_id", "default"),
                    )
                    work = _tracked(work, self._purge_marks, origin_or_now(), where)
                extraction = self._extractions.supervise(
                    work,
                    session_id=session_id,
                    memcell_ids=boundary.memcell_ids,
                )
            try:
                return await asyncio.shield(extraction)
            except asyncio.CancelledError:
                logger.warning(
                    "memorize_extraction_continues_after_cancel",
                    session_id=session_id,
                    memcell_ids=boundary.memcell_ids,
                )
                raise

    async def resume(
        self,
        *,
        app_id: str,
        project_id: str,
        session_id: str,
    ) -> int:
        """Resume one session under its memorize lock."""
        key = session_key(app_id, project_id, session_id)
        timeout_s = self._settings.memorize.session_lock_timeout_seconds
        async with LOCKS.hold("session", key, max_wait=timeout_s):
            return await self._resume_locked(
                app_id=app_id, project_id=project_id, session_id=session_id
            )

    async def _resume_locked(
        self,
        *,
        app_id: str,
        project_id: str,
        session_id: str,
    ) -> int:
        """Re-run extraction for a session's unfinished memcells.

        Only ``pending``/``failed`` rows are considered. A memcell whose
        episode or agent case already carries it as ``parent_id`` is not run
        again; the state is just moved to ``done``. Returns the number of
        rows examined.
        """
        pending = await self._memcells.find_pending_with_payload(
            session_id, app_id=app_id, project_id=project_id
        )
        if not pending:
            return 0
        ingested = IngestResult(
            app_id=app_id,
            project_id=project_id,
            session_id=session_id,
            messages=[],
        )
        mode = self._settings.memorize.mode
        pipelines: dict[str, Pipeline] = {"user_memory": self._user_pipeline}
        if mode == "agent":
            pipelines["agent_memory"] = self._agent_pipeline
        for memcell_id, cell in pending:
            senders = [
                sender
                for item in cell.items
                if (sender := getattr(item, "sender_id", None))
            ]
            done_tracks, skip_senders = await self._delivered_tracks(
                app_id=app_id,
                project_id=project_id,
                memcell_id=memcell_id,
                cell=cell,
                mode=mode,
            )
            pending_pipelines = {
                track: pipeline
                for track, pipeline in pipelines.items()
                if track not in done_tracks
            }
            if not pending_pipelines:
                await self._memcells.mark_delivery_state(
                    memcell_id, MemcellDeliveryState.DONE
                )
                continue
            prepared = PreparedCell(
                cell=cell,
                memcell_id=memcell_id,
                sender_ids=senders,
                skip_senders=skip_senders,
            )
            results = await asyncio.gather(
                *(p.run_cell(ingested, prepared) for p in pending_pipelines.values()),
                return_exceptions=True,
            )
            failed = False
            for track, result in zip(pending_pipelines, results, strict=True):
                if isinstance(result, BaseException):
                    _log_cell_failure(ingested, prepared, track, result)
                    failed = True
                    continue
                await self._bus.publish(result.events)
            await self._memcells.mark_delivery_state(
                memcell_id,
                MemcellDeliveryState.FAILED if failed else MemcellDeliveryState.DONE,
            )
        return len(pending)

    async def _delivered_tracks(
        self,
        *,
        app_id: str,
        project_id: str,
        memcell_id: str,
        cell: Any,
        mode: Mode,
    ) -> tuple[set[str], frozenset[str]]:
        """Pipelines already represented, and user senders already written.

        User and agent tracks are independent: an episode written before a
        crash must not suppress the agent-case replay. A user track with only
        some senders written is not done; the written senders are returned as
        ``skip_senders`` so the replay fills the rest without duplicating.
        """
        done: set[str] = set()
        skip_senders: set[str] = set()
        user_senders = [
            sender
            for item in cell.items
            if getattr(item, "role", None) == "user"
            if (sender := getattr(item, "sender_id", None))
        ]
        user_done = True
        for sender in user_senders:
            if await self._episodes.has_parent(
                Scope(
                    app_id=app_id,
                    project_id=project_id,
                    owner_id=sender,
                    owner_type="user",
                ),
                memcell_id,
            ):
                skip_senders.add(sender)
            else:
                user_done = False
        if user_done:
            done.add("user_memory")
        if mode == "agent":
            agent_senders = [
                sender
                for item in cell.items
                if getattr(item, "role", None) != "user"
                if (sender := getattr(item, "sender_id", None))
            ]
            agent_done = True
            for sender in agent_senders:
                if not await self._agent_cases.has_parent(
                    Scope(
                        app_id=app_id,
                        project_id=project_id,
                        owner_id=sender,
                        owner_type="agent",
                    ),
                    memcell_id,
                ):
                    agent_done = False
                    break
            if agent_done:
                done.add("agent_memory")
        return done, frozenset(skip_senders)

    async def _cut(
        self,
        payload: dict[str, Any],
        *,
        mode: Mode,
        is_final: bool,
        defer_extraction: bool,
    ) -> MemorizeResult | tuple[IngestResult, BoundaryOutcome]:
        """Inner critical section — runs under the per-session lock.

        Returns the result when nothing reached the boundary, or the
        ingested batch and the boundary outcome for :meth:`_extract` to run
        once the lock is released.
        """
        ingested = await ingest_process(
            payload,
            multimodal_llm=self._multimodal_llm,
            raw_file_builder=self._raw_file_builder,
            sender_names=self._sender_names,
        )
        if defer_extraction and not is_final:
            buffered = await self._boundary.buffer(ingested, mode=mode)
            record_construction(
                "boundary",
                app_id=ingested.app_id,
                project_id=ingested.project_id,
                session_id=ingested.session_id,
                status=buffered.status,
                reason="deferred",
                detection_performed=False,
                cells=[],
            )
            return MemorizeResult(
                message_count=len(payload.get("messages", [])),
                status=_merge_status(buffered.status, "skipped"),
            )

        boundary = await self._boundary.detect(ingested, mode=mode, is_final=is_final)
        record_construction(
            "boundary",
            app_id=ingested.app_id,
            project_id=ingested.project_id,
            session_id=ingested.session_id,
            status=boundary.status,
            detection_performed=(boundary.detection or {}).get(
                "detection_performed", False
            ),
            detection=boundary.detection,
            snapshot_factory=lambda: {
                "cells": [
                    {
                        "id": memcell_id,
                        "message_ids": message_ids,
                        "sender_ids": sender_ids,
                        "content": cell.model_dump(mode="json"),
                    }
                    for memcell_id, message_ids, sender_ids, cell in zip(
                        boundary.memcell_ids,
                        boundary.per_cell_message_ids,
                        boundary.per_cell_all_senders,
                        boundary.cells,
                        strict=True,
                    )
                ]
            },
        )

        if not boundary.cells:
            # Nothing went past the boundary stage — no pipelines to dispatch.
            return MemorizeResult(
                message_count=len(payload.get("messages", [])),
                status=_merge_status(boundary.status, "skipped"),
            )
        return ingested, boundary

    async def _extract(
        self,
        payload: dict[str, Any],
        ingested: IngestResult,
        boundary: BoundaryOutcome,
        *,
        mode: Mode,
    ) -> MemorizeResult:
        """Run the pipelines over the cells the boundary stage wrote, cell by cell.

        Each pipeline's events for a cell are published as soon as that cell
        is done. A pipeline that fails on a cell is logged and the loop goes
        on, so the cells (and the other pipeline) that did succeed still
        reach their strategies; the first failure is re-raised once every
        cell has been tried, so the caller still sees the extraction failed.

        Raises:
            LLMServiceError: The first pipeline failure was an
                ``LLMOutputError`` (no attempt got a usable reply).
            Exception: Any other first pipeline failure, after all cells ran.
        """
        pipelines: dict[str, Pipeline] = {"user_memory": self._user_pipeline}
        if mode == "agent":
            pipelines["agent_memory"] = self._agent_pipeline
        outcomes: dict[str, list[CellOutcome]] = {track: [] for track in pipelines}
        first_error: BaseException | None = None
        for prepared in _prepared_cells(boundary):
            results = await asyncio.gather(
                *(p.run_cell(ingested, prepared) for p in pipelines.values()),
                return_exceptions=True,
            )
            cell_failed = False
            for track, result in zip(pipelines, results, strict=True):
                if isinstance(result, BaseException):
                    _log_cell_failure(ingested, prepared, track, result)
                    first_error = first_error or result
                    cell_failed = True
                    continue
                outcomes[track].append(result)
                await self._bus.publish(result.events)
            await self._memcells.mark_delivery_state(
                prepared.memcell_id,
                (
                    MemcellDeliveryState.FAILED
                    if cell_failed
                    else MemcellDeliveryState.DONE
                ),
            )
        if first_error is not None:
            if isinstance(first_error, LLMOutputError):
                # Every attempt got a reply the operator rejected: the model
                # is at fault and a later retry may succeed, so a 503.
                raise LLMServiceError(
                    f"no usable LLM reply: {first_error}"
                ) from first_error
            raise first_error

        user = PipelineOutcome.from_cells("user_memory", outcomes["user_memory"])
        agent_status: TrackStatus = (
            PipelineOutcome.from_cells("agent_memory", outcomes["agent_memory"]).status
            if mode == "agent"
            else "skipped"
        )
        return MemorizeResult(
            message_count=len(payload.get("messages", [])),
            status=_merge_status(user.status, agent_status),
        )


def _prepared_cells(boundary: BoundaryOutcome) -> list[PreparedCell]:
    return [
        PreparedCell(cell=cell, memcell_id=memcell_id, sender_ids=senders)
        for cell, memcell_id, senders in zip(
            boundary.cells,
            boundary.memcell_ids,
            boundary.per_cell_all_senders,
            strict=True,
        )
    ]


def _log_cell_failure(
    ingested: IngestResult, prepared: PreparedCell, track: str, exc: BaseException
) -> None:
    logger.error(
        "memorize_cell_extraction_failed",
        session_id=ingested.session_id,
        memcell_id=prepared.memcell_id,
        track=track,
        error=f"{type(exc).__name__}: {exc}",
    )


def _merge_status(
    user: TrackStatus, agent: TrackStatus
) -> Literal["accumulated", "extracted"]:
    """Either ``extracted`` wins; otherwise ``accumulated``."""
    if user == "extracted" or agent == "extracted":
        return "extracted"
    return "accumulated"


def flush_payload(session_id: str, app_id: str, project_id: str) -> dict[str, Any]:
    """The payload a flush runs with: the session, and no new messages."""
    return {
        "session_id": session_id,
        "app_id": app_id,
        "project_id": project_id,
        "messages": [],
    }
