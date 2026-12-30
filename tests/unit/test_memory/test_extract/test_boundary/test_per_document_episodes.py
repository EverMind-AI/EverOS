"""Regression tests for Issue #749: ``per_document_episodes`` and collapse warning."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from datetime import tzinfo
from pathlib import Path
from typing import Any

from everalgo.boundary import Cuts
from everalgo.types import ChatMessage, ConversationItem
from sqlmodel import SQLModel

import everos.memory.extract.boundary.detection as detection_mod
from everos.config import BoundaryDetectionSettings, SqliteSettings
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.sqlite import (
    SqliteSessionBufferStore,
    create_session_factory,
    create_system_engine,
)
from everos.infra.persistence.sqlite._repos.session_cut import SessionCutRepo
from everos.infra.persistence.sqlite._repos.unprocessed_buffer import (
    UnprocessedBufferRepo,
)
from everos.memory.extract.boundary import BoundaryDetection, BoundaryOutcome
from everos.memory.extract.ingest import service as ingest
from tests.fakes import (
    InMemorySenderNameStore,
    bundled_instructions,
    unused_raw_file_builder,
)

BASE_TS = 1_700_000_000_000


class _CollapsingBatchOperator:
    """Batch operator that collapses all items into a single cell on flush."""

    def __init__(self, *, cuts: Cuts | None = None) -> None:
        self.batch_calls = 0
        self._cuts = cuts

    async def adetect_batch(
        self,
        items: Sequence[ConversationItem],
        *,
        is_final: bool,
        custom_instructions: str | None,
        tz: tzinfo,
        hard_token_limit: int,
        hard_message_limit: int,
    ) -> Cuts:
        self.batch_calls += 1
        if self._cuts is not None:
            return self._cuts
        if is_final and items:
            return Cuts(ends=[len(items)], tail_start=len(items))
        return Cuts(ends=[], tail_start=0)

    async def adetect_step(
        self,
        items: Sequence[ChatMessage],
        *,
        custom_instructions: str | None,
        tz: tzinfo,
    ) -> Cuts:
        raise AssertionError("batch operator does not expect step calls")


class _Stage:
    """Minimal boundary detection stage backed by a temp SQLite store."""

    def __init__(
        self, *, per_document_episodes: bool, cuts: Cuts | None = None
    ) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="per_doc_boundary_"))
        root = MemoryRoot(self.tmp)
        root.ensure()
        self.engine = create_system_engine(root.system_db, SqliteSettings())
        self.factory = create_session_factory(self.engine)
        self.buffer = UnprocessedBufferRepo(session_factory=self.factory)
        self.operator = _CollapsingBatchOperator(cuts=cuts)
        self.boundary = BoundaryDetection(
            detector=self.operator,
            instructions=bundled_instructions(),
            session_buffer=SqliteSessionBufferStore(
                self.buffer, SessionCutRepo(session_factory=self.factory)
            ),
            settings=BoundaryDetectionSettings(
                strategy="batch",
                per_document_episodes=per_document_episodes,
            ),
        )

    async def __aenter__(self) -> _Stage:
        async with self.engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.engine.dispose()
        shutil.rmtree(self.tmp, ignore_errors=True)

    async def add_messages(
        self, messages: list[dict[str, Any]], *, final: bool
    ) -> BoundaryOutcome:
        payload = {"session_id": "s_docs", "messages": messages}
        ingested = await ingest.process(
            payload,
            multimodal_llm=None,
            raw_file_builder=unused_raw_file_builder,
            sender_names=InMemorySenderNameStore(),
        )
        return await self.boundary.detect(ingested, mode="chat", is_final=final)

    async def buffered(self) -> list[str]:
        rows = await self.buffer.list_for_track("s_docs", "memorize")
        return [r.message_id for r in rows]


def test_boundary_detection_settings_per_document_episodes_default() -> None:
    assert BoundaryDetectionSettings().per_document_episodes is False
    assert BoundaryDetectionSettings(per_document_episodes=True).per_document_episodes


async def test_per_document_episodes_cuts_seven_docs_without_llm() -> None:
    docs = [
        {
            "content": (
                f"# Document {i}\nDetails for document {i} (duration {100 + i}m)."
            ),
            "timestamp": BASE_TS + i,
            "sender_id": "u1",
            "role": "user",
        }
        for i in range(7)
    ]
    async with _Stage(per_document_episodes=True) as stage:
        outcome = await stage.add_messages(docs, final=True)
        assert outcome.status == "extracted"
        assert len(outcome.cells) == 7
        assert [len(cell.items) for cell in outcome.cells] == [1] * 7
        assert [cell.items[0].content for cell in outcome.cells] == [
            d["content"] for d in docs
        ]
        assert all(len(mids) == 1 for mids in outcome.per_cell_message_ids)
        assert stage.operator.batch_calls == 0
        assert await stage.buffered() == []


async def test_per_document_episodes_cuts_incrementally_without_flush() -> None:
    async with _Stage(per_document_episodes=True) as stage:
        first = await stage.add_messages(
            [
                {
                    "content": "# Handover A\nUPS battery check.",
                    "timestamp": BASE_TS + 1,
                    "sender_id": "u1",
                    "role": "user",
                }
            ],
            final=False,
        )
        second = await stage.add_messages(
            [
                {
                    "content": "# Handover B\nHVAC humidity log.",
                    "timestamp": BASE_TS + 2,
                    "sender_id": "u1",
                    "role": "user",
                }
            ],
            final=False,
        )
        assert first.status == "extracted"
        assert len(first.cells) == 1
        assert second.status == "extracted"
        assert len(second.cells) == 1
        assert stage.operator.batch_calls == 0
        assert await stage.buffered() == []


async def test_collapsing_multi_document_session_logs_warning(
    monkeypatch: Any,
) -> None:
    warnings: list[tuple[str, dict[str, Any]]] = []

    def _capture_warning(event: str, **kwargs: Any) -> None:
        warnings.append((event, kwargs))

    monkeypatch.setattr(detection_mod.logger, "warning", _capture_warning)

    docs = [
        {
            "content": "# Doc 1\nShort markdown-headed document.",
            "timestamp": BASE_TS + 1,
            "sender_id": "u1",
            "role": "user",
        },
        {
            "content": "Plain text document " + ("x" * 1000),
            "timestamp": BASE_TS + 2,
            "sender_id": "u1",
            "role": "user",
        },
        {
            "content": [
                {"type": "file", "name": "report.pdf", "parsed_content": "PDF body"}
            ],
            "timestamp": BASE_TS + 3,
            "sender_id": "u1",
            "role": "user",
        },
    ]
    async with _Stage(per_document_episodes=False) as stage:
        outcome = await stage.add_messages(docs, final=True)
        assert len(outcome.cells) == 1

    collapsed = [w for w in warnings if w[0] == "boundary_multi_document_collapsed"]
    assert len(collapsed) == 1
    assert collapsed[0][1]["document_messages"] == 3
    assert collapsed[0][1]["total_messages"] == 3
    assert collapsed[0][1]["cells"] == 1


async def test_collapsing_short_chat_messages_does_not_warn(
    monkeypatch: Any,
) -> None:
    warnings: list[tuple[str, dict[str, Any]]] = []

    def _capture_warning(event: str, **kwargs: Any) -> None:
        warnings.append((event, kwargs))

    monkeypatch.setattr(detection_mod.logger, "warning", _capture_warning)

    chat = [
        {
            "content": "Hey, how are you?",
            "timestamp": BASE_TS + 1,
            "sender_id": "u1",
            "role": "user",
        },
        {
            "content": "Doing well, thanks!",
            "timestamp": BASE_TS + 2,
            "sender_id": "assistant",
            "role": "assistant",
        },
    ]
    async with _Stage(per_document_episodes=False) as stage:
        outcome = await stage.add_messages(chat, final=True)
        assert len(outcome.cells) == 1

    collapsed = [w for w in warnings if w[0] == "boundary_multi_document_collapsed"]
    assert collapsed == []


async def test_one_cell_plus_tail_does_not_warn(
    monkeypatch: Any,
) -> None:
    warnings: list[tuple[str, dict[str, Any]]] = []

    def _capture_warning(event: str, **kwargs: Any) -> None:
        warnings.append((event, kwargs))

    monkeypatch.setattr(detection_mod.logger, "warning", _capture_warning)

    docs = [
        {
            "content": "# Doc 1\nFirst document.",
            "timestamp": BASE_TS + 1,
            "sender_id": "u1",
            "role": "user",
        },
        {
            "content": "# Doc 2\nSecond document.",
            "timestamp": BASE_TS + 2,
            "sender_id": "u1",
            "role": "user",
        },
        {
            "content": "# Doc 3\nThird document.",
            "timestamp": BASE_TS + 3,
            "sender_id": "u1",
            "role": "user",
        },
    ]
    async with _Stage(
        per_document_episodes=False, cuts=Cuts(ends=[1], tail_start=1)
    ) as stage:
        outcome = await stage.add_messages(docs, final=False)
        assert len(outcome.cells) == 1
        assert len(await stage.buffered()) == 2

    collapsed = [w for w in warnings if w[0] == "boundary_multi_document_collapsed"]
    assert collapsed == []
