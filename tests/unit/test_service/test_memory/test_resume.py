"""#516: a pending memcell is re-extracted by ``resume_session``."""

from __future__ import annotations

import asyncio
import os
import stat

import pytest
from everalgo.types import ChatMessage, MemCell

from everos.infra.persistence.factories import build_stores
from everos.memory.extract.pipeline import CellOutcome
from everos.memory.models import Episode, MemcellRecord
from everos.memory.ports import NO_SOURCE_CHECK, Scope, SessionKey
from everos.service.memory._extraction import FinishedMemcells
from tests.fakes import make_memory_service
from tests.fakes.storage import Storage


async def test_startup_resume_timeout_continues_to_next_session(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:

    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    service = make_memory_service(stores=stores)
    called: list[str] = []
    cancelled = asyncio.Event()

    async def sessions(self):
        return [("a", "p", "slow"), ("a", "p", "fast")]

    async def resume(self, *, app_id, project_id, session_id):
        called.append(session_id)
        if session_id == "slow":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return 1

    service._resume_session_timeout = 0.01
    monkeypatch.setattr(type(stores.memcell), "pending_sessions", sessions)
    monkeypatch.setattr(type(service), "resume_session", resume)
    assert await service.resume_pending() == 1
    assert called == ["slow", "fast"]
    assert cancelled.is_set()
    report = service.resume_health()
    assert report is not None
    assert report["last_error"] == "Session resume timed out"
    assert report["timed_out_sessions"] == 1
    assert report["budget_exhausted"] is False


class _Pipeline:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.skips: list[tuple[str, frozenset[str]]] = []

    async def run_cell(self, ingested: object, prepared: object) -> CellOutcome:
        self.calls.append(prepared.memcell_id)  # type: ignore[attr-defined]
        self.skips.append(
            (prepared.memcell_id, prepared.skip_senders)  # type: ignore[attr-defined]
        )
        return CellOutcome(message_count=1)


class _Bus:
    async def publish(self, events: object) -> None:
        return None


async def test_resume_re_extracts_a_pending_memcell(storage: Storage) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    pipeline = _Pipeline()
    service = make_memory_service(
        stores=stores,
        user_pipeline=pipeline,
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
    )
    try:
        assert await service.resume_pending() == 1
    finally:
        await service.aclose()

    assert pipeline.calls == ["mc1"]
    assert await stores.memcell.find_pending_ids("s1", app_id="a", project_id="p") == []


async def test_resume_skips_rows_deleted_after_session_discovery(
    storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    session = SessionKey(app_id="a", project_id="p", session_id="s1")
    for owner in ("removed", "remaining"):
        item = ChatMessage(
            id=owner, role="user", content="hi", sender_id=owner, timestamp=1
        )
        await stores.memcell.insert_many(
            session,
            [
                MemcellRecord(
                    memcell_id=owner,
                    cell=MemCell(items=[item], timestamp=1_747_216_800_000),
                    raw_type="conversation",
                    message_ids=[owner],
                    sender_ids=[owner],
                ),
            ],
        )

    assert await stores.memcell.pending_sessions() == [("a", "p", "s1")]
    read_payloads = type(stores.memcell).find_by_ids
    read_pending = type(stores.memcell).find_pending_with_payload

    async def delete_between_reads(self, ids):
        await self.remove_owner(app_id="a", project_id="p", owner_id="removed")
        return await read_payloads(self, ids)

    async def delete_before_pending_read(self, session_id, **scope):
        await self.remove_owner(app_id="a", project_id="p", owner_id="removed")
        return await read_pending(self, session_id, **scope)

    monkeypatch.setattr(type(stores.memcell), "find_by_ids", delete_between_reads)
    monkeypatch.setattr(
        type(stores.memcell), "find_pending_with_payload", delete_before_pending_read
    )
    pipeline = _Pipeline()
    service = make_memory_service(
        stores=stores, user_pipeline=pipeline, agent_pipeline=_Pipeline(), bus=_Bus()
    )
    try:
        assert (
            await service.resume_session(app_id="a", project_id="p", session_id="s1")
            == 1
        )
        assert pipeline.calls == ["remaining"]
    finally:
        await service.aclose()


@pytest.mark.parametrize(
    "unreadable_first",
    [False, True],
    ids=["normal", "permission-error-then-retry"],
)
async def test_resume_skips_a_memcell_whose_episode_exists(
    storage: Storage, unreadable_first: bool
) -> None:
    """An unreadable episode scan must not make an existing episode look absent."""
    if unreadable_first and (
        os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0
    ):
        pytest.skip("POSIX non-root permission check")

    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    await stores.episode.append(
        Scope(app_id="a", project_id="p", owner_id="u1", owner_type="user"),
        Episode(
            owner_id="u1",
            episode="already written",
            timestamp=1_747_216_800_000,
            subject="Chat",
            summary="short",
            session_id="s1",
            sender_ids=["u1"],
            parent_id="mc1",
        ),
        only_if=NO_SOURCE_CHECK,
    )
    pipeline = _Pipeline()
    service = make_memory_service(
        stores=stores,
        user_pipeline=pipeline,
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
    )
    episode_dir = storage.root.users_dir("a", "p") / "u1" / "episodes"
    original_mode = stat.S_IMODE(episode_dir.stat().st_mode)
    try:
        if unreadable_first:
            episode_dir.chmod(0o300)
            try:
                with pytest.raises(PermissionError):
                    await service.resume_session(
                        app_id="a", project_id="p", session_id="s1"
                    )
            finally:
                episode_dir.chmod(original_mode)
            assert pipeline.calls == []
            assert await stores.memcell.find_pending_ids(
                "s1", app_id="a", project_id="p"
            ) == ["mc1"]

        assert (
            await service.resume_session(app_id="a", project_id="p", session_id="s1")
            == 1
        )
    finally:
        if unreadable_first:
            episode_dir.chmod(original_mode)
        await service.aclose()

    assert pipeline.calls == []
    assert await stores.memcell.find_pending_ids("s1", app_id="a", project_id="p") == []


async def test_two_concurrent_resumes_write_one_episode(storage: Storage) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    pipeline = _Pipeline()
    service = make_memory_service(
        stores=stores,
        user_pipeline=pipeline,
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
    )
    try:
        first, second = await asyncio.gather(
            service.resume_session(app_id="a", project_id="p", session_id="s1"),
            service.resume_session(app_id="a", project_id="p", session_id="s1"),
        )
    finally:
        await service.aclose()

    assert sorted([first, second]) == [0, 1]
    assert pipeline.calls == ["mc1"]


class _FlakyPipeline(_Pipeline):
    async def run_cell(self, ingested: object, prepared: object) -> CellOutcome:
        self.calls.append(prepared.memcell_id)  # type: ignore[attr-defined]
        if len(self.calls) == 1:
            raise RuntimeError("model down")
        return CellOutcome(message_count=1)


async def test_resume_retries_a_failed_memcell(storage: Storage) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    pipeline = _FlakyPipeline()
    service = make_memory_service(
        stores=stores,
        user_pipeline=pipeline,
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
    )
    try:
        assert (
            await service.resume_session(app_id="a", project_id="p", session_id="s1")
            == 1
        )
        assert await stores.memcell.find_pending_ids(
            "s1", app_id="a", project_id="p"
        ) == ["mc1"]
        assert (
            await service.resume_session(app_id="a", project_id="p", session_id="s1")
            == 1
        )
    finally:
        await service.aclose()

    assert pipeline.calls == ["mc1", "mc1"]
    assert await stores.memcell.find_pending_ids("s1", app_id="a", project_id="p") == []


async def test_resume_completes_a_partial_sender_fanout(storage: Storage) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(
                id="m1", role="user", content="one", sender_id="u1", timestamp=1
            ),
            ChatMessage(
                id="m2", role="user", content="two", sender_id="u2", timestamp=2
            ),
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1", "m2"],
                sender_ids=["u1", "u2"],
            )
        ],
    )
    await stores.episode.append(
        Scope(app_id="a", project_id="p", owner_id="u1", owner_type="user"),
        Episode(
            owner_id="u1",
            episode="already written",
            timestamp=1_747_216_800_000,
            subject="Chat",
            summary="short",
            session_id="s1",
            sender_ids=["u1"],
            parent_id="mc1",
        ),
        only_if=NO_SOURCE_CHECK,
    )
    pipeline = _Pipeline()
    service = make_memory_service(
        stores=stores,
        user_pipeline=pipeline,
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
    )
    try:
        assert (
            await service.resume_session(app_id="a", project_id="p", session_id="s1")
            == 1
        )
    finally:
        await service.aclose()

    assert pipeline.skips == [("mc1", frozenset({"u1"}))]


class _Eraser:
    async def erase(self, scope: Scope, removed: object) -> None:
        return None

    async def erase_owner(self, scope: Scope, kinds: object) -> None:
        return None


class _WritingPipeline:
    """A user pipeline that writes the episode a real one would write."""

    def __init__(self, stores: object) -> None:
        self._stores = stores

    async def run_cell(self, ingested: object, prepared: object) -> CellOutcome:
        for sender in prepared.sender_ids:  # type: ignore[attr-defined]
            if sender in prepared.skip_senders:  # type: ignore[attr-defined]
                continue
            await self._stores.episode.append(  # type: ignore[attr-defined]
                Scope(app_id="a", project_id="p", owner_id=sender, owner_type="user"),
                Episode(
                    owner_id=sender,
                    episode="resumed",
                    timestamp=1_747_216_800_000,
                    subject="Chat",
                    summary="short",
                    session_id="s1",
                    sender_ids=[sender],
                    parent_id=prepared.memcell_id,  # type: ignore[attr-defined]
                ),
                only_if=NO_SOURCE_CHECK,
            )
        return CellOutcome(message_count=1)


async def test_resume_does_not_resurrect_a_deleted_owner(storage: Storage) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    service = make_memory_service(
        stores=stores,
        user_pipeline=_WritingPipeline(stores),
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
        index_eraser=_Eraser(),
    )
    try:
        await service.delete(
            app_id="a", project_id="p", user_id="u1", agent_id=None, session_id=None
        )
        await service.resume_session(app_id="a", project_id="p", session_id="s1")
    finally:
        await service.aclose()

    scope = Scope(app_id="a", project_id="p", owner_id="u1", owner_type="user")
    assert await stores.episode.has_parent(scope, "mc1") is False


async def test_resume_keeps_the_other_sender_in_the_same_memcell(
    storage: Storage,
) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(
                id="m1", role="user", content="one", sender_id="u1", timestamp=1
            ),
            ChatMessage(
                id="m2", role="user", content="two", sender_id="u2", timestamp=2
            ),
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1", "m2"],
                sender_ids=["u1", "u2"],
            )
        ],
    )
    service = make_memory_service(
        stores=stores,
        user_pipeline=_WritingPipeline(stores),
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
        index_eraser=_Eraser(),
    )
    try:
        await service.delete(
            app_id="a", project_id="p", user_id="u1", agent_id=None, session_id=None
        )
        await service.resume_session(app_id="a", project_id="p", session_id="s1")
    finally:
        await service.aclose()

    assert (
        await stores.episode.has_parent(
            Scope(app_id="a", project_id="p", owner_id="u1", owner_type="user"),
            "mc1",
        )
        is False
    )
    assert await stores.episode.has_parent(
        Scope(app_id="a", project_id="p", owner_id="u2", owner_type="user"), "mc1"
    )


async def test_replacement_cut_retires_the_failed_original_in_one_transaction(
    storage: Storage,
) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    session = SessionKey(app_id="a", project_id="p", session_id="s1")
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        session,
        [
            MemcellRecord(
                memcell_id="old_failed",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    await stores.memcell.mark_delivery_state("old_failed", "failed")

    await stores.session_buffer.cut(
        session,
        [
            MemcellRecord(
                memcell_id="replacement",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
        tail=[],
        last_memcell_ts=None,
    )

    states = await stores.memcell.delivery_states(["old_failed", "replacement"])
    assert states == {"old_failed": "done", "replacement": "pending"}


async def test_replacement_cut_rolls_back_the_retirement(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    import everos.infra.persistence.sqlite._repos.session_cut as session_cut

    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    session = SessionKey(app_id="a", project_id="p", session_id="s1")
    cell = MemCell(
        items=[
            ChatMessage(id="m1", role="user", content="hi", sender_id="u1", timestamp=1)
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        session,
        [
            MemcellRecord(
                memcell_id="old_failed",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    await stores.memcell.mark_delivery_state("old_failed", "failed")

    async def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cut failed")

    monkeypatch.setattr(session_cut, "_replace_buffer", fail)
    with pytest.raises(RuntimeError, match="cut failed"):
        await stores.session_buffer.cut(
            session,
            [
                MemcellRecord(
                    memcell_id="replacement",
                    cell=cell,
                    raw_type="conversation",
                    message_ids=["m1"],
                    sender_ids=["u1"],
                )
            ],
            tail=[],
            last_memcell_ts=None,
        )

    states = await stores.memcell.delivery_states(["old_failed", "replacement"])
    assert states == {"old_failed": "failed"}


# ── Memcell recovery and resubmission ──────────────────────────────────
# These pin the TLA findings and the accepted retry/resubmission behavior.


class _NoExtractions:
    def accounted_for(self, ids: object) -> set[str]:
        return set()


class _NoEpisodes:
    async def find(self, where: object, limit: int = 1) -> list[object]:
        return []


class _NoEpisodeStore:
    async def has_parent(self, scope: object, parent_id: str) -> bool:
        return False


class _States:
    def __init__(self, states: dict[str, str]) -> None:
        self._states = states

    async def delivery_states(self, ids: list[str]) -> dict[str, str]:
        return {i: self._states[i] for i in ids if i in self._states}


async def test_finished_memcells_treats_done_as_finished() -> None:
    finished = await FinishedMemcells(
        _NoExtractions(),  # type: ignore[arg-type]
        _NoEpisodes(),  # type: ignore[arg-type]
        _NoEpisodeStore(),  # type: ignore[arg-type]
        _States({"mc1": "done"}),  # type: ignore[arg-type]
    )(["mc1"])
    assert "mc1" in finished


async def test_owner_delete_waits_for_resume_before_removing(
    storage: Storage,
) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    cell = MemCell(
        items=[
            ChatMessage(
                id="m1", role="user", content="one", sender_id="u1", timestamp=1
            ),
            ChatMessage(
                id="m2", role="user", content="two", sender_id="u2", timestamp=2
            ),
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1", "m2"],
                sender_ids=["u1", "u2"],
            )
        ],
    )

    class _DeleteDuringWrite(_WritingPipeline):
        def __init__(self, stores: object) -> None:
            super().__init__(stores)
            self.service: object | None = None
            self.delete_task: asyncio.Task[object] | None = None

        async def run_cell(self, ingested: object, prepared: object) -> CellOutcome:
            assert self.service is not None
            self.delete_task = asyncio.create_task(
                self.service.delete(  # type: ignore[attr-defined]
                    app_id="a",
                    project_id="p",
                    user_id="u1",
                    agent_id=None,
                    session_id=None,
                )
            )
            await asyncio.sleep(0.05)  # let the delete block on the session lock
            return await super().run_cell(ingested, prepared)

    pipeline = _DeleteDuringWrite(stores)
    service = make_memory_service(
        stores=stores,
        user_pipeline=pipeline,
        agent_pipeline=_Pipeline(),
        bus=_Bus(),
        index_eraser=_Eraser(),
    )
    pipeline.service = service
    try:
        await service.resume_session(app_id="a", project_id="p", session_id="s1")
        assert pipeline.delete_task is not None
        await pipeline.delete_task
    finally:
        await service.aclose()

    scope = Scope(app_id="a", project_id="p", owner_id="u1", owner_type="user")
    assert await stores.episode.has_parent(scope, "mc1") is False


async def test_replacement_cut_after_owner_delete_accepts_resubmission(
    storage: Storage,
) -> None:
    """Deletion clears existing input; it does not ban a later submission."""
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    session = SessionKey(app_id="a", project_id="p", session_id="s1")
    cell = MemCell(
        items=[
            ChatMessage(
                id="m1", role="user", content="one", sender_id="u1", timestamp=1
            ),
            ChatMessage(
                id="m2", role="user", content="two", sender_id="u2", timestamp=2
            ),
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        session,
        [
            MemcellRecord(
                memcell_id="old_failed",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1", "m2"],
                sender_ids=["u1", "u2"],
            )
        ],
    )
    await stores.memcell.mark_delivery_state("old_failed", "failed")
    await stores.memcell.remove_owner(app_id="a", project_id="p", owner_id="u1")
    remaining = (await stores.memcell.find_by_ids(["old_failed"]))[0]
    assert [item.sender_id for item in remaining.items] == ["u2"]

    await stores.session_buffer.cut(
        session,
        [
            MemcellRecord(
                memcell_id="replacement",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1", "m2"],
                sender_ids=["u1", "u2"],
            )
        ],
        tail=[],
        last_memcell_ts=None,
    )

    replacement = (await stores.memcell.find_by_ids(["replacement"]))[0]
    assert [item.sender_id for item in replacement.items] == ["u1", "u2"]


async def test_replacement_cut_requires_the_exact_message_set(
    storage: Storage,
) -> None:
    """Characterisation: a partial resend does not retire the failed row.

    Retry duplicates are accepted; keep the exact-set retirement behavior
    visible without adding a separate overlap-ownership mechanism.
    """
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    session = SessionKey(app_id="a", project_id="p", session_id="s1")
    cell = MemCell(
        items=[
            ChatMessage(
                id="m1", role="user", content="one", sender_id="u1", timestamp=1
            ),
            ChatMessage(
                id="m2", role="user", content="two", sender_id="u1", timestamp=2
            ),
        ],
        timestamp=1_747_216_800_000,
    )
    await stores.memcell.insert_many(
        session,
        [
            MemcellRecord(
                memcell_id="old_failed",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1", "m2"],
                sender_ids=["u1"],
            )
        ],
    )
    await stores.memcell.mark_delivery_state("old_failed", "failed")

    await stores.session_buffer.cut(
        session,
        [
            MemcellRecord(
                memcell_id="replacement",
                cell=cell,
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
        tail=[],
        last_memcell_ts=None,
    )

    states = await stores.memcell.delivery_states(["old_failed", "replacement"])
    assert states == {"old_failed": "failed", "replacement": "pending"}


class _FailedRow:
    def __init__(self, *, case_extracted_at: object = None) -> None:
        self.memcell_id = "mc1"
        self.app_id = "a"
        self.project_id = "p"
        self.sender_ids_json = '["u1"]'
        self.case_extracted_at = case_extracted_at


class _FailedMemcells:
    def __init__(self, row: _FailedRow) -> None:
        self._row = row

    async def delivery_states(self, ids: list[str]) -> dict[str, str]:
        return {"mc1": "failed"}

    async def find_by_ids(self, ids: list[str]) -> list[_FailedRow]:
        return [self._row]


class _EpisodeStoreWithParent:
    async def has_parent(self, scope: object, parent_id: str) -> bool:
        return True


class _EpisodeStoreWithoutParent:
    async def has_parent(self, scope: object, parent_id: str) -> bool:
        return False


async def test_finished_memcells_failed_with_a_markdown_episode() -> None:
    finished = await FinishedMemcells(
        _NoExtractions(),  # type: ignore[arg-type]
        _NoEpisodes(),  # type: ignore[arg-type]
        _EpisodeStoreWithParent(),  # type: ignore[arg-type]
        _FailedMemcells(_FailedRow()),  # type: ignore[arg-type]
    )(["mc1"])
    assert "mc1" in finished


async def test_finished_memcells_failed_with_an_agent_case() -> None:
    finished = await FinishedMemcells(
        _NoExtractions(),  # type: ignore[arg-type]
        _NoEpisodes(),  # type: ignore[arg-type]
        _EpisodeStoreWithoutParent(),  # type: ignore[arg-type]
        _FailedMemcells(_FailedRow(case_extracted_at=object())),  # type: ignore[arg-type]
    )(["mc1"])
    assert "mc1" in finished


async def test_startup_resume_budget_exhaustion_leaves_work_pending(
    storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from everos.entrypoints.api import create_app
    from tests.fakes import make_application

    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="slow"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=MemCell(
                    items=[
                        ChatMessage(
                            id="m1",
                            role="user",
                            content="hi",
                            sender_id="u1",
                            timestamp=1,
                        )
                    ],
                    timestamp=1_747_216_800_000,
                ),
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )

    records = await stores.memcell.find_by_ids(["mc1"])
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="zz-next"),
        [
            MemcellRecord(
                memcell_id="mc2",
                cell=records[0],
                raw_type="conversation",
                message_ids=["m2"],
                sender_ids=["u1"],
            )
        ],
    )

    class StallOnce(_Pipeline):
        entered = False

        async def run_cell(self, ingested: object, prepared: object) -> CellOutcome:
            if not self.entered:
                self.entered = True
                await asyncio.Event().wait()
            return await super().run_cell(ingested, prepared)

    pipeline = StallOnce()
    service = make_memory_service(stores=stores, user_pipeline=pipeline, bus=_Bus())
    store_type = type(stores.memcell)
    pending_sessions = store_type.pending_sessions

    async def ordered_sessions(self):
        return sorted(await pending_sessions(self))

    monkeypatch.setattr(store_type, "pending_sessions", ordered_sessions)

    service._resume_budget = 0.2
    service._resume_session_timeout = 10.0
    assert await service.resume_pending() == 0
    assert pipeline.entered
    assert pipeline.calls == []
    app = create_app(application=make_application(memory=service))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    report = response.json()["resume"]
    assert report["last_error"] == "Startup resume budget exhausted"
    assert report["pending_memcells"] is None
    assert report["failed_memcells"] is None
    assert report["status"] == "incomplete"
    assert report["budget_exhausted"] is True
    assert await stores.memcell.delivery_states(["mc1", "mc2"]) == {
        "mc1": "pending",
        "mc2": "pending",
    }

    service._resume_budget = 5.0
    assert await service.resume_pending() == 2
    assert pipeline.calls == ["mc1", "mc2"]
    assert await stores.memcell.delivery_states(["mc1"]) == {"mc1": "done"}
    await service.aclose()


async def test_pending_rows_leave_an_explanation(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    await stores.memcell.insert_many(
        SessionKey(app_id="a", project_id="p", session_id="s1"),
        [
            MemcellRecord(
                memcell_id="mc1",
                cell=MemCell(
                    items=[
                        ChatMessage(
                            id="m1",
                            role="user",
                            content="hi",
                            sender_id="u1",
                            timestamp=1,
                        )
                    ],
                    timestamp=1_747_216_800_000,
                ),
                raw_type="conversation",
                message_ids=["m1"],
                sender_ids=["u1"],
            )
        ],
    )
    service = make_memory_service(stores=stores)

    async def leave_pending(self, *, app_id, project_id, session_id):
        return 0

    monkeypatch.setattr(type(service), "resume_session", leave_pending)
    try:
        await service.resume_pending()
        report = service.resume_health()
        assert report is not None
        assert report["status"] == "incomplete"
        assert report["pending_memcells"] == 1
        assert report["failed_memcells"] == 0
        assert report["timed_out_sessions"] == 0
        assert report["budget_exhausted"] is False
        assert report["last_error"] == "Pending memcells remain"
    finally:
        await service.aclose()


async def test_health_exposes_the_resume_result(storage: Storage) -> None:
    from httpx import ASGITransport, AsyncClient

    from everos.entrypoints.api import create_app
    from tests.fakes import make_application

    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    service = make_memory_service(stores=stores)
    assert await service.resume_pending() == 0

    app = create_app(application=make_application(memory=service))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    resume = response.json()["resume"]
    assert resume["status"] == "complete"
    assert resume["timed_out_sessions"] == 0
    assert resume["failed_sessions"] == 0
    assert resume["budget_exhausted"] is False
    assert resume["pending_memcells"] == 0
    assert resume["failed_memcells"] == 0
    assert resume["last_error"] is None


async def test_startup_resume_isolates_a_failing_session(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    await storage.create_schema()
    stores = build_stores(storage.root, storage.sqlite)
    service = make_memory_service(stores=stores)
    called: list[str] = []

    async def sessions(self):
        return [("a", "p", "bad"), ("a", "p", "good")]

    async def resume(self, *, app_id, project_id, session_id):
        called.append(session_id)
        if session_id == "bad":
            raise ValueError("broken payload")
        return 1

    monkeypatch.setattr(type(stores.memcell), "pending_sessions", sessions)
    monkeypatch.setattr(type(service), "resume_session", resume)

    assert await service.resume_pending() == 1
    assert called == ["bad", "good"]
    report = service.resume_health()
    assert report is not None
    assert report["status"] == "incomplete"
    assert report["failed_sessions"] == 1
    assert report["timed_out_sessions"] == 0
    assert report["last_error"] == "Session resume failed: ValueError"
    assert "broken payload" not in report["last_error"]
    await service.aclose()
