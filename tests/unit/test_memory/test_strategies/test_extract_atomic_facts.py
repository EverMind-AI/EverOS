"""``extract_atomic_facts``: one extraction per episode, written under every copy.

The fan-out cases run the real everalgo ``AtomicFactExtractor`` over the
repo's fake LLM; the others stub the extractor to pin its arguments.
"""

from __future__ import annotations

from datetime import timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import structlog.testing
from everalgo.types import AtomicFact

from everos.memory.deps import MemoryDeps
from everos.memory.events import (
    AtomicFactsExtracted,
    EpisodeCopy,
    EpisodeExtracted,
    ReflectedEpisode,
    ReflectionContext,
)
from everos.memory.ports import NO_SOURCE_CHECK
from everos.memory.strategies import EXTRACT_ATOMIC_FACTS_SPEC, extract_atomic_facts
from tests.fakes import make_deps, seed_sources, user_track_llm, user_track_script
from tests.fakes.stores import InMemoryAtomicFactStore

_EXTRACTOR = "everos.memory.strategies.extract_atomic_facts.AtomicFactExtractor"


def _fact(text: str) -> AtomicFact:
    return AtomicFact(owner_id=None, content=text, timestamp=1_700_000_000_000)


def _event(
    *,
    owner_id: str = "u_alice",
    entry_id: str = "ep_20260517_0001",
    memcell_id: str = "mc_a",
    session_id: str = "s1",
    episode_text: str = "alice likes hiking and lives in tokyo",
    episode_timestamp_ms: int = 1_700_000_000_000,
    **extra: object,
) -> EpisodeExtracted:
    return EpisodeExtracted(
        memcell_id=memcell_id,
        episode_text=episode_text,
        episode_timestamp_ms=episode_timestamp_ms,
        copies=[EpisodeCopy(owner_id=owner_id, entry_id=entry_id)],
        session_id=session_id,
        **extra,
    )


_COPIES = [
    EpisodeCopy(owner_id="u_alice", entry_id="ep_20260517_0001"),
    EpisodeCopy(owner_id="u_bob", entry_id="ep_20260517_0007"),
]


def _two_owner_event() -> EpisodeExtracted:
    return EpisodeExtracted(
        memcell_id="mc_a",
        episode_text="Alice and Bob planned a Kyoto trip.",
        episode_timestamp_ms=1_700_000_000_000,
        copies=_COPIES,
        session_id="s1",
    )


def test_spec() -> None:
    spec = EXTRACT_ATOMIC_FACTS_SPEC
    assert spec.name == "extract_atomic_facts"
    assert EpisodeExtracted in spec.trigger.on
    assert spec.emits == frozenset({AtomicFactsExtracted})
    assert spec.max_retries == 2


async def test_extracts_from_episode_text_and_writes_under_event_owner() -> None:
    """Single LLM call on episode_text; all facts written under event.owner_id."""
    deps = seed_sources(
        make_deps(), memcell_id="mc_a", episode_entry_id="ep_20260517_0001"
    )
    facts = [
        _fact("alice mentioned a weekend trip to tokyo"),
        _fact("alice said she needs hiking gear"),
    ]
    with (
        patch(_EXTRACTOR) as extractor_cls,
        structlog.testing.capture_logs() as captured,
    ):
        extractor_cls.return_value.aextract_from_text = AsyncMock(return_value=facts)
        events = await extract_atomic_facts(_event(), deps)

    # Exactly one LLM call with the episode text.
    extractor_cls.assert_called_once_with(llm=deps.llms.atomic_fact)
    call = extractor_cls.return_value.aextract_from_text.call_args
    assert call.args[0] == "alice likes hiking and lives in tokyo"
    assert call.kwargs["timestamp"] == 1_700_000_000_000

    # Single owner → one batch with 2 facts, under the event's scope.
    stored = deps.stores.atomic_fact.records
    assert len(stored) == 2
    assert {s.scope.owner_id for s in stored} == {"u_alice"}
    assert {(s.scope.app_id, s.scope.project_id) for s in stored} == {
        ("default", "default")
    }
    assert all(s.item.session_id == "s1" for s in stored)
    assert all(s.item.parent_id == "ep_20260517_0001" for s in stored)
    assert sorted(s.item.content for s in stored) == [
        "alice mentioned a weekend trip to tokyo",
        "alice said she needs hiking gear",
    ]

    (done,) = events
    assert isinstance(done, AtomicFactsExtracted)
    assert done.episode_entry_id == "ep_20260517_0001"
    assert done.fact_entry_ids == [s.ref.entry_id for s in stored]
    assert done.source == "pipeline"

    record = next(e for e in captured if e.get("event") == "atomic_facts_extracted")
    assert record["count"] == 2
    assert record["owners"] == 1


async def test_no_facts_writes_nothing_but_still_reports() -> None:
    deps = make_deps()
    with (
        patch(_EXTRACTOR) as extractor_cls,
        structlog.testing.capture_logs() as captured,
    ):
        extractor_cls.return_value.aextract_from_text = AsyncMock(return_value=[])
        events = await extract_atomic_facts(_event(), deps)

    record = next(e for e in captured if e.get("event") == "atomic_facts_extracted")
    assert record["count"] == 0
    assert deps.stores.atomic_fact.records == []
    (done,) = events
    assert done.fact_entry_ids == []


async def test_reflection_context_is_carried_through() -> None:
    context = ReflectionContext(
        cluster_id="cl_1",
        mode="init",
        source_members=[("ep_1", "episode")],
        episodes=[ReflectedEpisode(entry_id="ep_1", md_path="a.md", parent_id="mc_1")],
        merged_episode="merged",
        last_ts=1,
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract_from_text = AsyncMock(return_value=[])
        (done,) = await extract_atomic_facts(
            _event(source="reflection", reflection=context), make_deps()
        )

    assert done.source == "reflection"
    assert done.reflection == context


@pytest.mark.parametrize("language", ["Chinese", None])
async def test_facts_are_written_in_the_episode_language(
    language: str | None,
) -> None:
    """The event's language is the extractor's output language, and the run's
    log line names it; ``None`` lets the extractor infer its own."""
    deps = make_deps()
    with (
        patch(_EXTRACTOR) as extractor_cls,
        structlog.testing.capture_logs() as captured,
    ):
        extractor_cls.return_value.aextract_from_text = AsyncMock(return_value=[])
        await extract_atomic_facts(_event(language=language), deps)

    call = extractor_cls.return_value.aextract_from_text.call_args
    assert call.kwargs["output_language"] == language
    record = next(e for e in captured if e.get("event") == "atomic_facts_extracted")
    assert record["language"] == language


async def test_reflection_fact_skips_memcell_check() -> None:
    """A22: a Reflection event's ``memcell_id`` is the merged episode's id, not
    a memcell. Its facts are written while that episode is in md, although no
    memcell carries the id."""
    merged = "ep_20260517_0009"
    deps = seed_sources(make_deps(), memcell_id="mc_other", episode_entry_id=merged)
    event = _event(memcell_id=merged, entry_id=merged, source="reflection")
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract_from_text = AsyncMock(
            return_value=[_fact("x")]
        )
        (out,) = await extract_atomic_facts(event, deps)

    assert len(out.fact_entry_ids) == 1


async def test_fact_dropped_when_episode_gone() -> None:
    """Spec 2 R3: a single-id deletion removed the parent episode from md."""
    deps = seed_sources(make_deps(), memcell_id="mc_a")  # episode not in md
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract_from_text = AsyncMock(
            return_value=[_fact("x")]
        )
        (out,) = await extract_atomic_facts(_event(), deps)

    assert out.fact_entry_ids == []
    assert deps.stores.atomic_fact.records == []  # type: ignore[attr-defined]


async def test_fact_dropped_when_episode_replaced_during_extraction() -> None:
    """Reflection retires the source while the extractor is still running."""
    event = _event()
    (copy,) = event.copies
    scope = event.owner_scope(copy)
    deps = seed_sources(
        make_deps(), memcell_id=event.memcell_id, episode_entry_id=copy.entry_id
    )
    episodes = deps.stores.episode
    (source,) = await episodes.read_many(scope, [copy.entry_id])

    async def extract(*args: Any, **kwargs: Any) -> list[AtomicFact]:
        assert await episodes.deprecate(
            scope,
            entries=[(source.ref.md_path, copy.entry_id)],
            replaced_by="ep_20260517_0009",
            only_if=NO_SOURCE_CHECK,
        )
        return [_fact("alice likes hiking")]

    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract_from_text = extract
        (out,) = await extract_atomic_facts(event, deps)

    assert out.fact_entry_ids == []
    assert _fact_store(deps).records == []


async def test_facts_see_times_in_the_configured_zone() -> None:
    zone = timezone(timedelta(hours=8))
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract_from_text = AsyncMock(return_value=[])
        await extract_atomic_facts(_event(), make_deps(tz=zone))

    assert extractor_cls.return_value.aextract_from_text.call_args.kwargs["tz"] is zone


def _fact_store(deps: MemoryDeps) -> InMemoryAtomicFactStore:
    store = deps.stores.atomic_fact
    assert isinstance(store, InMemoryAtomicFactStore)
    return store


def _two_owner_deps(**kwargs: Any) -> MemoryDeps:
    """Both copies of ``mc_a`` in md, and the memcell."""
    deps = make_deps(**kwargs)
    for copy in _COPIES:
        seed_sources(
            deps,
            memcell_id="mc_a",
            episode_entry_id=copy.entry_id,
            owner_id=copy.owner_id,
        )
    return deps


async def test_one_extraction_is_written_under_every_copys_owner() -> None:
    """One model call; each owner gets every fact, parented to their own copy,
    and one ``AtomicFactsExtracted`` per copy, in the event's order."""
    llm = user_track_llm()
    deps = _two_owner_deps(llm=llm)
    scripted = user_track_script("atomic_facts")

    events = await extract_atomic_facts(_two_owner_event(), deps)

    assert [c.response_format.__name__ for c in llm.calls] == ["_AtomicFactsReply"]
    stored = _fact_store(deps).records
    for copy in _COPIES:
        own = [s for s in stored if s.scope.owner_id == copy.owner_id]
        assert len(own) == 3
        assert {s.item.parent_id for s in own} == {copy.entry_id}
        assert all(s.item.content in scripted for s in own)
    assert [(e.owner_id, e.episode_entry_id) for e in events] == [
        (c.owner_id, c.entry_id) for c in _COPIES
    ]
    assert all(isinstance(e, AtomicFactsExtracted) for e in events)
    assert [len(e.fact_entry_ids) for e in events] == [3, 3]


async def test_a_copy_deleted_meanwhile_gets_no_facts_the_others_do() -> None:
    """Each owner's write keeps its own source check."""
    deps = _two_owner_deps(llm=user_track_llm())
    event = _two_owner_event()
    await deps.stores.episode.remove(
        event.owner_scope(_COPIES[1]), ["ep_20260517_0007"]
    )

    events = await extract_atomic_facts(event, deps)

    owners = {s.scope.owner_id for s in _fact_store(deps).records}
    assert owners == {"u_alice"}
    assert [(e.owner_id, len(e.fact_entry_ids)) for e in events] == [
        ("u_alice", 3),
        ("u_bob", 0),
    ]
