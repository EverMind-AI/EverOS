"""Tests for :class:`ReflectionOrchestrator` and :class:`ReflectionFinisher`.

Every storage dependency is a mock of its port. Tests verify:
- candidate selection filtering logic (INIT vs UPDATE)
- full INIT-mode merge, returning the merged episode with its context
- UPDATE-mode old_episode passthrough
- the finisher deprecates in markdown only (episodes and their facts),
  never in the index — the cascade carries it there
- LLM failure skips cluster gracefully
- empty candidates return empty list
- the merge language: the owner's profile language, else the members' vote,
  else read off the merged text; pinned on the merged episode and its event
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
import structlog.testing
from everalgo.testing import FakeLLMClient
from everalgo.user_memory import EpisodeReflector

from everos.core.locks import LOCKS
from everos.infra.persistence.lancedb import render_predicate
from everos.memory._partition_locks import _reset_for_tests
from everos.memory.events import EpisodeExtracted, ReflectedEpisode, ReflectionContext
from everos.memory.models import AtomicFact, Cluster, Episode, Profile
from everos.memory.ports import MemoryRef, Scope, SearchHit, Stored
from everos.memory.reflection import ReflectionFinisher, ReflectionOrchestrator
from everos.memory.reflection._language import LanguageChoice
from everos.memory.reflection.orchestrator import _MAX_CLUSTERS_PER_RUN

_SCOPE = Scope(
    app_id="default", project_id="default", owner_id="u_alice", owner_type="user"
)


@pytest.fixture(autouse=True)
def _isolate_locks() -> None:
    _reset_for_tests()


# ── Helpers ───────────────────────────────────────────────────────────────


@dataclass
class _FakeAlgoResult:
    """Minimal stand-in for ``everalgo.types.Episode``."""

    owner_id: str | None
    episode: str
    subject: str
    timestamp: int
    summary: str = "merged summary"


def _fact_hit(entry_id: str, md_path: str) -> SearchHit[AtomicFact]:
    """A filtered-scan match of one live atomic fact."""
    return SearchHit(
        stored=Stored(
            ref=MemoryRef(id=f"u_alice_{entry_id}", entry_id=entry_id, md_path=md_path),
            scope=_SCOPE,
            item=AtomicFact(
                owner_id="u_alice",
                content="a fact",
                timestamp=0,
                parent_id="ep_20260601_0001",
            ),
        ),
        score=None,
    )


def _stored_episode(
    entry_id: str = "ep_20260601_0001",
    parent_id: str = "mc_aaa",
    parent_type: str = "memcell",
    episode: str = "test episode text",
    md_path: str = "default_app/default_project/users/u_alice/episodes/e.md",
    language: str | None = None,
) -> Stored[Episode]:
    return Stored(
        ref=MemoryRef(id=f"u_alice_{entry_id}", entry_id=entry_id, md_path=md_path),
        scope=_SCOPE,
        item=Episode(
            owner_id="u_alice",
            episode=episode,
            summary="",
            timestamp=1_780_272_000_000,
            subject="test subject",
            session_id="s_test",
            parent_id=parent_id,
            parent_type=parent_type,  # type: ignore[arg-type]
            language=language,
        ),
    )


def _clusters(*sizes: tuple[str, int]) -> list[Cluster]:
    """Clusters with ``n`` placeholder members each."""
    return [
        Cluster(
            id=cid,
            centroid=(0.0,),
            last_ts=0,
            members=[f"{cid}_m{i}" for i in range(n)],
        )
        for cid, n in sizes
    ]


def _merged_ref(entry_id: str) -> MemoryRef:
    return MemoryRef(
        id=f"u_alice_{entry_id}",
        entry_id=entry_id,
        md_path="default_app/default_project/users/u_alice/episodes/m.md",
    )


@dataclass
class _Ports:
    cluster_store: MagicMock
    episode_store: MagicMock
    episode_index: MagicMock
    atomic_fact_store: MagicMock
    atomic_fact_index: MagicMock
    report_store: MagicMock
    reflector: MagicMock
    embedder: MagicMock
    memcell_store: MagicMock
    profile_store: MagicMock

    def orchestrator(
        self, custom_instructions: str | None = None
    ) -> ReflectionOrchestrator:
        return ReflectionOrchestrator(
            cluster_store=self.cluster_store,
            episode_store=self.episode_store,
            episode_index=self.episode_index,
            memcell_store=self.memcell_store,
            report_store=self.report_store,
            profile_store=self.profile_store,
            reflector=self.reflector,
            custom_instructions=custom_instructions,
        )

    def finisher(self) -> ReflectionFinisher:
        return ReflectionFinisher(
            cluster_store=self.cluster_store,
            episode_store=self.episode_store,
            atomic_fact_store=self.atomic_fact_store,
            atomic_fact_index=self.atomic_fact_index,
            report_store=self.report_store,
            embedder=self.embedder,
        )


@pytest.fixture
def ports() -> _Ports:
    ports = _Ports(*(MagicMock() for _ in range(10)))
    ports.profile_store.read = AsyncMock(return_value=None)
    # Nothing was deleted: every source is still in md, every memcell exists.
    ports.episode_store.exists = AsyncMock(side_effect=lambda _scope, ids: set(ids))
    ports.memcell_store.find_by_ids = AsyncMock(
        side_effect=lambda ids: [object()] * len(ids)
    )
    return ports


def _arm_cluster_flow(
    ports: _Ports,
    *,
    cluster_id: str,
    members: list[tuple[str, str]],
    episodes: list[Stored[Episode]],
    merged_entry_id: str,
    reflected: set[str] | None = None,
) -> None:
    """Wire every port call one successful cluster merge makes."""
    ports.report_store.reflected_cluster_ids = AsyncMock(
        return_value=reflected or set()
    )
    ports.cluster_store.list_for_owner = AsyncMock(
        return_value=_clusters((cluster_id, len(members)))
    )
    ports.episode_index.orphans = AsyncMock(return_value=[])
    ports.cluster_store.members = AsyncMock(return_value=members)
    ports.episode_index.find_by_entry_ids = AsyncMock(return_value=episodes)
    ports.reflector.areflect = AsyncMock(
        return_value=_FakeAlgoResult(
            owner_id=None,
            episode="merged episode text",
            subject="merged subject",
            timestamp=1717200000000,
        )
    )
    ports.episode_store.append_many = AsyncMock(
        return_value=[_merged_ref(merged_entry_id)]
    )
    ports.episode_store.deprecate = AsyncMock()
    ports.atomic_fact_index.find = AsyncMock(return_value=[])
    ports.atomic_fact_store.deprecate = AsyncMock()
    ports.cluster_store.replace_members = AsyncMock()
    ports.embedder.embed = AsyncMock(return_value=[0.1] * 1024)
    ports.report_store.create = AsyncMock()


async def _unchanged() -> bool:
    """A source check that passes: nothing was deleted."""
    return True


# ── Tests ─────────────────────────────────────────────────────────────────


async def test_select_candidates_init_and_update(ports: _Ports) -> None:
    """Unreflected clusters with >=2 members are INIT candidates.
    Reflected clusters with >1 member are UPDATE candidates.
    """
    ports.report_store.reflected_cluster_ids = AsyncMock(return_value={"cl_reflected"})
    ports.cluster_store.list_for_owner = AsyncMock(
        return_value=_clusters(
            ("cl_new_3", 3),
            ("cl_new_1", 1),  # only 1 member -> skip
            ("cl_reflected", 2),  # reflected + 2 members -> UPDATE
            ("cl_reflected_1", 1),  # reflected + 1 member -> skip
        )
    )

    result = await ports.orchestrator()._select_candidates(
        scope=_SCOPE, kind="user_memory"
    )

    assert result == ["cl_new_3", "cl_reflected"]
    ports.cluster_store.list_for_owner.assert_awaited_once_with(_SCOPE, "user_memory")


async def test_select_candidates_respects_max_limit(ports: _Ports) -> None:
    """More than ``_MAX_CLUSTERS_PER_RUN`` candidates are truncated."""
    ports.report_store.reflected_cluster_ids = AsyncMock(return_value=set())
    ports.cluster_store.list_for_owner = AsyncMock(
        return_value=_clusters(
            *((f"cl_{i:03d}", i + 2) for i in range(_MAX_CLUSTERS_PER_RUN + 5))
        )
    )

    result = await ports.orchestrator()._select_candidates(
        scope=_SCOPE, kind="user_memory"
    )

    assert len(result) == _MAX_CLUSTERS_PER_RUN


async def test_empty_candidates_returns_empty(ports: _Ports) -> None:
    """No qualifying clusters -> run() returns empty list immediately."""
    ports.report_store.reflected_cluster_ids = AsyncMock(return_value=set())
    ports.cluster_store.list_for_owner = AsyncMock(
        return_value=_clusters(("cl_only_one", 1))
    )

    merged = await ports.orchestrator().run(scope=_SCOPE)

    assert merged == []


async def test_deprecate_facts_patches_fact_files_scoped_to_the_project(
    ports: _Ports,
) -> None:
    """``parent_id`` restarts per (app, project, day), so the fact lookup
    carries the scope; the marks land in each fact's own md file."""
    scope = Scope(
        app_id="claude-code", project_id="alpha", owner_id="u_alice", owner_type="user"
    )
    ports.atomic_fact_index.find = AsyncMock(
        return_value=[
            _fact_hit(eid, md_path)
            for eid, md_path in (
                ("af_1", "facts/a.md"),
                ("af_2", "facts/a.md"),
                ("af_3", "facts/b.md"),
            )
        ]
    )
    ports.atomic_fact_store.deprecate = AsyncMock()

    marked = await ports.finisher()._deprecate_facts(
        scope=scope,
        parent_ids={"ep_20260601_0001"},
        merged_entry_id="ep_20260614_0001",
        only_if=_unchanged,
    )

    assert marked == 3
    rendered = render_predicate(ports.atomic_fact_index.find.await_args.args[0])
    assert "(app_id = 'claude-code')" in rendered
    assert "(project_id = 'alpha')" in rendered
    assert "'ep_20260601_0001'" in rendered
    assert "deprecated_by IS NULL" in rendered
    ports.atomic_fact_store.deprecate.assert_awaited_once_with(
        scope,
        entries=[
            ("facts/a.md", "af_1"),
            ("facts/a.md", "af_2"),
            ("facts/b.md", "af_3"),
        ],
        replaced_by="ep_20260614_0001",
        only_if=ANY,
    )


async def test_deprecate_facts_without_parents_reads_nothing(ports: _Ports) -> None:
    ports.atomic_fact_index.find = AsyncMock()

    marked = await ports.finisher()._deprecate_facts(
        scope=_SCOPE, parent_ids=set(), merged_entry_id="ep_m", only_if=_unchanged
    )

    assert marked == 0
    ports.atomic_fact_index.find.assert_not_awaited()


async def test_merged_episode_is_written_with_a_cluster_parent(ports: _Ports) -> None:
    ports.episode_store.append_many = AsyncMock(return_value=[_merged_ref("ep_m")])

    entry_id = await ports.orchestrator()._write_merged_episode(
        cluster_id="cl_abc",
        scope=_SCOPE,
        algo_result=_FakeAlgoResult(  # type: ignore[arg-type]
            owner_id=None, episode="merged text", subject="topic", timestamp=0
        ),
        last_ts=1_780_272_000_000,
        language=LanguageChoice("Japanese", "profile"),
        only_if=_unchanged,
    )

    assert entry_id == "ep_m"
    scope, (merged,) = ports.episode_store.append_many.await_args.args
    assert scope == _SCOPE
    assert merged == Episode(
        owner_id="u_alice",
        episode="merged text",
        summary="merged summary",
        timestamp=1_780_272_000_000,
        subject="topic",
        parent_id="cl_abc",
        parent_type="cluster",
        language="Japanese",
    )


async def test_run_init_mode_merges_and_deprecates(ports: _Ports) -> None:
    """Full INIT flow: 2 episode members -> merge -> write -> (facts) ->
    finish: deprecate both originals and move the cluster onto the merge."""
    ep1 = _stored_episode(entry_id="ep_20260601_0001", parent_id="mc_001")
    ep2 = _stored_episode(entry_id="ep_20260601_0002", parent_id="mc_002")
    _arm_cluster_flow(
        ports,
        cluster_id="cl_abc",
        members=[("ep_20260601_0001", "episode"), ("ep_20260601_0002", "episode")],
        episodes=[ep1, ep2],
        merged_entry_id="ep_20260614_0001",
    )

    (merged,) = await ports.orchestrator().run(scope=_SCOPE)

    # Reflector was called in INIT mode (no old_episode kwarg).
    ports.reflector.areflect.assert_awaited_once()
    assert "old_episode" not in (ports.reflector.areflect.call_args.kwargs or {})
    ports.episode_store.append_many.assert_awaited_once()
    assert isinstance(merged, EpisodeExtracted)
    assert merged.source == "reflection"
    assert merged.session_id is None
    assert merged.reflection is not None
    assert merged.reflection.mode == "init"
    (copy,) = merged.copies  # one merged episode, under the reflected owner
    assert copy.owner_id == "u_alice"
    # Nothing is retired before the merged episode's facts exist.
    ports.episode_store.deprecate.assert_not_called()

    report = await ports.finisher().finish(
        scope=_SCOPE,
        merged_entry_id=copy.entry_id,
        context=merged.reflection,
    )

    ports.episode_store.deprecate.assert_awaited_once_with(
        _SCOPE,
        entries=[
            (ep1.ref.md_path, "ep_20260601_0001"),
            (ep2.ref.md_path, "ep_20260601_0002"),
        ],
        replaced_by="ep_20260614_0001",
        only_if=ANY,
    )
    replace = ports.cluster_store.replace_members.await_args
    assert replace.args == ("cl_abc",)
    assert replace.kwargs["removed"] == {"ep_20260601_0001", "ep_20260601_0002"}
    assert (replace.kwargs["added"], replace.kwargs["member_type"]) == (
        "ep_20260614_0001",
        "episode",
    )
    ports.report_store.create.assert_awaited_once_with(report)


async def test_run_update_mode_uses_old_episode(ports: _Ports) -> None:
    """UPDATE flow: cluster has 1 merged episode + 1 original episode."""
    old_merged = _stored_episode(
        entry_id="ep_20260612_0001",
        parent_id="cl_update",
        parent_type="cluster",
        episode="old merged text",
    )
    new_ep = _stored_episode(
        entry_id="ep_20260613_0001", parent_id="mc_004", episode="new episode text"
    )
    _arm_cluster_flow(
        ports,
        cluster_id="cl_update",
        members=[("ep_20260612_0001", "episode"), ("ep_20260613_0001", "episode")],
        episodes=[new_ep, old_merged],
        merged_entry_id="ep_20260614_0002",
        reflected={"cl_update"},
    )

    (merged,) = await ports.orchestrator().run(scope=_SCOPE)

    ports.reflector.areflect.assert_awaited_once()
    _, kwargs = ports.reflector.areflect.call_args
    assert "old_episode" in kwargs
    assert merged.reflection is not None
    assert merged.reflection.mode == "update"


# ── The merge language ────────────────────────────────────────────────────


def _arm_two_members(ports: _Ports, *languages: str | None) -> None:
    """One INIT-mergeable cluster whose two members stored ``languages``."""
    episodes = [
        _stored_episode(
            entry_id=f"ep_20260601_000{i}", parent_id=f"mc_00{i}", language=language
        )
        for i, language in enumerate(languages, 1)
    ]
    _arm_cluster_flow(
        ports,
        cluster_id="cl_lang",
        members=[(ep.ref.entry_id, "episode") for ep in episodes],
        episodes=episodes,
        merged_entry_id="ep_20260614_0009",
    )


def _arm_profile(ports: _Ports, primary_language: str | None) -> None:
    ports.profile_store.read = AsyncMock(
        return_value=Profile(
            owner_id="u_alice",
            summary="s",
            timestamp=0,
            primary_language=primary_language,
        )
    )


@pytest.mark.parametrize(
    ("profile_language", "member_languages", "asked", "stored", "source"),
    [
        ("Chinese", ("English", "English"), "Chinese", "Chinese", "profile"),
        (None, ("English", "English"), "English", "English", "vote"),
        (None, ("Chinese", "English"), None, "English", "text"),
    ],
    ids=["profile wins", "members vote", "split vote reads the merged text"],
)
async def test_a_merge_is_written_and_pinned_in_one_language(
    ports: _Ports,
    profile_language: str | None,
    member_languages: tuple[str, str],
    asked: str | None,
    stored: str,
    source: str,
) -> None:
    """The reflector is asked for the profile language, else the members'
    majority; a split asks for none and the merged text decides. The merged
    episode, its event (and so its facts) and the log carry the stored one."""
    _arm_two_members(ports, *member_languages)
    _arm_profile(ports, profile_language)

    with structlog.testing.capture_logs() as logs:
        (merged,) = await ports.orchestrator().run(scope=_SCOPE)

    assert ports.reflector.areflect.call_args.kwargs["output_language"] == asked
    _, (written,) = ports.episode_store.append_many.await_args.args
    assert (written.language, merged.language) == (stored, stored)
    (line,) = [entry for entry in logs if entry["event"] == "reflection_merged"]
    assert (line["language"], line["language_from"]) == (stored, source)


async def test_an_update_merge_is_asked_for_the_language_too(ports: _Ports) -> None:
    old_merged = _stored_episode(
        entry_id="ep_20260612_0001", parent_id="cl_update", parent_type="cluster"
    )
    new_ep = _stored_episode(entry_id="ep_20260613_0001", parent_id="mc_004")
    _arm_cluster_flow(
        ports,
        cluster_id="cl_update",
        members=[("ep_20260612_0001", "episode"), ("ep_20260613_0001", "episode")],
        episodes=[new_ep, old_merged],
        merged_entry_id="ep_20260614_0002",
        reflected={"cl_update"},
    )
    _arm_profile(ports, "Japanese")

    await ports.orchestrator().run(scope=_SCOPE)

    kwargs = ports.reflector.areflect.call_args.kwargs
    assert ("old_episode" in kwargs, kwargs["output_language"]) == (True, "Japanese")


async def test_the_profile_is_read_once_per_owner_and_never_when_idle(
    ports: _Ports,
) -> None:
    _arm_two_members(ports, "English", "English")
    await ports.orchestrator().run(scope=_SCOPE)
    ports.profile_store.read.assert_awaited_once_with(_SCOPE)

    ports.profile_store.read.reset_mock()
    ports.cluster_store.list_for_owner = AsyncMock(
        return_value=_clusters(("cl_only_one", 1))
    )
    assert await ports.orchestrator().run(scope=_SCOPE) == []
    ports.profile_store.read.assert_not_awaited()


@pytest.mark.parametrize("update", [False, True])
async def test_cluster_with_too_few_live_episodes_is_skipped(
    ports: _Ports, update: bool
) -> None:
    """A session deletion keeps cluster rows: members whose episodes are gone
    leave fewer than a merge needs (two new ones for INIT, one new one beside
    the merged episode for UPDATE). The cluster is skipped quietly, every run,
    instead of reaching the model and failing there."""
    if update:
        left = _stored_episode(
            entry_id="ep_old", parent_id="cl_thin", parent_type="cluster"
        )
    else:
        left = _stored_episode(entry_id="ep_001", parent_id="mc_a")
    _arm_cluster_flow(
        ports,
        cluster_id="cl_thin",
        members=[(left.ref.entry_id, "episode"), ("ep_deleted", "episode")],
        episodes=[left],
        merged_entry_id="ep_m",
        reflected={"cl_thin"} if update else None,
    )
    # The live merged episode is what the index reports as the cluster's
    # orphan; a skipped cluster must not warn about it on every run.
    ports.episode_index.orphans = AsyncMock(return_value=[left] if update else [])

    with structlog.testing.capture_logs() as logs:
        merged = await ports.orchestrator().run(scope=_SCOPE)

    assert merged == []
    ports.reflector.areflect.assert_not_called()
    events = [e["event"] for e in logs]
    assert "reflection_skipped_too_few_episodes" in events
    assert "reflection_orphan_detected" not in events


async def test_llm_failure_skips_cluster(ports: _Ports) -> None:
    """Reflector raising an exception skips the cluster, continues."""
    _arm_cluster_flow(
        ports,
        cluster_id="cl_fail",
        members=[("ep_001", "episode"), ("ep_002", "episode")],
        episodes=[
            _stored_episode(entry_id="ep_001", parent_id="mc_a"),
            _stored_episode(entry_id="ep_002", parent_id="mc_b"),
        ],
        merged_entry_id="ep_m",
    )
    ports.reflector.areflect = AsyncMock(side_effect=RuntimeError("LLM timeout"))

    merged = await ports.orchestrator().run(scope=_SCOPE)

    assert merged == []
    ports.episode_store.append_many.assert_not_called()


async def test_call_reflector_emits_consolidate_generation_span(
    ports: _Ports,
) -> None:
    """_call_reflector wraps the reflector call in an everos.reflect.consolidate
    generation span (token usage lands here via the LLM client wrapper)."""
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from everos.config.settings import ObservabilitySettings
    from everos.core.observability.tracing import (
        force_flush,
        init_tracing,
        shutdown_tracing,
    )

    ports.reflector.areflect = AsyncMock(
        return_value=_FakeAlgoResult(
            owner_id=None, episode="merged", subject="s", timestamp=1717200000000
        )
    )
    orch = ports.orchestrator()

    exporter = InMemorySpanExporter()
    shutdown_tracing()
    init_tracing(
        ObservabilitySettings(enabled=True, endpoint="http://collector.invalid"),
        span_processor=SimpleSpanProcessor(exporter),
    )
    try:
        result = await orch._call_reflector(
            episodes=[_stored_episode()],
            merged_entry_ids=[],
            is_update=False,
            owner_id="u_alice",
            output_language=None,
        )
        force_flush()
    finally:
        shutdown_tracing()

    assert result is not None
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert "everos.reflect.consolidate" in spans
    assert (
        spans["everos.reflect.consolidate"].attributes["langfuse.observation.type"]
        == "generation"
    )


async def test_deprecation_marks_markdown_and_never_writes_the_index(
    ports: _Ports,
) -> None:
    """Originals are deprecated by md patches only; the cascade owns the index."""
    ep1 = _stored_episode(entry_id="ep_1", parent_id="mc_1", md_path="a.md")
    ep2 = _stored_episode(entry_id="ep_2", parent_id="mc_2", md_path="b.md")
    _arm_cluster_flow(
        ports,
        cluster_id="cl_abc",
        members=[("ep_1", "episode"), ("ep_2", "episode")],
        episodes=[ep1, ep2],
        merged_entry_id="ep_m",
    )
    ports.atomic_fact_index.find = AsyncMock(return_value=[_fact_hit("af_1", "f.md")])

    report = await ports.finisher().finish(
        scope=_SCOPE, merged_entry_id="ep_m", context=_context(ep1, ep2)
    )

    ports.episode_store.deprecate.assert_awaited_once_with(
        _SCOPE,
        entries=[("a.md", "ep_1"), ("b.md", "ep_2")],
        replaced_by="ep_m",
        only_if=ANY,
    )
    ports.atomic_fact_store.deprecate.assert_awaited_once_with(
        _SCOPE, entries=[("f.md", "af_1")], replaced_by="ep_m", only_if=ANY
    )
    ports.episode_index.update.assert_not_called()
    ports.atomic_fact_index.update.assert_not_called()
    assert report is not None
    assert report.source_members == [("ep_1", "episode"), ("ep_2", "episode")]
    assert report.deprecated_fact_count == 1
    ports.report_store.create.assert_awaited_once_with(report)
    ports.cluster_store.replace_members.assert_awaited_once()
    ports.embedder.embed.assert_awaited_once_with("merged")


async def test_finish_skips_when_no_original_member_remains(ports: _Ports) -> None:
    """Members re-read under the lock: none of the snapshot left → no-op."""
    ep1 = _stored_episode(entry_id="ep_1", parent_id="mc_1")
    ports.cluster_store.members = AsyncMock(return_value=[("ep_other", "episode")])
    ports.episode_store.deprecate = AsyncMock()
    ports.report_store.create = AsyncMock()

    report = await ports.finisher().finish(
        scope=_SCOPE, merged_entry_id="ep_m", context=_context(ep1)
    )

    assert report is None
    ports.episode_store.deprecate.assert_not_called()
    ports.report_store.create.assert_not_called()


def _context(*episodes: Stored[Episode]) -> ReflectionContext:
    return ReflectionContext(
        cluster_id="cl_abc",
        mode="init",
        source_members=[(ep.ref.entry_id, "episode") for ep in episodes],
        episodes=[
            ReflectedEpisode(
                entry_id=ep.ref.entry_id,
                md_path=ep.ref.md_path,
                parent_id=ep.item.parent_id,
            )
            for ep in episodes
        ],
        merged_episode="merged",
        last_ts=1_780_272_000_000,
    )


async def test_retirement_counts_keep_duplicates_and_missing_fact_locations(
    ports: _Ports,
) -> None:
    """Episode counts include selected duplicates; fact counts include all hits."""
    selected = ReflectedEpisode(entry_id="ep_1", md_path="a.md", parent_id="mc_1")
    missing = ReflectedEpisode(entry_id="ep_2", md_path="", parent_id="mc_1")
    unrelated = ReflectedEpisode(entry_id="ep_3", md_path="b.md", parent_id="mc_3")
    ports.episode_store.deprecate = AsyncMock()
    ports.atomic_fact_store.deprecate = AsyncMock()
    finisher = ports.finisher()
    marked = await finisher._deprecate_episodes(
        scope=_SCOPE,
        episodes=[selected, missing, selected, unrelated],
        to_deprecate={"mc_1"},
        merged_entry_id="ep_m",
        only_if=_unchanged,
    )
    assert marked == 2
    ports.episode_store.deprecate.assert_awaited_once_with(
        _SCOPE,
        entries=[("a.md", "ep_1"), ("a.md", "ep_1")],
        replaced_by="ep_m",
        only_if=ANY,
    )
    ports.atomic_fact_index.find = AsyncMock(return_value=[_fact_hit("af_1", "")])
    assert (
        await finisher._deprecate_facts(
            scope=_SCOPE,
            parent_ids={"ep_1"},
            merged_entry_id="ep_m",
            only_if=_unchanged,
        )
        == 1
    )
    ports.atomic_fact_store.deprecate.assert_not_awaited()


# ── Finish under deletions (memory delete, spec 1 §5.5, spec 2 R7) ───────


def _arm_finish(ports: _Ports) -> tuple[Stored[Episode], Stored[Episode]]:
    ep1 = _stored_episode(entry_id="ep_1", parent_id="mc_1", md_path="a.md")
    ep2 = _stored_episode(entry_id="ep_2", parent_id="mc_2", md_path="b.md")
    _arm_cluster_flow(
        ports,
        cluster_id="cl_abc",
        members=[("ep_1", "episode"), ("ep_2", "episode")],
        episodes=[ep1, ep2],
        merged_entry_id="ep_m",
    )
    return ep1, ep2


async def test_finish_embeds_before_taking_any_lock(ports: _Ports) -> None:
    """A11: the centroid embedding runs under no lock at all."""
    ep1, ep2 = _arm_finish(ports)
    held_while_embedding: list[frozenset[tuple[str, str]]] = []

    async def embed(text: str) -> list[float]:
        held_while_embedding.append(LOCKS.held())
        return [0.1] * 1024

    ports.embedder.embed = AsyncMock(side_effect=embed)

    report = await ports.finisher().finish(
        scope=_SCOPE, merged_entry_id="ep_m", context=_context(ep1, ep2)
    )

    assert report is not None
    assert held_while_embedding == [frozenset()]


async def test_finish_swaps_cluster_under_the_clustering_lock(ports: _Ports) -> None:
    """Spec 2 R7: the member swap holds the lock a single-id deletion takes."""
    ep1, ep2 = _arm_finish(ports)
    held_while_swapping: list[frozenset[tuple[str, str]]] = []
    ports.cluster_store.replace_members = AsyncMock(
        side_effect=lambda *a, **k: held_while_swapping.append(LOCKS.held())
    )

    await ports.finisher().finish(
        scope=_SCOPE, merged_entry_id="ep_m", context=_context(ep1, ep2)
    )

    (held,) = held_while_swapping
    assert ("partition:trigger_profile_clustering", "default:default:u_alice") in held


async def test_finish_skips_swap_when_merged_gone(ports: _Ports) -> None:
    """Spec 2 R7: M was deleted after the marks, before the swap.

    The marks still happened (M was there under the owner lock); the cluster
    must not gain M as a member.
    """
    ep1, ep2 = _arm_finish(ports)

    async def exists(_scope: Scope, ids: Any) -> set[str]:
        ids = set(ids)
        if ports.episode_store.deprecate.await_count:  # a deletion of M ran
            ids.discard("ep_m")
        return ids

    ports.episode_store.exists = AsyncMock(side_effect=exists)
    with structlog.testing.capture_logs() as logs:
        await ports.finisher().finish(
            scope=_SCOPE, merged_entry_id="ep_m", context=_context(ep1, ep2)
        )

    ports.episode_store.deprecate.assert_awaited_once()
    ports.cluster_store.replace_members.assert_not_awaited()
    assert any(e["event"] == "reflection_finish_skipped_merged_gone" for e in logs)


async def test_an_unreadable_profile_falls_back_to_the_vote(ports: _Ports) -> None:
    """A broken ``user.md`` must not fail the owner's run (nor, through the
    cron run, every other owner's)."""
    _arm_two_members(ports, "Japanese", "Japanese")
    ports.profile_store.read = AsyncMock(side_effect=ValueError("bad frontmatter"))

    with structlog.testing.capture_logs() as logs:
        (merged,) = await ports.orchestrator().run(scope=_SCOPE)

    assert merged.language == "Japanese"
    assert ports.reflector.areflect.call_args.kwargs["output_language"] == "Japanese"
    assert [e["event"] for e in logs if e["log_level"] == "warning"] == [
        "reflection_profile_unreadable"
    ]


@pytest.mark.parametrize("update", [False, True])
async def test_reflection_preserves_actor_attribution(
    ports: _Ports, update: bool
) -> None:
    # Exercise the real reflector's system and user messages for both merge modes.
    luca = _stored_episode(episode="Luca is building a tide gauge.")
    priya = _stored_episode(
        entry_id="ep_20260601_0002", episode="Priya is building a hydrophone array."
    )
    llm = FakeLLMClient(
        responses=[
            '{"content":"Luca builds a tide gauge. Priya builds a hydrophone array.",'
            '"summary":"Priya builds a hydrophone array.","title":"Lab projects"}'
        ]
    )
    ports.reflector.areflect = AsyncMock(wraps=EpisodeReflector(llm=llm).areflect)
    custom = "Use short sentences." if update else None
    orch = ports.orchestrator(custom_instructions=custom)
    result = await orch._call_reflector(
        episodes=[luca, priya],
        merged_entry_ids=[luca.ref.entry_id] if update else [],
        is_update=update,
        owner_id="u_priya",
        output_language="English",
    )
    assert result is not None
    (call,) = llm.calls
    system, user = call.messages
    assert luca.item.episode in user.content
    assert priya.item.episode in user.content
    assert "Preserve who did what" in system.content
    assert "closing paragraph" in system.content
    assert "title" in system.content and "summary" in system.content
    assert "Do not infer the memory owner's participation" in system.content
    if custom:
        assert system.content.count(custom) == 1
        assert system.content.index(custom) > system.content.index(
            "Preserve who did what"
        )
