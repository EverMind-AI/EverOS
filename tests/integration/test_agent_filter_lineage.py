"""Agent filters reach agent skills through case lineage, on real LanceDB.

``agent_skill`` carries none of the public filter columns, and
``agent_case`` carries all of them except ``sender_ids``. A filter the
target table cannot evaluate used to reach LanceDB as an unknown column and
fail the request as a server error. These tests pin the contract over the
real store: a skill matches a filter when a case it was learned from
matches it, and a filter no agent table can evaluate is invalid input.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from everalgo.testing import FakeLLMClient

from everos.component.tokenizer import Tokenizer
from everos.config import load_settings
from everos.core.errors import FilterError
from everos.infra.cascade._projections import AgentCaseHandler, AgentSkillHandler
from everos.infra.persistence.index.adapters import (
    AgentCaseIndexAdapter,
    AgentSkillIndexAdapter,
    EpisodeIndexAdapter,
    ProfileIndexAdapter,
)
from everos.infra.persistence.lancedb import AgentCase as LanceAgentCase
from everos.infra.persistence.lancedb import AgentSkill as LanceAgentSkill
from everos.infra.persistence.markdown import (
    AgentCaseWriter,
    AgentSkillFrontmatter,
    AgentSkillWriter,
)
from everos.memory.get import GetManager, GetMemoryType, GetRequest
from everos.memory.ports import all_of, array_has_any
from everos.memory.search import FilterNode, compile_filters
from everos.memory.search.dto import SearchMethod, SearchRequest
from everos.memory.search.lineage import MAX_LINEAGE_CASES
from everos.memory.search.manager import SearchManager
from everos.memory.search.recall import (
    AgentCaseRecaller,
    AgentSkillRecaller,
    AtomicFactRecaller,
    EpisodeRecaller,
)
from everos.memory.search.recall.base import RecallerDeps
from tests.fakes import handler_deps, static_trace_path, static_tuning, unscripted_llm
from tests.fakes.storage import Storage

AGENT = "agent_a"


def _vector() -> list[float]:
    return [0.1] * load_settings().embedding.dim


def _case(entry_id: str, *, session_id: str, day: dt.datetime) -> LanceAgentCase:
    return LanceAgentCase(
        id=f"{AGENT}_{entry_id}",
        entry_id=entry_id,
        owner_id=AGENT,
        owner_type="agent",
        session_id=session_id,
        timestamp=day,
        parent_type="memcell",
        parent_id=f"mc_{entry_id}",
        quality_score=0.8,
        task_intent=f"intent {entry_id}",
        task_intent_tokens=f"intent {entry_id}",
        approach=f"approach {entry_id}",
        approach_tokens=f"approach {entry_id}",
        key_insight=None,
        md_path=f"agents/{AGENT}/cases/{entry_id}.md",
        content_sha256="x" * 64,
        vector=_vector(),
    )


def _skill(name: str, source_case_ids: Sequence[str]) -> LanceAgentSkill:
    return LanceAgentSkill(
        id=f"{AGENT}_{name}",
        owner_id=AGENT,
        owner_type="agent",
        name=name,
        description=f"desc {name}",
        description_tokens=f"desc {name}",
        content=f"content {name}",
        content_tokens=f"content {name}",
        confidence=0.9,
        maturity_score=0.7,
        source_case_ids=list(source_case_ids),
        md_path=f"agents/{AGENT}/skills/{name}/SKILL.md",
        content_sha256="x" * 64,
        vector=_vector(),
    )


class _StubEmbedding:
    def __init__(self) -> None:
        self.dim = load_settings().embedding.dim

    async def embed_query(self, text: str) -> list[float]:
        return _vector()


class _EmptySessionBuffer:
    async def list(self, session: Any) -> list[Any]:
        return []


class _NoClusters:
    async def list_for_owner(self, scope: Any, kind: str) -> list[Any]:
        return []


class _NoProfiles:
    async def fetch(self, owner_id: str, **_: Any) -> list[Any]:
        return []


@pytest.fixture
async def seeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: Storage
) -> Storage:
    """Two sessions' cases, and skills learned from one, the other, or both."""
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    await storage.repos.agent_case.upsert(
        [
            _case("ac_1", session_id="s1", day=dt.datetime(2026, 11, 2, tzinfo=dt.UTC)),
            _case("ac_2", session_id="s2", day=dt.datetime(2026, 10, 1, tzinfo=dt.UTC)),
        ]
    )
    await storage.repos.agent_skill.upsert(
        [
            _skill("from_s1", ["ac_1"]),
            _skill("from_s2", ["ac_2"]),
            _skill("from_both", ["ac_1", "ac_2"]),
        ]
    )
    return storage


def _get_manager(storage: Storage) -> GetManager:
    repos = storage.repos
    return GetManager(
        episode_index=EpisodeIndexAdapter(repos.episode),
        agent_case_index=AgentCaseIndexAdapter(repos.agent_case),
        agent_skill_index=AgentSkillIndexAdapter(repos.agent_skill),
        profile_index=ProfileIndexAdapter(repos.user_profile),
    )


def _search_manager(
    storage: Storage,
    *,
    llm: FakeLLMClient | None = None,
    query_terms: Sequence[str] = (),
) -> SearchManager:
    repos = storage.repos
    tokenizer = MagicMock(spec=Tokenizer)
    tokenizer.tokenize.return_value = list(query_terms)
    deps = RecallerDeps(tokenizer=tokenizer)
    return SearchManager(
        episode_recaller=EpisodeRecaller(deps, EpisodeIndexAdapter(repos.episode)),
        atomic_fact_recaller=MagicMock(spec=AtomicFactRecaller),
        agent_case_recaller=AgentCaseRecaller(
            deps, AgentCaseIndexAdapter(repos.agent_case)
        ),
        agent_skill_recaller=AgentSkillRecaller(
            deps, AgentSkillIndexAdapter(repos.agent_skill)
        ),
        profile_recaller=_NoProfiles(),  # type: ignore[arg-type]
        session_buffer=_EmptySessionBuffer(),  # type: ignore[arg-type]
        cluster_store=_NoClusters(),  # type: ignore[arg-type]
        embedding=_StubEmbedding(),  # type: ignore[arg-type]
        reranker=None,
        llm_client=llm or unscripted_llm(),
        decider_client=unscripted_llm(),
        tuning_source=static_tuning(),
        trace_path_source=static_trace_path(),
    )


async def _skill_names(storage: Storage, filters: dict[str, Any]) -> set[str]:
    resp = await _get_manager(storage).get(
        GetRequest(
            agent_id=AGENT,
            memory_type=GetMemoryType.AGENT_SKILL,
            filters=FilterNode.model_validate(filters),
        )
    )
    assert resp.data.total_count == len(resp.data.agent_skills)
    return {s.name for s in resp.data.agent_skills}


async def test_get_skills_by_session_returns_those_learned_in_it(
    seeded: Storage,
) -> None:
    assert await _skill_names(seeded, {"session_id": "s1"}) == {
        "from_s1",
        "from_both",
    }


async def test_hybrid_search_reranks_the_highest_scoring_case_linked_skill(
    storage: Storage,
) -> None:
    """Real BM25 + ANN + case bridge must offer the strongest skill to the LLM."""
    case = _case("ac_1", session_id="s1", day=dt.datetime(2026, 11, 2, tzinfo=dt.UTC))
    await storage.repos.agent_case.upsert([case])
    dim = len(_vector())
    weak = _skill("weak", []).model_copy(
        update={"vector": [0.1] * (dim // 2) + [0.0] * (dim - dim // 2)}
    )
    strong = _skill("strong", ["ac_1"]).model_copy(
        update={"vector": [0.1 if i % 2 == 0 else -0.1 for i in range(dim)]}
    )
    sparse = _skill("sparse", []).model_copy(
        update={"description_tokens": "task", "vector": [-0.1] * dim}
    )
    await storage.repos.agent_skill.upsert([weak, strong, sparse])

    offered: list[list[str]] = []

    def _answer(messages: Any, **_kwargs: Any) -> str:
        payload = (
            messages[-1]
            .content.split("<candidates>", 1)[1]
            .split("</candidates>", 1)[0]
        )
        ids = [candidate["id"] for candidate in json.loads(payload)]
        offered.append(ids)
        return json.dumps({"ranked": [{"id": ids[0], "score": 0.9}]})

    manager = _search_manager(
        storage, llm=FakeLLMClient(handler=_answer), query_terms=["task"]
    )
    result = await manager.search(
        SearchRequest(
            agent_id=AGENT,
            agent_memory_type="agent_skill",
            query="task",
            method=SearchMethod.HYBRID,
            enable_llm_rerank=True,
            top_k=1,
        )
    )

    assert offered == [[case.id], [strong.id]]
    assert [skill.name for skill in result.data.agent_skills] == ["strong"]


async def test_get_skills_by_timestamp_follows_their_source_cases(
    seeded: Storage,
) -> None:
    window = {"timestamp": {"gte": "2026-11-01T00:00:00Z"}}
    assert await _skill_names(seeded, window) == {"from_s1", "from_both"}


async def test_get_skills_for_a_session_without_cases_is_empty(
    seeded: Storage,
) -> None:
    assert await _skill_names(seeded, {"session_id": "s3"}) == set()


async def test_get_skills_without_filters_lists_all(seeded: Storage) -> None:
    assert await _skill_names(seeded, {}) == {"from_s1", "from_s2", "from_both"}


async def test_get_cases_by_sender_is_invalid_input(seeded: Storage) -> None:
    with pytest.raises(FilterError, match="sender_id"):
        await _get_manager(seeded).get(
            GetRequest(
                agent_id=AGENT,
                memory_type=GetMemoryType.AGENT_CASE,
                filters=FilterNode.model_validate({"sender_id": "u1"}),
            )
        )


@pytest.mark.parametrize(
    ("agent_memory_type", "case_ids", "skill_names"),
    [
        (None, ["ac_1"], {"from_s1", "from_both"}),
        ("agent_case", ["ac_1"], set()),
        ("agent_skill", [], {"from_s1", "from_both"}),
    ],
)
async def test_search_by_session_narrows_cases_and_skills(
    seeded: Storage,
    agent_memory_type: str | None,
    case_ids: list[str],
    skill_names: set[str],
) -> None:
    resp = await _search_manager(seeded).search(
        SearchRequest(
            agent_id=AGENT,
            agent_memory_type=agent_memory_type,
            query="task",
            method=SearchMethod.VECTOR,
            filters=FilterNode.model_validate({"session_id": "s1"}),
        )
    )
    assert [c.entry_id for c in resp.data.agent_cases] == case_ids
    assert {s.name for s in resp.data.agent_skills} == skill_names


async def test_search_follows_a_skill_lineage_only_edit(seeded: Storage) -> None:
    skill_name = "edited_lineage"
    writer = AgentSkillWriter(seeded.root)
    frontmatter = AgentSkillFrontmatter(
        id=f"skill_{skill_name}",
        agent_id=AGENT,
        name=skill_name,
        description="Repeatable deployment",
        confidence=0.9,
        maturity_score=0.7,
        source_case_ids=["ac_1"],
    )
    body = "Verify the rollout before continuing."
    path = await writer.write_main(
        AGENT, skill_name, frontmatter=frontmatter, body=body
    )
    md_path = path.relative_to(seeded.root.root).as_posix()
    tokenizer = MagicMock(spec=Tokenizer)
    tokenizer.tokenize.side_effect = str.split
    embedding = AsyncMock(return_value=_vector())
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=seeded.root,
            tokenizer=tokenizer,
            index=seeded.repos,
            embedding=MagicMock(embed=embedding),
        )
    )
    await handler.handle_added_or_modified(md_path)
    search = _search_manager(seeded)

    async def recall_names(session_id: str) -> set[str]:
        response = await search.search(
            SearchRequest(
                agent_id=AGENT,
                agent_memory_type="agent_skill",
                query="deployment",
                method=SearchMethod.VECTOR,
                filters=FilterNode.model_validate({"session_id": session_id}),
            )
        )
        return {skill.name for skill in response.data.agent_skills}

    assert skill_name in await recall_names("s1")
    assert skill_name not in await recall_names("s2")

    await writer.write_main(
        AGENT,
        skill_name,
        frontmatter=frontmatter.model_copy(update={"source_case_ids": ["ac_2"]}),
        body=body,
    )
    await handler.handle_added_or_modified(md_path)

    assert skill_name in await recall_names("s2")
    assert skill_name not in await recall_names("s1")
    embedding.assert_awaited_once()
    assert (await handler.handle_added_or_modified(md_path)).skipped == 1


async def test_search_tracks_case_metadata_edits_without_reembedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: Storage
) -> None:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    day = dt.date(2026, 11, 2)
    writer = AgentCaseWriter(storage.root)
    entry = await writer.append_entry(
        AGENT,
        inline={
            "owner_id": AGENT,
            "session_id": "s1",
            "timestamp": "2026-11-02T10:00:00+00:00",
            "parent_type": "memcell",
            "parent_id": "mc_1",
            "quality_score": 0.8,
        },
        sections={"TaskIntent": "Deploy", "Approach": "Verify rollout"},
        date=day,
    )
    entry_id = str(entry)
    path = next(storage.root.root.rglob("agent_case-*.md"))
    md_path = path.relative_to(storage.root.root).as_posix()
    tokenizer = MagicMock(spec=Tokenizer)
    tokenizer.tokenize.side_effect = str.split
    embed = AsyncMock(return_value=[_vector()])
    handler = AgentCaseHandler(
        handler_deps(
            memory_root=storage.root,
            tokenizer=tokenizer,
            index=storage.repos,
            embedding=MagicMock(embed_batch=embed),
        )
    )
    await handler.handle_added_or_modified(md_path)
    await storage.repos.agent_skill.upsert([_skill("deploy", [entry_id])])
    manager = _search_manager(storage)

    async def recall(filters: dict[str, Any]) -> tuple[list[str], list[str]]:
        response = await manager.search(
            SearchRequest(
                agent_id=AGENT,
                query="deploy",
                method=SearchMethod.VECTOR,
                filters=FilterNode.model_validate(filters),
            )
        )
        return (
            [case.entry_id for case in response.data.agent_cases],
            [skill.name for skill in response.data.agent_skills],
        )

    expected = ([entry_id], ["deploy"])
    assert await recall({"session_id": "s1"}) == expected
    text = path.read_text(encoding="utf-8")
    edited = text.replace("**session_id**: s1", "**session_id**: s2")
    edited = edited.replace("mc_1", "mc_2").replace("10:00:00", "11:00:00")
    path.write_text(edited, encoding="utf-8")
    outcome = await handler.handle_added_or_modified(md_path)
    assert (outcome.upserted, outcome.skipped) == (1, 0)
    assert await recall({"session_id": "s2"}) == expected
    assert await recall({"session_id": "s1"}) == ([], [])
    assert await recall({"parent_id": "mc_2"}) == expected
    assert await recall({"timestamp": {"gte": "2026-11-02T11:00:00Z"}}) == expected
    embed.assert_awaited_once()
    assert (await handler.handle_added_or_modified(md_path)).skipped == 1


async def test_search_by_sender_is_invalid_input(seeded: Storage) -> None:
    with pytest.raises(FilterError, match="sender_id"):
        await _search_manager(seeded).search(
            SearchRequest(
                agent_id=AGENT,
                query="task",
                method=SearchMethod.VECTOR,
                filters=FilterNode.model_validate({"sender_id": "u1"}),
            )
        )


async def _seed_one_session(storage: Storage, cases: int) -> None:
    day = dt.datetime(2026, 11, 2, tzinfo=dt.UTC)
    await storage.repos.agent_case.upsert(
        [_case(f"ac_bulk_{i:04d}", session_id="bulk", day=day) for i in range(cases)]
    )
    await storage.repos.agent_skill.upsert(
        [_skill("from_last_bulk_case", [f"ac_bulk_{cases - 1:04d}"])]
    )


async def test_a_filter_at_the_case_bound_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: Storage
) -> None:
    """The largest lineage predicate the bound allows is one LanceDB accepts."""
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    await _seed_one_session(storage, MAX_LINEAGE_CASES)
    assert await _skill_names(storage, {"session_id": "bulk"}) == {
        "from_last_bulk_case"
    }


async def test_a_filter_past_the_case_bound_still_allows_case_only_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: Storage
) -> None:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    await _seed_one_session(storage, MAX_LINEAGE_CASES + 1)
    with pytest.raises(FilterError, match="more than"):
        await _skill_names(storage, {"session_id": "bulk"})
    resp = await _search_manager(storage).search(
        SearchRequest(
            agent_id=AGENT,
            agent_memory_type="agent_case",
            query="task",
            method=SearchMethod.VECTOR,
            top_k=1,
            filters=FilterNode.model_validate({"session_id": "bulk"}),
        )
    )
    assert [case.session_id for case in resp.data.agent_cases] == ["bulk"]
    assert resp.data.agent_skills == []


async def test_the_worst_case_skill_predicate_fits_lancedb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: Storage
) -> None:
    """Owner scope + a full lineage + a full HYBRID rerank bridge.

    Each part is one array-intersection condition, so the full-size case and
    bridge lists reach LanceDB without a per-case condition count.
    """
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    await storage.repos.agent_skill.upsert([_skill("only", ["ac_x"])])
    lineage = array_has_any(
        "source_case_ids", [f"ac_{i}" for i in range(MAX_LINEAGE_CASES)]
    )
    bridge = array_has_any("source_case_ids", [f"ac_b{i}" for i in range(100)])
    scope = compile_filters(None, owner_id=AGENT, owner_type="agent")
    rows = await storage.repos.agent_skill.find_where(all_of(scope, lineage, bridge))
    assert rows == []
