"""Unit tests for :class:`GetManager` with in-memory stub repos.

These tests exercise the dispatch / shape / sort-override logic without
LanceDB. Each repo is replaced by a minimal stub that records the call
and returns canned rows; the manager's job is to:

* dispatch on ``memory_type`` to the matching repo,
* compile filters once and pass the same ``where`` to the repo,
* shape rows into the correct ``GetItem`` (lossless except score),
* silently override ``sort_by`` to ``updated_at`` for ``agent_skill``
  (the table has no ``timestamp`` column),
* fetch the owner's single profile row (KV-by-owner) and shape it into
  ``GetProfileItem``, or return ``[]`` on a cold-start miss.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

import pytest

from everos.infra.persistence.index.adapters import (
    AgentCaseIndexAdapter,
    AgentSkillIndexAdapter,
    EpisodeIndexAdapter,
    ProfileIndexAdapter,
)
from everos.infra.persistence.lancedb import (
    AgentCase,
    AgentSkill,
    Episode,
    UserProfile,
)
from everos.memory.get import (
    GetManager,
    GetMemoryType,
    GetRequest,
)
from everos.memory.models import Profile
from everos.memory.ports import MemoryRef, Scope, Stored
from everos.memory.search import FilterError, FilterNode
from tests.fakes import InMemoryProfileIndex

# ── Stub repos ──────────────────────────────────────────────────────────


@dataclass
class _CallRecord:
    where: str = ""
    sort_by: str = ""
    descending: bool = True
    page: int = 0
    page_size: int = 0


@dataclass
class _StubRepo:
    """Records the call and returns ``(rows, total)`` verbatim."""

    rows: list[Any] = field(default_factory=list)
    total: int = 0
    last: _CallRecord = field(default_factory=_CallRecord)

    async def find_where_paginated(
        self,
        where: str,
        *,
        sort_by: str,
        descending: bool = True,
        page: int = 1,
        page_size: int = 20,
        max_fetch: int = 20000,
    ) -> tuple[list[Any], int]:
        self.last = _CallRecord(
            where=where,
            sort_by=sort_by,
            descending=descending,
            page=page,
            page_size=page_size,
        )
        return list(self.rows), self.total

    async def count_where(self, where: Any = None) -> int:
        self.last = _CallRecord(where=where)
        return self.total

    async def find_where(
        self, where: Any, *, limit: int = 100, skip_vectors: bool = False
    ) -> list[Any]:
        self.last = _CallRecord(where=where, page_size=limit)
        return list(self.rows)[:limit]


@dataclass
class _ProfileStubRepo:
    """Stub ``storage.repos.user_profile`` — returns its configured row by id."""

    row: Any = None
    last_key: tuple[str, str, str] | None = None

    async def find_one_where(self, where: Any) -> Any:
        wanted = {c.field: c.value for c in where.children}
        self.last_key = (wanted["app_id"], wanted["project_id"], wanted["id"])
        if self.row is None or (self.row.app_id, self.row.project_id) != (
            wanted["app_id"],
            wanted["project_id"],
        ):
            return None
        return self.row


# ── Fixtures ────────────────────────────────────────────────────────────


def _ts(day: int = 1) -> _dt.datetime:
    return _dt.datetime(2026, 1, day, tzinfo=_dt.UTC)


def _episode_row(entry: str) -> Episode:
    return Episode(
        id=f"u1_{entry}",
        entry_id=entry,
        owner_id="u1",
        owner_type="user",
        session_id="sess_a",
        timestamp=_ts(),
        parent_type="memcell",
        parent_id="mc_1",
        sender_ids=["u1", "assistant"],
        subject=f"subj {entry}",
        summary=f"summary {entry}",
        episode=f"body of {entry}",
        episode_tokens=f"body of {entry}",
        md_path=f"users/u1/episodes/{entry}.md",
        content_sha256="abc",
        vector=[0.0] * 1024,
    )


def _agent_case_row(entry: str) -> AgentCase:
    return AgentCase(
        id=f"a1_{entry}",
        entry_id=entry,
        owner_id="a1",
        owner_type="agent",
        session_id="sess_x",
        timestamp=_ts(),
        parent_type="memcell",
        parent_id="mc_99",
        quality_score=0.8,
        task_intent=f"intent {entry}",
        task_intent_tokens=f"intent {entry}",
        approach=f"approach {entry}",
        approach_tokens=f"approach {entry}",
        key_insight=None,
        md_path=f"agents/a1/cases/{entry}.md",
        content_sha256="abc",
        vector=[0.0] * 1024,
    )


def _agent_skill_row(name: str) -> AgentSkill:
    return AgentSkill(
        id=f"a1_{name}",
        owner_id="a1",
        owner_type="agent",
        name=name,
        description=f"desc {name}",
        description_tokens=f"desc {name}",
        content=f"content {name}",
        content_tokens=f"content {name}",
        confidence=0.9,
        maturity_score=0.7,
        source_case_ids=["a1_ac_1"],
        md_path=f"agents/a1/skills/{name}/SKILL.md",
        content_sha256="abc",
        vector=[0.0] * 1024,
    )


def _user_profile_row(owner: str = "u1") -> UserProfile:
    return UserProfile(
        id=owner,
        owner_id=owner,
        owner_type="user",
        app_id="default",
        project_id="default",
        summary=f"{owner} loves climbing in Yosemite",
        explicit_info_json='[{"category": "Hobby", "description": "climbing"}]',
        implicit_traits_json='[{"trait": "Outdoorsy", "description": "outdoorsy"}]',
        profile_timestamp_ms=1780304400000,
        md_path=f"users/{owner}/user.md",
        content_sha256="abc",
    )


@pytest.fixture
def profile_repo() -> _ProfileStubRepo:
    return _ProfileStubRepo()


@pytest.fixture
def manager(
    profile_repo: _ProfileStubRepo,
) -> tuple[GetManager, _StubRepo, _StubRepo, _StubRepo]:
    ep = _StubRepo()
    ac = _StubRepo()
    sk = _StubRepo()
    mgr = GetManager(
        episode_index=EpisodeIndexAdapter(ep),  # type: ignore[arg-type]
        agent_case_index=AgentCaseIndexAdapter(ac),  # type: ignore[arg-type]
        agent_skill_index=AgentSkillIndexAdapter(sk),  # type: ignore[arg-type]
        profile_index=ProfileIndexAdapter(profile_repo),  # type: ignore[arg-type]
    )
    return mgr, ep, ac, sk


# ── Episode dispatch ────────────────────────────────────────────────────


async def test_episodic_memory_populates_episodes_and_counts(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    mgr, ep, _, _ = manager
    ep.rows = [_episode_row("ep_1"), _episode_row("ep_2")]
    ep.total = 17  # filtered total may exceed the page
    req = GetRequest(
        user_id="u1",
        memory_type=GetMemoryType.EPISODE,
    )
    resp = await mgr.get(req)

    assert len(resp.request_id) == 32 and all(
        c in "0123456789abcdef" for c in resp.request_id
    )
    assert resp.data.total_count == 17
    assert resp.data.count == 2
    assert [item.id for item in resp.data.episodes] == ["u1_ep_1", "u1_ep_2"]
    assert resp.data.profiles == []
    assert resp.data.agent_cases == []
    assert resp.data.agent_skills == []
    # The shaper maps the lance row's owner_id onto the item's user_id field.
    assert all(item.user_id == "u1" for item in resp.data.episodes)


async def test_get_uses_propagated_request_id_when_bound(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """When a request id is bound upstream (middleware), ``get`` reuses it
    instead of minting a fresh one, so the response id matches the trace."""
    from everos.core.context import reset_request_id, set_request_id

    mgr, ep, _, _ = manager
    ep.rows = [_episode_row("ep_1")]
    token = set_request_id("deadbeef" * 4)
    try:
        resp = await mgr.get(
            GetRequest(user_id="u1", memory_type=GetMemoryType.EPISODE)
        )
        assert resp.request_id == "deadbeef" * 4
    finally:
        reset_request_id(token)


async def test_episodic_memory_passes_where_and_sort_to_repo(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """The compiled ``where`` must include owner_id + filter clauses."""
    mgr, ep, _, _ = manager
    req = GetRequest(
        user_id="u1",
        memory_type=GetMemoryType.EPISODE,
        sort_by="timestamp",
        sort_order="asc",
        page=2,
        page_size=10,
        filters=FilterNode.model_validate({"session_id": "sess_a"}),
    )
    await mgr.get(req)
    from everos.infra.persistence.lancedb import render_predicate

    rendered = render_predicate(ep.last.where)
    assert "owner_id = 'u1'" in rendered
    assert "owner_type = 'user'" in rendered
    assert "session_id = 'sess_a'" in rendered
    assert ep.last.sort_by == "timestamp"
    assert ep.last.descending is False  # asc
    assert ep.last.page == 2
    assert ep.last.page_size == 10


# ── Profile dispatch ────────────────────────────────────────────────────


async def test_profile_miss_returns_empty(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """Cold start (no profile row yet) → empty list + total_count=0."""
    mgr, ep, ac, sk = manager  # profile_repo.row defaults to None
    req = GetRequest(
        user_id="u1",
        memory_type=GetMemoryType.PROFILE,
    )
    resp = await mgr.get(req)
    assert resp.data.profiles == []
    assert resp.data.total_count == 0
    assert resp.data.count == 0
    # The profile path never touches the paginated (episode/case/skill) repos.
    assert ep.last.where == ""
    assert ac.last.where == ""
    assert sk.last.where == ""


async def test_profile_hit_shapes_row_into_item(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
    profile_repo: _ProfileStubRepo,
) -> None:
    """A present profile row is fetched by owner and shaped + json-decoded."""
    mgr, *_ = manager
    profile_repo.row = _user_profile_row("u1")
    req = GetRequest(user_id="u1", memory_type=GetMemoryType.PROFILE)
    resp = await mgr.get(req)

    assert resp.data.total_count == 1
    assert resp.data.count == 1
    assert len(resp.data.profiles) == 1
    item = resp.data.profiles[0]
    assert item.id == "u1"
    assert item.user_id == "u1"
    # KV fetch keys on owner_id.
    assert profile_repo.last_key == ("default", "default", "u1")
    # json buckets are decoded back into structured profile_data.
    assert item.profile_data["summary"] == "u1 loves climbing in Yosemite"
    assert item.profile_data["explicit_info"] == [
        {
            "category": "Hobby",
            "description": "climbing",
            "evidence": None,
            "observed_at": None,
        }
    ]
    assert item.profile_data["implicit_traits"] == [
        {
            "trait": "Outdoorsy",
            "description": "outdoorsy",
            "basis": None,
            "observed_at": None,
        }
    ]
    assert item.profile_data["profile_timestamp_ms"] == 1780304400000


async def test_profile_item_without_description_is_dropped_not_fatal(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
    profile_repo: _ProfileStubRepo,
) -> None:
    mgr, *_ = manager
    row = _user_profile_row("u1")
    row.implicit_traits_json = '[{"trait": "Outdoorsy"}, "patient"]'
    profile_repo.row = row

    resp = await mgr.get(GetRequest(user_id="u1", memory_type=GetMemoryType.PROFILE))

    (item,) = resp.data.profiles
    assert [i["description"] for i in item.profile_data["implicit_traits"]] == [
        "patient"
    ]


async def test_everalgos_lists_never_reach_profile_data() -> None:
    """``do_not_record`` / ``pending`` are program state: even a profile that
    carries them is shaped into the four public keys only."""
    scope = Scope(
        app_id="default", project_id="default", owner_id="u1", owner_type="user"
    )
    profiles = InMemoryProfileIndex()
    profiles.rows[scope] = Stored(
        ref=MemoryRef(id="u1", entry_id="u1", md_path="users/u1/user.md"),
        scope=scope,
        item=Profile(
            owner_id="u1",
            summary="s",
            timestamp=1,
            do_not_record=[{"topic": "budget", "evidence": "e", "observed_at": 1}],
            pending=[{"description": "d", "bucket": "explicit_info", "observed_at": 1}],
        ),
    )
    mgr = GetManager(
        episode_index=EpisodeIndexAdapter(_StubRepo()),  # type: ignore[arg-type]
        agent_case_index=AgentCaseIndexAdapter(_StubRepo()),  # type: ignore[arg-type]
        agent_skill_index=AgentSkillIndexAdapter(_StubRepo()),  # type: ignore[arg-type]
        profile_index=profiles,
    )

    resp = await mgr.get(GetRequest(user_id="u1", memory_type=GetMemoryType.PROFILE))

    (item,) = resp.data.profiles
    assert set(item.profile_data) == {
        "summary",
        "explicit_info",
        "implicit_traits",
        "profile_timestamp_ms",
    }


# ── Agent case dispatch ─────────────────────────────────────────────────


async def test_agent_case_populates_agent_cases(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    mgr, _, ac, _ = manager
    ac.rows = [_agent_case_row("ac_1"), _agent_case_row("ac_2")]
    ac.total = 2
    req = GetRequest(
        agent_id="a1",
        memory_type=GetMemoryType.AGENT_CASE,
    )
    resp = await mgr.get(req)
    assert resp.data.total_count == 2
    assert resp.data.count == 2
    assert [item.id for item in resp.data.agent_cases] == ["a1_ac_1", "a1_ac_2"]
    assert resp.data.episodes == []
    assert resp.data.agent_skills == []


# ── Agent skill dispatch — sort_by silent override ──────────────────────


async def test_agent_skill_sort_by_silently_overridden_to_updated_at(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """``agent_skill`` always sorts by ``updated_at`` (no ``timestamp`` column)."""
    mgr, _, _, sk = manager
    sk.rows = [_agent_skill_row("planner")]
    sk.total = 1
    req = GetRequest(
        agent_id="a1",
        memory_type=GetMemoryType.AGENT_SKILL,
        # User passes the default — should be silently downgraded.
        sort_by="timestamp",
    )
    resp = await mgr.get(req)
    assert sk.last.sort_by == "updated_at"
    assert resp.data.total_count == 1
    assert resp.data.agent_skills[0].name == "planner"


async def test_agent_skill_explicit_updated_at_is_respected(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """``updated_at`` passes through unchanged (no double-override surprise)."""
    mgr, _, _, sk = manager
    req = GetRequest(
        agent_id="a1",
        memory_type=GetMemoryType.AGENT_SKILL,
        sort_by="updated_at",
    )
    await mgr.get(req)
    assert sk.last.sort_by == "updated_at"


async def test_profile_missing_in_scope_is_empty(manager, profile_repo) -> None:  # type: ignore[no-untyped-def]
    """A profile row in another project does not answer this project's get."""
    mgr, *_ = manager
    profile_repo.row = _user_profile_row("u1")  # lives in default/default
    req = GetRequest(user_id="u1", memory_type=GetMemoryType.PROFILE, project_id="beta")
    resp = await mgr.get(req)
    assert resp.data.profiles == []
    assert profile_repo.last_key == ("default", "beta", "u1")


async def test_merged_episode_serialises_null_session_id(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """B10: a Reflection-merged episode has no session; /get lists it with
    ``"session_id": null`` instead of failing the whole page."""
    mgr, ep, _, _ = manager
    merged = _episode_row("ep_m").model_copy(
        update={"session_id": None, "parent_type": "cluster", "parent_id": "cl_1"}
    )
    ep.rows, ep.total = [merged, _episode_row("ep_1")], 2

    resp = await mgr.get(GetRequest(user_id="u1", memory_type=GetMemoryType.EPISODE))

    assert [item.session_id for item in resp.data.episodes] == [None, "sess_a"]
    assert '"session_id":null' in resp.model_dump_json()


# ── Agent filters: per table, skills through case lineage ──────────────


async def test_agent_skill_filter_resolves_through_source_cases(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    """``agent_skill`` has no ``session_id``: the filter runs on cases and
    reaches skills as ``source_case_ids`` membership."""
    mgr, _, ac, sk = manager
    ac.rows = [_agent_case_row("ac_1"), _agent_case_row("ac_2")]
    ac.total = 2
    sk.rows = [_agent_skill_row("planner")]
    sk.total = 1
    resp = await mgr.get(
        GetRequest(
            agent_id="a1",
            memory_type=GetMemoryType.AGENT_SKILL,
            filters=FilterNode.model_validate({"session_id": "sess_x"}),
        )
    )
    from everos.infra.persistence.lancedb import render_predicate

    assert "session_id = 'sess_x'" in render_predicate(ac.last.where)
    skill_where = render_predicate(sk.last.where)
    assert "session_id" not in skill_where
    assert "array_has(source_case_ids, 'ac_1')" in skill_where
    assert "array_has(source_case_ids, 'ac_2')" in skill_where
    assert sk.last.sort_by == "updated_at"
    assert [s.name for s in resp.data.agent_skills] == ["planner"]


async def test_agent_skill_filter_without_a_matching_case_is_empty(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    mgr, _, _, sk = manager
    sk.rows = [_agent_skill_row("planner")]
    sk.total = 1
    resp = await mgr.get(
        GetRequest(
            agent_id="a1",
            memory_type=GetMemoryType.AGENT_SKILL,
            filters=FilterNode.model_validate({"session_id": "sess_none"}),
        )
    )
    assert sk.last.where == ""
    assert resp.data.agent_skills == []
    assert resp.data.total_count == 0


async def test_agent_case_sender_filter_is_invalid_input(
    manager: tuple[GetManager, _StubRepo, _StubRepo, _StubRepo],
) -> None:
    mgr, _, ac, _ = manager
    with pytest.raises(FilterError, match="sender_id"):
        await mgr.get(
            GetRequest(
                agent_id="a1",
                memory_type=GetMemoryType.AGENT_CASE,
                filters=FilterNode.model_validate({"sender_id": "u1"}),
            )
        )
    assert ac.last.where == ""
