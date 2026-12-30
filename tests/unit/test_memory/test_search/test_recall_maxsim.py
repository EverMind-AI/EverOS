"""Exercise MaxSim parent resolution using the real LanceDB indexes."""

from __future__ import annotations

import datetime as dt
import math
from unittest.mock import MagicMock

import pytest

from everos.component.tokenizer import Tokenizer
from everos.config import load_settings
from everos.infra.persistence.index.adapters import (
    AtomicFactIndexAdapter,
    EpisodeIndexAdapter,
)
from everos.infra.persistence.records import AtomicFact, Episode
from everos.memory.models import Episode as MemoryEpisode
from everos.memory.search import compile_filters
from everos.memory.search.recall.atomic_fact import AtomicFactRecaller
from everos.memory.search.recall.base import RecallerDeps, RecallResult
from everos.memory.search.recall.episode import EpisodeRecaller
from everos.memory.search.recall.maxsim import maxsim_episode_recall
from tests.fakes.storage import Storage


def _vector(score: float) -> list[float]:
    dim = load_settings().embedding.dim
    return [score, math.sqrt(1 - score**2), *([0.0] * (dim - 2))]


def _episode(
    entry_id: str,
    parent_id: str,
    *,
    owner: str = "alice",
    parent_type: str = "memcell",
    deprecated_by: str | None = None,
    score: float = 0.2,
) -> Episode:
    return Episode(
        id=f"{owner}_{entry_id}",
        entry_id=entry_id,
        owner_id=owner,
        owner_type="user",
        session_id="s1",
        timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        parent_type=parent_type,
        parent_id=parent_id,
        sender_ids=[owner],
        episode=f"body {entry_id}",
        episode_tokens=f"body {entry_id}",
        md_path=f"users/{owner}/episodes/episode-2026-01-01.md",
        content_sha256="x" * 64,
        deprecated_by=deprecated_by,
        vector=_vector(score),
    )


def _fact(entry_id: str, parent_id: str, score: float) -> AtomicFact:
    return AtomicFact(
        id=f"alice_{entry_id}",
        entry_id=entry_id,
        owner_id="alice",
        owner_type="user",
        session_id="s1",
        timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        parent_id=parent_id,
        sender_ids=["alice"],
        fact=f"fact {entry_id}",
        fact_tokens=f"fact {entry_id}",
        md_path="users/alice/.atomic_facts/atomic_fact-2026-01-01.md",
        content_sha256="x" * 64,
        vector=_vector(score),
    )


async def _recall(
    storage: Storage, *, top_k: int, fallback_limit: int | None = 8
) -> RecallResult[MemoryEpisode]:
    deps = RecallerDeps(tokenizer=MagicMock(spec=Tokenizer))
    return await maxsim_episode_recall(
        _vector(1.0),
        compile_filters(None, owner_id="alice", owner_type="user"),
        facts=AtomicFactRecaller(
            deps, AtomicFactIndexAdapter(storage.repos.atomic_fact)
        ),
        episodes=EpisodeRecaller(deps, EpisodeIndexAdapter(storage.repos.episode)),
        top_k=top_k,
        fact_limit=20,
        fallback_limit=fallback_limit,
        owner_id="alice",
    )


async def test_maxsim_recovers_legacy_and_modern_parent_links(storage: Storage) -> None:
    """A legacy memcell fact can support several episodes in the same scope."""
    await storage.repos.episode.upsert(
        [
            _episode("ep_a", "mc_shared"),
            _episode("ep_b", "mc_shared"),
            _episode("ep_cluster", "mc_shared", parent_type="cluster"),
            _episode("ep_outside", "mc_shared", owner="bob"),
        ]
    )
    await storage.repos.atomic_fact.upsert(
        [_fact("af_legacy", "mc_shared", 0.9), _fact("af_modern", "ep_a", 0.95)]
    )

    result = await _recall(storage, top_k=2)

    assert [candidate.id for candidate in result.candidates] == [
        "alice_ep_a",
        "alice_ep_b",
    ]
    assert [candidate.score for candidate in result.candidates] == pytest.approx(
        [0.95, 0.9], abs=1e-5
    )


async def test_maxsim_resolves_parents_before_truncating(storage: Storage) -> None:
    """A missing or deprecated parent must not consume a visible top-k slot."""
    await storage.repos.episode.upsert(
        [
            _episode("ep_deprecated", "mc_old", deprecated_by="ep_replacement"),
            _episode("ep_live", "mc_live"),
        ]
    )
    await storage.repos.atomic_fact.upsert(
        [
            _fact("af_missing", "ep_missing", 0.99),
            _fact("af_deprecated", "ep_deprecated", 0.95),
            _fact("af_live", "ep_live", 0.8),
        ]
    )

    result = await _recall(storage, top_k=1)

    (candidate,) = result.candidates
    assert candidate.id == "alice_ep_live"
    assert candidate.score == pytest.approx(0.8, abs=1e-5)


@pytest.mark.parametrize("fallback_limit", [None, 8])
async def test_maxsim_falls_back_only_when_enabled_and_no_parent_resolves(
    storage: Storage, fallback_limit: int | None
) -> None:
    """VECTOR may fall back to body ANN; the HYBRID fact lane stays empty."""
    await storage.repos.episode.upsert([_episode("ep_live", "mc_live", score=0.7)])
    await storage.repos.atomic_fact.upsert([_fact("af_missing", "ep_missing", 0.95)])

    result = await _recall(storage, top_k=1, fallback_limit=fallback_limit)

    if fallback_limit is None:
        assert result.candidates == []
    else:
        (candidate,) = result.candidates
        assert candidate.id == "alice_ep_live"
        assert candidate.score == pytest.approx(0.7, abs=1e-5)
