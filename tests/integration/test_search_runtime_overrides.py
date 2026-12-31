"""Invalid legacy search overrides degrade to configured bounds during search."""

from __future__ import annotations

import datetime as dt

import pytest
from everalgo.testing import FakeLLMClient

from everos.config import load_settings
from everos.config.search_runtime import SearchConfigSource
from everos.infra.persistence.index.adapters import EpisodeIndexAdapter
from everos.infra.persistence.records import Episode
from everos.memory.search.dto import SearchMethod, SearchRequest
from everos.memory.search.manager import SearchManager
from everos.memory.search.recall.base import RecallerDeps
from everos.memory.search.recall.episode import EpisodeRecaller
from tests.fakes import (
    FakeEmbeddingProvider,
    static_trace_path,
    unscripted_llm,
)
from tests.fakes.storage import Storage


class _WhitespaceTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return text.split()


def _episode(vector: list[float]) -> Episode:
    return Episode(
        id="alice_seed",
        entry_id="seed",
        owner_id="alice",
        owner_type="user",
        session_id="s1",
        timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        parent_id="mc_seed",
        sender_ids=["alice"],
        subject="seed",
        summary="seed summary",
        episode="seed body",
        episode_tokens="seed",
        md_path="users/alice/episodes/episode-2026-01-01.md",
        content_sha256="x" * 64,
        vector=vector,
    )


def _manager(storage: Storage, llm: FakeLLMClient) -> SearchManager:
    settings = load_settings()
    return SearchManager(
        episode_recaller=EpisodeRecaller(
            RecallerDeps(tokenizer=_WhitespaceTokenizer()),
            EpisodeIndexAdapter(storage.repos.episode),
        ),
        atomic_fact_recaller=None,  # type: ignore[arg-type]
        agent_case_recaller=None,  # type: ignore[arg-type]
        agent_skill_recaller=None,  # type: ignore[arg-type]
        profile_recaller=None,  # type: ignore[arg-type]
        session_buffer=None,  # type: ignore[arg-type]
        cluster_store=None,  # type: ignore[arg-type]
        embedding=FakeEmbeddingProvider(dim=settings.embedding.dim),
        reranker=None,
        llm_client=unscripted_llm(),
        decider_client=llm,
        tuning_source=SearchConfigSource().tuning,
        trace_path_source=static_trace_path(),
    )


@pytest.mark.parametrize(
    ("legacy_env", "invalid_raw"),
    [
        ("EVEROS_LLMMR_MAX_ROUNDS", "0"),
        ("EVEROS_LLMMR_RRF_K", "-1"),
    ],
)
async def test_invalid_legacy_override_keeps_multiround_search_working(
    storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
    legacy_env: str,
    invalid_raw: str,
) -> None:
    monkeypatch.setenv(legacy_env, invalid_raw)
    dim = load_settings().embedding.dim
    await storage.repos.episode.upsert([_episode([1.0, *([0.0] * (dim - 1))])])
    llm = FakeLLMClient(responses=['{"core": [0], "next_queries": []}'])

    response = await _manager(storage, llm).search(
        SearchRequest(
            user_id="alice",
            query="seed",
            method=SearchMethod.LLM_MULTIROUND,
            top_k=1,
        )
    )

    assert [episode.id for episode in response.data.episodes] == ["alice_seed"]
    assert llm.call_count == 1
