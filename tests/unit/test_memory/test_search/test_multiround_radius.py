"""Exercise LLM multiround radius handling with real BM25 and ANN recall."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import pytest
from everalgo.testing import FakeLLMClient

from everos.component.tokenizer import Tokenizer
from everos.config import load_settings
from everos.infra.persistence.index.adapters import EpisodeIndexAdapter
from everos.infra.persistence.records import Episode
from everos.memory.search.dto import SearchMethod, SearchRequest
from everos.memory.search.manager import SearchManager
from everos.memory.search.recall.base import RecallerDeps
from everos.memory.search.recall.episode import EpisodeRecaller
from tests.fakes import static_trace_path, static_tuning, unscripted_llm
from tests.fakes.storage import Storage


class _WhitespaceTokenizer(Tokenizer):
    def tokenize(self, text: str) -> list[str]:
        return text.split()


def _vector(x: float, y: float, z: float = 0.0) -> list[float]:
    return [x, y, z, *([0.0] * (load_settings().embedding.dim - 3))]


class _QueryEmbedding:
    def __init__(self) -> None:
        self.dim = load_settings().embedding.dim

    async def embed_query(self, text: str) -> list[float]:
        return _vector(1.0, 0.0) if text == "seed" else _vector(0.0, 1.0)


def _episode(entry_id: str, vector: list[float], tokens: str) -> Episode:
    return Episode(
        id=f"alice_{entry_id}",
        entry_id=entry_id,
        owner_id="alice",
        owner_type="user",
        session_id="s1",
        timestamp=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        parent_id=f"mc_{entry_id}",
        sender_ids=["alice"],
        subject=entry_id,
        summary=f"summary {entry_id}",
        episode=f"body {entry_id}",
        episode_tokens=tokens,
        md_path="users/alice/episodes/episode-2026-01-01.md",
        content_sha256="x" * 64,
        vector=vector,
    )


def _manager(storage: Storage, llm: FakeLLMClient, trace_path: Path) -> SearchManager:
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
        embedding=_QueryEmbedding(),  # type: ignore[arg-type]
        reranker=None,
        llm_client=unscripted_llm(),
        decider_client=llm,
        tuning_source=static_tuning(),
        trace_path_source=static_trace_path(str(trace_path)),
    )


@pytest.mark.parametrize(
    ("top_k", "radius", "has_floor"),
    [
        (10, 0.5, True),
        (-1, None, True),
        (-1, 0.0, False),
        (10, None, False),
        (10, 1.0, True),
    ],
)
async def test_multiround_applies_radius_before_rrf_in_every_round(
    storage: Storage,
    tmp_path: Path,
    top_k: int,
    radius: float | None,
    has_floor: bool,
) -> None:
    negative = -math.sqrt(0.5)
    await storage.repos.episode.upsert(
        [
            _episode("seed_hit", _vector(1.0, 0.0), "unrelated"),
            _episode("gap_hit", _vector(0.0, 1.0), "unrelated"),
            _episode("weak", _vector(0.0, 0.0, 1.0), "unrelated"),
            _episode("negative", _vector(negative, negative), "unrelated"),
            _episode("keyword", _vector(negative, negative), "seed gap"),
        ]
    )
    llm = FakeLLMClient(
        responses=[
            '{"core": [], "next_queries": ["gap"]}',
            '{"core": [], "next_queries": []}',
        ]
    )
    trace_path = tmp_path / "rounds.jsonl"
    response = await _manager(storage, llm, trace_path).search(
        SearchRequest(
            user_id="alice",
            query="seed",
            method=SearchMethod.LLM_MULTIROUND,
            top_k=top_k,
            radius=radius,
        )
    )

    records = [json.loads(line) for line in trace_path.read_text().splitlines()]
    blocks = [
        record["recall"]["blocks"][0]
        for record in records
        if record["round_idx"] is not None
    ]
    assert llm.call_count == len(blocks) == 2
    if has_floor:
        expected_dense = [{"alice_seed_hit"}, {"alice_gap_hit"}]
    else:
        # The index adapter clips cosine similarities to [0, 1]. An
        # explicit zero therefore admits the same hits as no floor.
        all_dense = {
            "alice_seed_hit",
            "alice_gap_hit",
            "alice_weak",
            "alice_negative",
            "alice_keyword",
        }
        expected_dense = [all_dense, all_dense]

    for block, expected in zip(blocks, expected_dense, strict=True):
        assert {candidate["id"] for candidate in block["dense"]} == expected
        assert {candidate["id"] for candidate in block["sparse"]} == {"alice_keyword"}
        assert {candidate["id"] for candidate in block["rrf_ranked"]} == (
            expected | {"alice_keyword"}
        )
    assert {episode.id for episode in response.data.episodes} == (
        expected_dense[0] | expected_dense[1] | {"alice_keyword"}
    )


async def test_multiround_empty_seed_after_radius_skips_decider(
    storage: Storage, tmp_path: Path
) -> None:
    await storage.repos.episode.upsert(
        [_episode("weak", _vector(0.0, 0.0, 1.0), "unrelated")]
    )
    llm = FakeLLMClient(responses=['{"core": [], "next_queries": []}'])

    trace_path = tmp_path / "empty.jsonl"
    response = await _manager(storage, llm, trace_path).search(
        SearchRequest(
            user_id="alice",
            query="seed",
            method=SearchMethod.LLM_MULTIROUND,
            top_k=10,
            radius=0.5,
        )
    )

    assert response.data.episodes == []
    assert llm.call_count == 0

    final = json.loads(trace_path.read_text(encoding="utf-8"))
    assert final["round_idx"] is None
    assert "core_indices" not in final
    assert (final["owner_id"], final["question"]) == ("alice", "seed")
    assert final["injected"] == []
