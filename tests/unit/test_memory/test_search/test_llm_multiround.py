"""Unit tests for ``memory.search.llm_multiround`` (per-sub-query RRF blocks).

White-box: stubs the episode recaller, the query embedder, and the decider LLM
so the block loop runs without LanceDB or a real LLM. Covers the parse helpers,
the :class:`LLMRoundDecider` (JSON -> decision, retries, graceful stop), block
rendering + global indexing, core-so-far rendering, the search loop (early stop
/ sub-query expansion / max-rounds / empty seed), core-first + guarantee-then-fill
assembly, and per-round + final-injection trace completeness.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
from collections.abc import Sequence
from typing import Any

import pytest
from everalgo.testing import FakeLLMClient
from everalgo.types import Candidate

from everos.config.search_runtime import SearchConfigSource
from everos.config.settings import DeciderSettings
from everos.memory.ports import SearchHit
from everos.memory.search import llm_multiround
from everos.memory.search.llm_multiround import (
    LLMRoundDecider,
    RoundDecision,
    _coerce_core_indices,
    _dataset_from_owner,
    _DecisionReply,
    _render_blocks,
    _render_core_so_far,
    search_episodes_llm_multiround,
)
from everos.memory.search.recall import RecallResult

from ._records import hit, recalled, stored_episode

# ── Stubs ────────────────────────────────────────────────────────────────


def _ts() -> _dt.datetime:
    return _dt.datetime(2026, 1, 1, tzinfo=_dt.UTC)


def _ep(entry_id: str, score: float, *, session: str = "sess_a") -> SearchHit[Any]:
    """Episode hit keyed by the global id ``<owner>__<entry_id>``."""
    stored = stored_episode(entry_id, session_id=session)
    keyed = dataclasses.replace(
        stored, ref=dataclasses.replace(stored.ref, id=f"alice__{entry_id}")
    )
    return hit(keyed, score)


def _cand(h: SearchHit[Any]) -> Candidate:
    (cand,) = recalled(h).candidates
    return cand


class _Recaller:
    """Episode recaller. ``per_query`` maps a sparse query -> its own seed, so a
    later sub-query can surface different candidates; otherwise ``seed`` is used.
    Dense recall returns ``seed`` (drive dense off by embedding to ``[]``)."""

    def __init__(
        self,
        *,
        seed: list[SearchHit[Any]],
        per_query: dict[str, list[SearchHit[Any]]] | None = None,
    ) -> None:
        self._seed = seed
        self._per_query = per_query or {}
        self.sparse_queries: list[str] = []
        self.dense_vectors: list[list[float]] = []

    async def sparse_recall(
        self, query: str, where: str, *, limit: int
    ) -> RecallResult[Any]:
        self.sparse_queries.append(query)
        return recalled(*self._per_query.get(query, self._seed), source="keyword")

    async def dense_recall(
        self, vector: Sequence[float], where: str, *, limit: int
    ) -> RecallResult[Any]:
        self.dense_vectors.append(list(vector))
        return recalled(*self._seed)


class _FactRecaller:
    async def facts_for_episodes(self, *a: Any, **k: Any) -> dict[str, list[Any]]:
        return {}


def _script_llm(replies: list[str], *, error_first: int = 0) -> FakeLLMClient:
    """Decider LLM: replays ``replies[i]`` per ``achat`` call (last repeats).

    ``error_first`` raises that many times before the first real reply (retry
    test). Each reply is the JSON text the decider validates. Every call's
    ``max_tokens`` and ``extra`` are recorded on ``calls``: a stub that throws the
    request away cannot fail when the request is wrong.
    """
    state = {"errors": error_first, "replied": 0}

    def _answer(_messages: Any, **_kwargs: Any) -> str:
        if state["errors"] > 0:
            state["errors"] -= 1
            raise RuntimeError("transient decider failure")
        idx = min(state["replied"], len(replies) - 1)
        state["replied"] += 1
        return replies[idx]

    return FakeLLMClient(handler=_answer)


async def _embed(_q: str) -> list[float]:
    return [0.1, 0.2, 0.3, 0.4]


async def _embed_empty(_q: str) -> list[float]:
    return []  # dense recall is skipped when the query vector is falsy


_WHERE = "owner_id = 'alice' AND owner_type = 'user'"


def _reply(indices: list[int], nxt: list[str]) -> str:
    return json.dumps({"core": indices, "next_queries": nxt})


# These tests drive behaviour through the legacy EVEROS_LLMMR_* environment
# overrides, so they inject the live reader rather than a fixed snapshot.
_LIVE_CONFIG = SearchConfigSource()


def _run(
    recaller: _Recaller,
    *,
    llm: FakeLLMClient,
    embed: Any = _embed,
    top_k: int = 10,
    decider: Any = None,
) -> Any:
    return search_episodes_llm_multiround(
        "q",
        owner_id="alice",
        where=_WHERE,
        episode_recaller=recaller,
        atomic_fact_recaller=_FactRecaller(),
        embed_query_fn=embed,
        llm=llm,
        top_k=top_k,
        decider=decider,
        tuning_source=_LIVE_CONFIG.tuning,
        trace_path_source=_LIVE_CONFIG.trace_path,
    )


def _decider(llm: FakeLLMClient) -> LLMRoundDecider:
    return LLMRoundDecider(llm, tuning_source=_LIVE_CONFIG.tuning)


# ── parse helpers ──────────────────────────────────────────────────────────


def test_coerce_core_indices_filters_and_dedups() -> None:
    assert _coerce_core_indices([0, 2, 2, 9, -1, 0], n_evidence=3) == [0, 2]


def test_dataset_from_owner() -> None:
    assert _dataset_from_owner("longmemeval_42") == "longmemeval"
    assert _dataset_from_owner("no_index_here") == "no_index_here"


# ── decider ────────────────────────────────────────────────────────────────


async def test_decider_parses_reply() -> None:
    llm = _script_llm([_reply([0, 2], ["gap one"])])
    d = await _decider(llm)("q?", "(none)", "[block: original question]", 3, 0)
    assert d.core == [0, 2]
    assert d.queries == ["gap one"]
    assert d.stop is False
    assert d.raw is not None


async def test_decider_stop_when_no_queries() -> None:
    d = await _decider(_script_llm([_reply([0], [])]))("q", "(none)", "x", 1, 0)
    assert d.stop is True and d.queries == []


@pytest.fixture
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop the retry backoff so retry-exhausting tests stay sub-second."""
    monkeypatch.setenv("EVEROS_LLMMR_DECIDER_BACKOFF_S", "0")


async def test_decider_falls_back_to_top_core_on_persistent_error(
    _no_backoff: None,
) -> None:
    """Exhausted retries must NOT silently yield an empty core.

    An empty core disables core-first injection for that question and is
    indistinguishable downstream from a decider that legitimately chose nothing,
    so the round falls back to the top-N candidates (evidence is in fused-score
    order) and flags itself via ``failed``.
    """
    llm = _script_llm([_reply([0], [])], error_first=99)
    d = await _decider(llm)("q", "(none)", "x", 5, 0)
    assert d.stop is True and d.queries == []
    assert d.failed is True
    assert d.core == list(range(SearchConfigSource().tuning().fallback_core))


async def test_decider_fallback_core_clamped_to_candidates(_no_backoff: None) -> None:
    llm = _script_llm([_reply([0], [])], error_first=99)
    d = await _decider(llm)("q", "(none)", "x", 1, 0)
    assert d.core == [0]  # never indexes past the candidates it was given


async def test_decider_retries_an_empty_completion() -> None:
    """A reasoning decider can return an empty completion (budget spent on
    reasoning tokens). That is a retryable failure, not a valid 'no decision'."""
    llm = _script_llm(["", _reply([2], [])])
    d = await _decider(llm)("q", "(none)", "x", 3, 0)
    assert d.core == [2] and d.failed is False
    assert llm.call_count == 2  # empty reply consumed one attempt, then succeeded


async def test_decider_retries_a_reply_that_fails_its_model() -> None:
    """The reply is held to ``_DecisionReply``: a string index is not an index."""
    llm = _script_llm(['{"core": ["2"], "next_queries": []}', _reply([2], [])])
    d = await _decider(llm)("q", "(none)", "x", 3, 0)
    assert d.core == [2] and d.failed is False
    assert llm.call_count == 2


async def test_decider_success_is_not_flagged_failed() -> None:
    d = await _decider(_script_llm([_reply([0], [])]))("q", "(none)", "x", 1, 0)
    assert d.failed is False


async def test_decider_retries_then_succeeds(_no_backoff: None) -> None:
    # fails _DECIDER_RETRIES times, then the final attempt parses.
    llm = _script_llm(
        [_reply([1], [])], error_first=SearchConfigSource().tuning().retries
    )
    d = await _decider(llm)("q", "(none)", "x", 3, 0)
    assert d.core == [1]
    assert llm.call_count == SearchConfigSource().tuning().retries + 1


# ── rendering ──────────────────────────────────────────────────────────────


def test_render_blocks_global_index_across_blocks() -> None:
    blocks = [
        ("original question", [_cand(_ep("a", 0.9)), _cand(_ep("b", 0.8))]),
        ("sub one", [_cand(_ep("c", 0.7))]),
    ]
    rendered, global_cands, index_meta = _render_blocks(
        blocks, tuning_source=SearchConfigSource().tuning
    )
    assert "[block: original question]" in rendered
    assert "[block: sub one]" in rendered
    # continuous global index 0,1,2 across the two blocks
    assert [c.id for c in global_cands] == ["alice__a", "alice__b", "alice__c"]
    assert index_meta[2] == {
        "block_id": 1,
        "sub_query": "sub one",
        "rank_in_block": 0,
        "rrf_score": 0.7,
    }
    assert "  2: subject c - summary c" in rendered


def test_render_core_so_far_tags_source() -> None:
    assert (
        _render_core_so_far([], {}, {}, tuning_source=SearchConfigSource().tuning)
        == "(none)"
    )
    cand = {"alice__a": _cand(_ep("a", 0.9))}
    out = _render_core_so_far(
        ["alice__a"],
        {"alice__a": "sub one"},
        cand,
        tuning_source=SearchConfigSource().tuning,
    )
    assert out == '  - [from "sub one"] subject a - summary a'


# ── search loop ────────────────────────────────────────────────────────────


async def test_early_stop_round0_one_llm_call() -> None:
    llm = _script_llm([_reply([0], [])])  # stop immediately
    eps = await _run(_Recaller(seed=[_ep("a", 0.9), _ep("b", 0.5)]), llm=llm)
    assert llm.call_count == 1  # exactly one round
    assert eps[0].id == "alice__a"  # core pinned first


async def test_subquery_expansion_reembeds_and_two_rounds() -> None:
    rec = _Recaller(
        seed=[_ep("a", 0.9)],
        per_query={"gap two": [_ep("z", 0.6, session="s2")]},
    )
    llm = _script_llm([_reply([0], ["gap two"]), _reply([0], [])])
    eps = await _run(rec, llm=llm, embed=_embed_empty)
    assert llm.call_count == 2  # round 0 expanded, round 1 stopped
    assert "gap two" in rec.sparse_queries  # the sub-query was re-recalled
    ids = {e.id for e in eps}
    assert {"alice__a", "alice__z"} <= ids  # both rounds' cores injected


async def test_duplicate_followups_do_not_crowd_out_distinct_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "2")
    monkeypatch.setenv("EVEROS_LLMMR_MAX_SUBQUERIES", "2")
    rec = _Recaller(
        seed=[_ep("seed", 0.9)],
        per_query={
            "alpha": [_ep("alpha", 0.8)],
            "beta": [_ep("beta", 0.7)],
            "gamma": [_ep("gamma", 0.6)],
        },
    )
    llm = _script_llm(
        [_reply([0], [" alpha ", "alpha", " ", "beta", "gamma"]), _reply([], [])]
    )

    eps = await _run(rec, llm=llm, embed=_embed_empty, top_k=3)

    assert [ep.id for ep in eps] == ["alice__seed", "alice__alpha", "alice__beta"]
    assert rec.sparse_queries == ["q", "alpha", "beta"]


async def test_max_rounds_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # never stop (always a next query) + patience disabled -> exactly _MAX_ROUNDS.
    monkeypatch.setenv("EVEROS_LLMMR_PATIENCE", "99")
    llm = _script_llm([_reply([0], ["again"])])  # last reply repeats forever
    await _run(_Recaller(seed=[_ep("a", 0.9)]), llm=llm, embed=_embed_empty)
    assert llm.call_count == SearchConfigSource().tuning().max_rounds


async def test_empty_seed_returns_empty_and_skips_decider() -> None:
    llm = _script_llm([_reply([0], [])])
    eps = await _run(_Recaller(seed=[]), llm=llm, embed=_embed_empty)
    assert eps == []
    assert llm.call_count == 0  # decider never called on an empty seed


async def test_saturation_stop_after_no_new_core() -> None:
    # round 0 cores, round 1 adds no new core -> patience(=1) stops after round 1.
    llm = _script_llm([_reply([0], ["again"]), _reply([], ["again"]), _reply([0], [])])
    rec = _Recaller(seed=[_ep("a", 0.9)])
    await _run(rec, llm=llm, embed=_embed_empty)
    assert llm.call_count == 2


# ── final injection: core-first + guarantee-then-fill ───────────────────────


async def test_core_first_pins_low_scored_core() -> None:
    # core the LOWEST-scored candidate; it must still land at rank 0.
    seed = [_ep("hi", 0.9), _ep("mid", 0.6), _ep("lo", 0.2)]
    llm = _script_llm([_reply([2], [])])  # index 2 == "lo"
    eps = await _run(_Recaller(seed=seed), llm=llm, embed=_embed_empty)
    assert eps[0].id == "alice__lo"  # low-scored core pinned front
    assert {e.id for e in eps} == {"alice__hi", "alice__mid", "alice__lo"}


@pytest.mark.parametrize("guarantee", [0, 1])
async def test_guarantee_backfills_past_core_and_selected_candidates(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, guarantee: int
) -> None:
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "2")
    monkeypatch.setenv("EVEROS_LLMMR_MAX_SUBQUERIES", "2")
    monkeypatch.setenv("EVEROS_LLMMR_GUARANTEE", str(guarantee))
    trace = tmp_path / "coverage.jsonl"
    monkeypatch.setenv("EVEROS_LLMMR_TRACE_DUMP", str(trace))
    anchor, distractor = _ep("anchor", 0.9), _ep("distractor", 0.8)
    shared, beta = _ep("shared", 0.7), _ep("beta", 0.6)
    recaller = _Recaller(
        seed=[anchor, distractor],
        per_query={"alpha": [anchor, shared], "beta": [anchor, shared, beta]},
    )
    llm = _script_llm([_reply([0], ["alpha", "beta"]), _reply([], [])])

    result = await _run(recaller, llm=llm, embed=_embed_empty, top_k=3)

    assert recaller.sparse_queries == ["q", "alpha", "beta"]
    final = json.loads(trace.read_text(encoding="utf-8").splitlines()[-1])
    expected = (
        ["alice__anchor", "alice__shared", "alice__beta"]
        if guarantee
        else ["alice__anchor", "alice__distractor", "alice__shared"]
    )
    assert [episode.id for episode in result] == expected
    assert final["assembly"]["n_guaranteed"] == guarantee * 2


async def test_guarantee_gives_subquery_top1_a_slot() -> None:
    # top_k=2, round0 cores "a"; a later sub-query's rank-0 "z" must be guaranteed
    # a slot over the higher-scored non-core "b" from round 0.
    rec = _Recaller(
        seed=[_ep("a", 0.9), _ep("b", 0.8)],
        per_query={"gap": [_ep("z", 0.4, session="s2")]},
    )
    llm = _script_llm([_reply([0], ["gap"]), _reply([], [])])
    eps = await _run(rec, llm=llm, embed=_embed_empty, top_k=2)
    ids = [e.id for e in eps]
    assert ids[0] == "alice__a"  # core first
    assert "alice__z" in ids  # sub-query top-1 guaranteed a slot despite low score


async def test_repeated_subquery_keeps_best_rrf_score(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lower rank on a repeated lookup must not erase earlier evidence."""
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "3")
    monkeypatch.setenv("EVEROS_LLMMR_PATIENCE", "2")
    monkeypatch.setenv("EVEROS_LLMMR_GUARANTEE", "0")
    trace = tmp_path / "repeated.jsonl"
    monkeypatch.setenv("EVEROS_LLMMR_TRACE_DUMP", str(trace))
    anchor, best, other = _ep("anchor", 1), _ep("best", 1), _ep("other", 1)

    class _RepeatedQueryRecaller(_Recaller):
        async def sparse_recall(
            self, query: str, where: str, *, limit: int
        ) -> RecallResult[Any]:
            if query != "gap":
                return await super().sparse_recall(query, where, limit=limit)
            hits = (
                [anchor, other, best]
                if "gap" in self.sparse_queries
                else [best, other, anchor]
            )
            self.sparse_queries.append(query)
            return recalled(*hits, source="keyword")

    recaller = _RepeatedQueryRecaller(seed=[anchor])
    llm = _script_llm([_reply([0], ["gap"]), _reply([], ["gap"]), _reply([], [])])
    episodes = await _run(recaller, llm=llm, embed=_embed_empty, top_k=2)

    assert recaller.sparse_queries == ["q", "gap", "gap"]
    rounds = [
        json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()
    ]
    first_gap = rounds[1]["recall"]["blocks"][0]["rrf_ranked"]
    repeated_gap = rounds[2]["recall"]["blocks"][0]["rrf_ranked"]
    initial_score = first_gap[0]["rrf_score"]
    assert first_gap[0]["id"] == repeated_gap[2]["id"] == "alice__best"
    assert repeated_gap[2]["rrf_score"] < initial_score
    injected = rounds[-1]["injected"]
    assert [episode.id for episode in episodes] == ["alice__anchor", "alice__best"]
    assert injected[1]["slot_source"] == "maxscore-fill"
    assert episodes[1].score == pytest.approx(initial_score)
    assert injected[1]["max_rrf_score"] == pytest.approx(initial_score)
    assert injected[1]["per_subquery_scores"]["gap"] == pytest.approx(initial_score)


# ── trace completeness (schema C) ───────────────────────────────────────────

_PER_ROUND = {
    "dataset",
    "owner_id",
    "question_id",
    "question",
    "round_idx",
    "round_kind",
    "evidence",
    "core_indices",
    "core_session_ids",
    "core_source_subquery",
    "core_added",
    "core_carried_in",
    "stop",
    "next_queries",
    "recall",
    "timing_s",
    "decider",
}
_EVI = {
    "global_index",
    "block_id",
    "sub_query",
    "id",
    "session_id",
    "subject",
    "summary",
    "rrf_score",
    "rank_in_block",
}
_BLK = {
    "sub_query",
    "n_sparse",
    "n_dense",
    "topk_kept",
    "sparse",
    "dense",
    "rrf_ranked",
}
_RRK = {"id", "session_id", "rrf_score", "rank", "in_sparse", "in_dense"}
_FINAL = {
    "dataset",
    "owner_id",
    "question_id",
    "question",
    "round_idx",
    "injected",
    "assembly",
}
_INJ = {
    "rank",
    "id",
    "session_id",
    "timestamp",
    "is_core",
    "slot_source",
    "max_rrf_score",
    "max_rrf_subquery",
    "per_subquery_scores",
}
_ASM = {"n_core", "n_guaranteed", "n_filled", "top_k", "subqueries_seen"}


async def test_trace_records_every_schema_field(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv("EVEROS_LLMMR_TRACE_DUMP", str(trace))
    rec = _Recaller(
        seed=[_ep("a", 0.9, session="s5"), _ep("b", 0.7, session="s8")],
        per_query={"gap": [_ep("z", 0.5, session="s2")]},
    )
    llm = _script_llm([_reply([0], ["gap"]), _reply([0], [])])
    await search_episodes_llm_multiround(
        "the question?",
        owner_id="longmemeval_0",
        where=_WHERE,
        episode_recaller=rec,
        atomic_fact_recaller=_FactRecaller(),
        embed_query_fn=_embed_empty,
        llm=llm,
        top_k=20,
        tuning_source=_LIVE_CONFIG.tuning,
        trace_path_source=_LIVE_CONFIG.trace_path,
    )
    recs = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    per_round = [r for r in recs if r.get("round_idx") is not None]
    final = [r for r in recs if r.get("round_idx") is None]
    assert len(per_round) == 2 and len(final) == 1

    for r in per_round:
        assert set(r) >= _PER_ROUND, _PER_ROUND - set(r)
        assert set(r["decider"]) == {"tokens", "raw"}
        for e in r["evidence"]:
            assert set(e) >= _EVI, _EVI - set(e)
        for b in r["recall"]["blocks"]:
            assert set(b) >= _BLK, _BLK - set(b)
            for rr in b["rrf_ranked"]:
                assert set(rr) >= _RRK, _RRK - set(rr)

    assert per_round[0]["round_kind"] == "seed"
    assert per_round[1]["round_kind"] == "subquery"
    assert per_round[0]["core_source_subquery"] == ["original question"]
    assert per_round[0]["core_carried_in"] == []
    assert [c["id"] for c in per_round[1]["core_carried_in"]] == ["alice__a"]
    assert [c["id"] for c in per_round[1]["core_added"]] == ["alice__z"]

    fin = final[0]
    assert set(fin) >= _FINAL
    assert set(fin["assembly"]) >= _ASM
    for it in fin["injected"]:
        assert set(it) >= _INJ, _INJ - set(it)
        assert it["slot_source"] in {"core", "guarantee-top1", "maxscore-fill"}
    # "z" was surfaced only by the sub-query "gap": max_rrf_subquery reflects it.
    z = next(it for it in fin["injected"] if it["id"] == "alice__z")
    assert z["max_rrf_subquery"] == "gap"


async def test_trace_off_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVEROS_LLMMR_TRACE_DUMP", raising=False)
    # No dump env -> the loop must run and return without touching any file.
    llm = _script_llm([_reply([0], [])])
    eps = await _run(_Recaller(seed=[_ep("a", 0.9)]), llm=llm, embed=_embed_empty)
    assert eps and eps[0].id == "alice__a"


def test_decider_text_defaults_to_summary_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default is the historical summary-only view so an in-flight comparison
    cannot silently change behaviour when the code is redeployed."""
    monkeypatch.setenv("EVEROS_LLMMR_DECIDER_FULL_TEXT", "0")
    meta = {"summary": "short 200-char preview", "episode": "the full body " * 50}
    assert (
        llm_multiround._decider_text(meta, tuning_source=SearchConfigSource().tuning)
        == "short 200-char preview"
    )


def test_decider_text_full_mode_picks_the_longer_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stores disagree on which column holds the body: LoCoMo / DeepSeek / Gemini
    keep a 200-char prefix in ``summary`` and the body in ``episode``; the 27B and
    GPT LongMemEval stores keep the body in ``summary`` with ``episode`` empty.
    Picking the longer field is correct on both layouts without store detection.
    """
    monkeypatch.setenv("EVEROS_LLMMR_DECIDER_FULL_TEXT", "1")
    body = "the full body " * 50
    assert (
        llm_multiround._decider_text(
            {"summary": "prefix", "episode": body},
            tuning_source=SearchConfigSource().tuning,
        )
        == body
    )
    assert (
        llm_multiround._decider_text(
            {"summary": body, "episode": ""}, tuning_source=SearchConfigSource().tuning
        )
        == body
    )
    assert (
        llm_multiround._decider_text({}, tuning_source=SearchConfigSource().tuning)
        == ""
    )


async def test_injection_never_exceeds_top_k_when_core_is_large() -> None:
    """Core-first must honour ``top_k``.

    The guarantee and fill stages already stop at ``top_k``; core-first used to be
    uncapped, so a decider that accumulated more core than the budget silently
    returned more episodes than the caller asked for (measured at 20.8% of
    SubtleMemory questions, up to 3.4x the budget), which breaks any same-budget
    comparison between retrieval methods.
    """
    seed = [_ep(f"e{i}", 1.0 - i / 100) for i in range(12)]
    # Round 0 selects 8 core, round 1 selects 8 more -> 16 core for a top_k of 5.
    llm = _script_llm(
        [_reply(list(range(8)), ["more"]), _reply([*range(8, 12), 0, 1], [])]
    )
    out = await _run(_Recaller(seed=seed), llm=llm, top_k=5)
    assert len(out) == 5


async def test_core_overflow_env_restores_uncapped_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pre-fix behaviour stays reachable so a prior run can be reproduced."""
    monkeypatch.setenv("EVEROS_LLMMR_CORE_OVERFLOW", "1")
    seed = [_ep(f"e{i}", 1.0 - i / 100) for i in range(12)]
    llm = _script_llm([_reply(list(range(8)), [])])
    out = await _run(_Recaller(seed=seed), llm=llm, top_k=5)
    assert len(out) == 8  # core kept beyond the budget, as before


async def test_injected_decider_drives_the_loop_instead_of_the_prompt_llm() -> None:
    """An injected decider must drive the loop, and the prompt-LLM must not run.

    The ``decider`` parameter and the RoundDecider protocol exist so a Phase-2 RL policy
    can BE the decider and reuse this loop verbatim as its environment. The body used to
    ignore the argument and always build LLMRoundDecider, which forced an RL environment
    to re-implement retrieval / block rendering / core accumulation / stop conditions --
    and re-implementing diverged: 25/25 sampled sub-queries retrieved a different
    candidate set (Jaccard median 0.538) because the HTTP search route dispatches to the
    hybrid hierarchy pipeline, not this file's per-sub-query rrf(sparse, dense)[:topk].
    """
    seen: list[dict[str, object]] = []

    async def policy(
        question: str,
        core_so_far: str,
        evidence: str,
        n_candidates: int,
        round_idx: int,
    ) -> RoundDecision:
        seen.append(
            {
                "round_idx": round_idx,
                "n_candidates": n_candidates,
                "core_so_far": core_so_far,
                "has_blocks": "[block:" in evidence,
            }
        )
        return RoundDecision(core=[0], queries=[], stop=True)

    llm = _script_llm([_reply([0], [])])
    eps = await _run(_Recaller(seed=[_ep("a", 0.9)]), llm=llm, decider=policy)

    assert seen, "the injected decider was never called"
    assert llm.call_count == 0, (
        "the prompt-LLM decider must not run when one is injected"
    )
    assert seen[0]["round_idx"] == 0
    assert seen[0]["core_so_far"] == "(none)", "round 0 starts with an empty core"
    assert seen[0]["has_blocks"], "the decider must receive the blocked evidence view"
    assert eps, "the loop must still produce an injection"


# -- the settings that bound one round belong to the decider's client ----------


async def test_the_decider_leaves_its_reply_cap_and_extra_to_its_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing per call that would override the client built from ``[llm.decider]``.

    The cap and ``extra`` used to be passed on every call from ``[decider]``; a
    per-call value beats the client's own, so ``[llm.decider].max_tokens`` would
    have been silently replaced by ``[decider]``'s 512. That the built client
    really sends them is pinned where it is built
    (``test_llm_task_resolution.py``). Set here through the deprecated names to
    show they no longer leak in per call either.
    """
    monkeypatch.setenv("EVEROS_DECIDER__MAX_TOKENS", "256")
    monkeypatch.setenv(
        "EVEROS_DECIDER__EXTRA",
        '{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}',
    )
    llm = _script_llm([_reply([0], [])])
    await _decider(llm)("q", "(none)", "x", 1, 0)

    (call,) = llm.calls
    assert call.response_format is _DecisionReply
    assert call.max_tokens is None
    assert call.extra == {}


def test_render_reads_injected_configuration_for_each_candidate() -> None:
    snapshots = iter(
        [
            DeciderSettings(full_text=False),
            DeciderSettings(full_text=True),
        ]
    )
    candidates = [_cand(_ep("a", 0.9)), _cand(_ep("b", 0.8))]
    for candidate in candidates:
        candidate.metadata.update(summary="short", episode="long episode body")
    rendered, _, _ = _render_blocks(
        [("question", candidates)], tuning_source=lambda: next(snapshots)
    )
    assert "  0: " in rendered and rendered.splitlines()[1].endswith("short")
    assert rendered.splitlines()[2].endswith("long episode body")
    with pytest.raises(StopIteration):
        next(snapshots)


async def test_search_keeps_configuration_and_trace_read_boundaries() -> None:
    reads: list[str] = []
    tune_count = 0

    def tuning() -> DeciderSettings:
        nonlocal tune_count
        tune_count += 1
        reads.append("tuning")
        # The second core candidate still rereads the source even after top_k.
        return DeciderSettings(max_rounds=1, core_overflow=tune_count == 5)

    def trace_path() -> str | None:
        reads.append("trace")
        return None

    async def decide(*args: Any) -> RoundDecision:
        reads.append("decision")
        return RoundDecision(stop=True, queries=[], core=[0, 1])

    result = await search_episodes_llm_multiround(
        "q",
        owner_id="alice",
        where=_WHERE,
        episode_recaller=_Recaller(seed=[_ep("a", 0.9), _ep("b", 0.8)]),
        atomic_fact_recaller=_FactRecaller(),
        embed_query_fn=_embed_empty,
        llm=_script_llm([]),
        top_k=1,
        decider=decide,
        tuning_source=tuning,
        trace_path_source=trace_path,
    )
    assert len(result) == 2
    assert reads == [
        "tuning",
        "tuning",
        "tuning",
        "decision",
        "trace",
        "tuning",
        "tuning",
        "trace",
    ]


async def test_decider_rereads_injected_source_on_each_call() -> None:
    reads: list[int] = []

    def tuning() -> DeciderSettings:
        reads.append(len(reads))
        return DeciderSettings()

    decider = LLMRoundDecider(
        _script_llm([_reply([0], []), _reply([0], [])]), tuning_source=tuning
    )
    await decider("q", "", "evidence", 1, 0)
    await decider("q", "", "evidence", 1, 1)
    assert reads == [0, 1]
