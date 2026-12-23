"""Real-LanceDB tests for ``AtomicFactRecaller.facts_for_episodes``.

The memcell bridge is the only path that links facts back to episodes, and
the previous ``parent_type='episode' AND parent_id IN (episode_ids)``
query never matched: cascade writes facts with
``parent_type='memcell'``, ``parent_id=memcell_id``. The fixed version
takes an ``episode_id → [parent_id, ...]`` map from the caller (dual
parent_id: entry_id for post-1.5 facts, memcell_id for pre-1.5 facts),
queries by ``parent_id IN (all_parent_ids)`` and regroups by episode.

These tests exercise the real LanceDB query path (no recaller stubs):
- shared parent → fact appears under both episodes,
- distinct parents → facts bucket exclusively to their owning episode,
- dual parent_id (entry_id + memcell_id) → facts from both eras found,
- empty / unknown parents → empty result, no LanceDB call surprise.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

import pytest

import everos.memory.search.recall.atomic_fact as atomic_fact_module
from everos.component.tokenizer import Tokenizer
from everos.infra.persistence.index.adapters import AtomicFactIndexAdapter
from everos.infra.persistence.lancedb import (
    AtomicFact,
    ParentType,
)
from everos.memory.ports.query import all_of, eq
from everos.memory.search._candidates import FactCandidate
from everos.memory.search.recall.atomic_fact import AtomicFactRecaller, FactsByEpisode
from everos.memory.search.recall.base import RecallerDeps
from tests.fakes.storage import Storage


class _WhitespaceTokenizer(Tokenizer):
    """Trivial tokenizer — the bridge doesn't touch text tokenisation."""

    def tokenize(self, text: str) -> list[str]:
        return text.split()


def _ts() -> _dt.datetime:
    return _dt.datetime(2026, 1, 1, tzinfo=_dt.UTC)


def _fact_row(
    *,
    fid: str,
    memcell_id: str,
    fact: str,
    owner_id: str = "alice",
) -> AtomicFact:
    return AtomicFact(
        id=fid,
        entry_id=fid.split("_", 1)[1] if "_" in fid else fid,
        owner_id=owner_id,
        owner_type="user",
        session_id="sess_1",
        timestamp=_ts(),
        parent_type=ParentType.MEMCELL.value,
        parent_id=memcell_id,
        sender_ids=[owner_id],
        fact=fact,
        fact_tokens=fact,
        md_path=f"users/{owner_id}/.atomic_facts/atomic_fact-2026-01-01.md",
        content_sha256="x" * 64,
        vector=[0.0] * 1024,
    )


@pytest.fixture(autouse=True)
async def _reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate LanceDB to a tmp memory root per test."""
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    yield


def _recaller(storage: Storage) -> AtomicFactRecaller:
    return AtomicFactRecaller(
        RecallerDeps(tokenizer=_WhitespaceTokenizer()),
        AtomicFactIndexAdapter(storage.repos.atomic_fact),
    )


async def _buckets(
    recaller: AtomicFactRecaller, *args: Any, **kwargs: Any
) -> dict[str, list[FactCandidate]]:
    return (await recaller.facts_for_episodes(*args, **kwargs)).buckets


_ALICE_WHERE = all_of(eq("owner_id", "alice"), eq("owner_type", "user"))


async def test_facts_for_episodes_buckets_by_shared_memcell(storage: Storage) -> None:
    """Two episodes sharing one memcell both see the same fact pool.

    Episode-level fan-out (Episode pipeline runs once per cell but emits
    one Episode per user sender) gives multiple LanceDB episode rows
    pointing at the same memcell. The bridge must surface every fact
    that hangs off that memcell under both episode ids.
    """
    await storage.repos.atomic_fact.upsert(
        [
            _fact_row(fid="alice_af_1", memcell_id="mc_shared", fact="likes hiking"),
            _fact_row(fid="alice_af_2", memcell_id="mc_shared", fact="lives in tokyo"),
            _fact_row(fid="alice_af_3", memcell_id="mc_other", fact="prefers oat milk"),
        ]
    )

    ep_to_parents = {
        "alice_ep_a": ["mc_shared"],
        "alice_ep_b": ["mc_shared"],
        "alice_ep_c": ["mc_other"],
    }
    out = await _buckets(
        _recaller(storage), ep_to_parents, _ALICE_WHERE, per_episode=10
    )

    assert sorted(out.keys()) == ["alice_ep_a", "alice_ep_b", "alice_ep_c"]
    assert sorted(f.id for f in out["alice_ep_a"]) == ["alice_af_1", "alice_af_2"]
    assert sorted(f.id for f in out["alice_ep_b"]) == ["alice_af_1", "alice_af_2"]
    assert [f.id for f in out["alice_ep_c"]] == ["alice_af_3"]
    # parent_episode_id is the *bucket* episode, not the underlying memcell:
    # the same fact_1 surfaces twice with different parent_episode_id values.
    fact1_in_a = next(f for f in out["alice_ep_a"] if f.id == "alice_af_1")
    fact1_in_b = next(f for f in out["alice_ep_b"] if f.id == "alice_af_1")
    assert fact1_in_a.parent_episode_id == "alice_ep_a"
    assert fact1_in_b.parent_episode_id == "alice_ep_b"


async def test_facts_for_episodes_returns_empty_for_no_episodes(
    storage: Storage,
) -> None:
    out: dict = await _buckets(_recaller(storage), {}, _ALICE_WHERE, per_episode=10)
    assert out == {}


async def test_facts_for_episodes_skips_unknown_memcells(storage: Storage) -> None:
    """Episodes whose memcell has no facts simply don't appear in the result."""
    await storage.repos.atomic_fact.upsert(
        [_fact_row(fid="alice_af_1", memcell_id="mc_a", fact="hello")]
    )

    out = await _buckets(
        _recaller(storage),
        {"alice_ep_a": ["mc_a"], "alice_ep_b": ["mc_missing"]},
        _ALICE_WHERE,
        per_episode=10,
    )
    assert "alice_ep_a" in out
    assert "alice_ep_b" not in out
    assert [f.id for f in out["alice_ep_a"]] == ["alice_af_1"]


async def test_facts_for_episodes_filters_by_where_clause(storage: Storage) -> None:
    """The caller's where clause is preserved (e.g. owner pinning)."""
    await storage.repos.atomic_fact.upsert(
        [
            _fact_row(
                fid="alice_af_1",
                memcell_id="mc_a",
                fact="alice fact",
                owner_id="alice",
            ),
            _fact_row(
                fid="bob_af_1",
                memcell_id="mc_a",
                fact="bob fact",
                owner_id="bob",
            ),
        ]
    )

    out = await _buckets(
        _recaller(storage),
        {"alice_ep_a": ["mc_a"]},
        _ALICE_WHERE,
        per_episode=10,
    )
    assert [f.id for f in out["alice_ep_a"]] == ["alice_af_1"]


async def test_facts_for_episodes_drops_empty_parent_ids(storage: Storage) -> None:
    """Episodes whose parent_id list contains only empty strings are dropped.

    Real-world cause: a candidate row that lost its ``parent_id`` (data
    corruption, manual edit). The bridge must not crash and must not
    emit ``parent_id IN ('')`` — which would match every empty-string
    row in the table.
    """
    await storage.repos.atomic_fact.upsert(
        [_fact_row(fid="alice_af_1", memcell_id="", fact="orphan fact")]
    )

    out = await _buckets(
        _recaller(storage),
        {"alice_ep_a": [""]},
        _ALICE_WHERE,
        per_episode=10,
    )
    assert out == {}


# ── Hierarchical fact-level scoring (regression for query_vector handling) ──


def _unit_vector(direction: int, dim: int = 1024) -> list[float]:
    """Return a unit vector with 1.0 at ``direction`` axis, 0 elsewhere.

    Used to build deterministic cosine relationships in the tests below:
    same direction → distance 0 (score 1.0); orthogonal → distance 1
    (score 0.0). The ``vector`` field on AtomicFact requires 1024-dim,
    so any test that goes through ``.nearest_to`` needs full-width.
    """
    out = [0.0] * dim
    out[direction] = 1.0
    return out


async def test_facts_for_episodes_assigns_real_cosine_score_with_query_vector(
    storage: Storage,
) -> None:
    """Regression: ``query_vector`` triggers cosine ANN, not flat scan.

    Pre-fix, ``facts_for_episodes`` only ran ``where parent_id IN (...)``
    and emitted every fact with ``score=0.0`` — the hierarchical fact-level
    ranking collapsed to insertion order. Post-fix, ``query_vector``
    flows into ``.nearest_to(...).distance_type('cosine')`` and each
    fact lands with its real query↔fact relevance score.

    Setup:
    - fact A's vector = unit on axis 0 (same direction as the query) →
      cosine distance 0 → score ≈ 1.0.
    - fact B's vector = unit on axis 1 (orthogonal to the query) →
      cosine distance 1 → score ≈ 0.0.

    Assertion: A ranks first AND its score > B's score AND both are
    non-zero-distinguishable (catches the old hardcoded ``0.0`` bug).
    """
    row_a = _fact_row(fid="alice_af_1", memcell_id="mc_shared", fact="close fact")
    row_a.vector = _unit_vector(0)
    row_b = _fact_row(fid="alice_af_2", memcell_id="mc_shared", fact="far fact")
    row_b.vector = _unit_vector(1)
    await storage.repos.atomic_fact.upsert([row_a, row_b])

    out = await _buckets(
        _recaller(storage),
        {"alice_ep_a": ["mc_shared"]},
        _ALICE_WHERE,
        per_episode=10,
        query_vector=_unit_vector(0),
    )

    facts = out["alice_ep_a"]
    assert [f.id for f in facts] == ["alice_af_1", "alice_af_2"], (
        "facts must be ordered by cosine distance ascending (closest first)"
    )
    assert facts[0].score > facts[1].score, "real cosine scoring must differentiate"
    assert facts[0].score > 0.5, "near-identical vectors should score close to 1"
    assert facts[1].score < 0.5, "orthogonal vectors should score close to 0"


async def test_facts_for_episodes_keeps_one_fact_for_each_episode_pool(
    storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A strong parent cannot consume a sibling slot or multiply ANN calls."""
    rows = []
    for index in range(3):
        row = _fact_row(
            fid=f"alice_af_a{index}",
            memcell_id="mc_a",
            fact=f"relevant fact {index}",
        )
        row.vector = _unit_vector(0)
        rows.append(row)

    far = _fact_row(fid="alice_af_b", memcell_id="mc_b", fact="less relevant fact")
    far.vector = _unit_vector(1)
    rows.append(far)
    await storage.repos.atomic_fact.upsert(rows)

    index = AtomicFactIndexAdapter(storage.repos.atomic_fact)
    dense_calls = 0
    dense_search = index.dense_search

    async def counted_dense_search(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal dense_calls
        dense_calls += 1
        return await dense_search(*args, **kwargs)

    monkeypatch.setattr(index, "dense_search", counted_dense_search)
    out = (
        await AtomicFactRecaller(
            RecallerDeps(tokenizer=_WhitespaceTokenizer()),
            index,
        ).facts_for_episodes(
            {"alice_ep_a": ["mc_a"], "alice_ep_b": ["mc_b"]},
            _ALICE_WHERE,
            per_episode=1,
            query_vector=_unit_vector(0),
        )
    ).buckets

    assert len(out["alice_ep_a"]) == 1
    assert [fact.id for fact in out["alice_ep_b"]] == ["alice_af_b"]
    assert dense_calls == 1


async def test_facts_for_episodes_bounds_large_pool_topups(
    storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized pool uses bounded top-ups instead of one query per parent."""
    rows = []
    for index in range(3):
        row = _fact_row(
            fid=f"alice_af_a{index}",
            memcell_id="mc_a",
            fact=f"relevant fact {index}",
        )
        row.vector = _unit_vector(0)
        rows.append(row)
    far = _fact_row(fid="alice_af_b", memcell_id="mc_b", fact="less relevant fact")
    far.vector = _unit_vector(1)
    rows.append(far)
    await storage.repos.atomic_fact.upsert(rows)

    monkeypatch.setattr(atomic_fact_module, "_MAX_FACT_QUERY_ROWS", 2)
    index = AtomicFactIndexAdapter(storage.repos.atomic_fact)
    limits: list[int] = []
    dense_search = index.dense_search

    async def counted_dense_search(*args: Any, **kwargs: Any) -> list[Any]:
        limits.append(kwargs["limit"])
        return await dense_search(*args, **kwargs)

    monkeypatch.setattr(index, "dense_search", counted_dense_search)
    out = (
        await AtomicFactRecaller(
            RecallerDeps(tokenizer=_WhitespaceTokenizer()),
            index,
        ).facts_for_episodes(
            {"alice_ep_a": ["mc_a"], "alice_ep_b": ["mc_b"]},
            _ALICE_WHERE,
            per_episode=1,
            query_vector=_unit_vector(0),
        )
    ).buckets

    assert [fact.id for fact in out["alice_ep_b"]] == ["alice_af_b"]
    assert limits == [2, 1]


async def test_facts_for_episodes_score_zero_without_query_vector(
    storage: Storage,
) -> None:
    """Backward-compat: omitting ``query_vector`` falls back to flat scan.

    Callers that don't need fact-level relevance (e.g. KV-style fetch
    where the parent ranking already encodes the signal) keep the old
    ``score=0.0`` semantics. Documents the explicit contract so the
    fallback path is intentional, not an oversight.
    """
    row = _fact_row(fid="alice_af_1", memcell_id="mc_a", fact="anything")
    row.vector = _unit_vector(0)
    await storage.repos.atomic_fact.upsert([row])

    out = await _buckets(
        _recaller(storage),
        {"alice_ep_a": ["mc_a"]},
        _ALICE_WHERE,
        per_episode=10,
        # no query_vector
    )

    assert out["alice_ep_a"][0].score == 0.0


# ── Dual parent_id (post-1.5 migration) ────────────────────────────────


async def test_facts_for_episodes_dual_parent_id_finds_both_eras(
    storage: Storage,
) -> None:
    """Dual parent_id: facts linked by entry_id AND memcell_id are both found.

    Post-1.5 facts use ``parent_id = episode_entry_id``; pre-1.5 facts
    use ``parent_id = memcell_id``. The caller provides both candidate
    parent_ids in the list, and facts from both eras appear in the
    result bucket.
    """
    await storage.repos.atomic_fact.upsert(
        [
            _fact_row(fid="alice_af_old", memcell_id="mc_1", fact="old era fact"),
            _fact_row(fid="alice_af_new", memcell_id="ep_entry_1", fact="new era fact"),
        ]
    )

    out = await _buckets(
        _recaller(storage),
        {"alice_ep_a": ["ep_entry_1", "mc_1"]},
        _ALICE_WHERE,
        per_episode=10,
    )

    assert sorted(f.id for f in out["alice_ep_a"]) == [
        "alice_af_new",
        "alice_af_old",
    ]


async def test_facts_for_episodes_multiple_parent_ids_dedup_across_episodes(
    storage: Storage,
) -> None:
    """Two episodes sharing one parent_id each see the same fact pool.

    Episode A has [ep_entry_1, mc_shared]; Episode B has [ep_entry_2, mc_shared].
    A fact with parent_id=mc_shared should appear under both episodes.
    """
    await storage.repos.atomic_fact.upsert(
        [
            _fact_row(fid="alice_af_1", memcell_id="mc_shared", fact="shared fact"),
            _fact_row(fid="alice_af_2", memcell_id="ep_entry_1", fact="ep_a only fact"),
        ]
    )

    out = await _buckets(
        _recaller(storage),
        {
            "alice_ep_a": ["ep_entry_1", "mc_shared"],
            "alice_ep_b": ["ep_entry_2", "mc_shared"],
        },
        _ALICE_WHERE,
        per_episode=10,
    )

    # Both episodes get the shared fact
    assert "alice_af_1" in {f.id for f in out["alice_ep_a"]}
    assert "alice_af_1" in {f.id for f in out["alice_ep_b"]}
    # Only ep_a gets the ep_entry_1-linked fact
    assert "alice_af_2" in {f.id for f in out["alice_ep_a"]}
    assert "alice_af_2" not in {f.id for f in out.get("alice_ep_b", [])}


async def test_facts_for_episodes_returns_the_stored_facts(storage: Storage) -> None:
    """Each bucketed fact's record comes back beside it for the shaper."""
    await storage.repos.atomic_fact.upsert(
        [_fact_row(fid="alice_af_1", memcell_id="mc_1", fact="likes hiking")]
    )

    out = await _recaller(storage).facts_for_episodes(
        {"alice_ep_a": ["mc_1"]}, _ALICE_WHERE, per_episode=10
    )

    stored = out.stored_by_id["alice_af_1"]
    assert stored.item.content == "likes hiking"
    assert stored.item.parent_id == "mc_1"
    assert out.buckets["alice_ep_a"][0].metadata == {"parent_id": "mc_1"}


def test_facts_by_episode_within_radius_drops_the_facts_below_it() -> None:
    """Facts under the floor go; an episode left with none drops out."""
    facts = FactsByEpisode(
        buckets={
            "ep_a": [
                FactCandidate(id="f1", parent_episode_id="ep_a", score=0.7),
                FactCandidate(id="f2", parent_episode_id="ep_a", score=0.4),
            ],
            "ep_b": [FactCandidate(id="f3", parent_episode_id="ep_b", score=0.3)],
        },
        stored_by_id={},
    )
    assert facts.within_radius(None) is facts
    kept = facts.within_radius(0.5)
    assert {ep: [f.id for f in fs] for ep, fs in kept.buckets.items()} == {
        "ep_a": ["f1"]
    }
