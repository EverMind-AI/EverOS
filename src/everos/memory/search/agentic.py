"""Episode AGENTIC cluster-path orchestration with a bounded cluster scope.

Implements the cluster main path from ``benchmarks/common/stages/search.py``
(``enable_cluster_retrieval=True``):

    fact-MaxSim (dense + sparse)
        -> ahybrid_retrieve  (hybrid_full)
        -> acluster_retrieve (cluster_scoped, base=hybrid_full)
        -> aagentic_retrieve (base=cluster_scoped, round2=hybrid_full)

Hyperparameters match benchmark ``config.py`` defaults and are frozen as
module-level constants — no env/TOML knobs at this layer. Each MaxSim lane
reads at most 500 atomic facts plus the episodes themselves (body vector and
BM25), so an episode without atomic facts is still recalled. The cluster scope
is the clustered episodes only and holds at most 100 of them: the base hits
first, then the members closest to the query by body vector. An empty scope
(no cluster yet, or no base hit in one) falls back to the un-scoped hybrid:
``aagentic_retrieve`` returns nothing on an empty Round 1, so Round 2 would
never get the chance.

id contract: candidates flowing through the pipeline are episodes keyed
by ``entry_id`` (the MaxSim parent fetch and the cluster corpus both key
that way, matching ``Cluster.members``). Every record recalled along the
way is kept by that key, and the shaper builds the DTO -- with the
episode's global id -- from it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, tzinfo
from typing import TYPE_CHECKING, Any

from everalgo.rank.agentic import aagentic_retrieve
from everalgo.rank.cluster import acluster_retrieve
from everalgo.rank.hybrid import ahybrid_retrieve
from everalgo.rank.maxsim import amaxsim_retrieve
from everalgo.types import Candidate

from everos.core.observability.logging import get_logger
from everos.core.observability.tracing import memory_span
from everos.memory.mappers import cluster as cluster_mapper
from everos.memory.models import Episode
from everos.memory.ports import ClusterStore, Filter, Scope, Stored
from everos.memory.search.callbacks import build_rerank_fn
from everos.memory.search.recall import RecallResult
from everos.memory.search.shaper import shape_episodes

from .dto import SearchEpisodeItem

logger = get_logger(__name__)

if TYPE_CHECKING:
    from everalgo.llm import LLMClient

    from everos.component.rerank import RerankProvider
    from everos.memory.search.recall.atomic_fact import AtomicFactRecaller
    from everos.memory.search.recall.episode import EpisodeRecaller

# ── Benchmark hyperparameters (config.py defaults) ──────────────────────────
_DENSE_CANDIDATES: int = 50
_SPARSE_CANDIDATES: int = 50
_HYBRID_RRF_K: int = 40
_CLUSTER_BASE_CANDIDATES: int | None = None
_CLUSTER_TOP_K: int = 10
# Bounds the Round-1 rerank however large the selected clusters are.
_CLUSTER_MAX_MEMBERS: int = 100
_ROUND1_TOP_N: int = 50
_ROUND1_RERANK_TOP_N: int = 10
_ROUND2_CAP: int = 40
_MULTI_QUERY_COUNT: int = 3
_REFINEMENT_STRATEGY: str = "multi_query"

# Child-pool size per MaxSim lane: bounds the fact ANN however many facts an
# owner has.
_FACT_CHILD_CANDIDATES: int = 500

# Qwen3-Reranker task instruction for the search scene (benchmark
# ``config.reranker_instruction``). Steers the cross-encoder toward fact /
# entity / detail relevance rather than topical similarity.
_RERANK_INSTRUCTION: str = (
    "Determine if the passage contains specific facts, entities "
    "(names, dates, locations), or details that directly answer the question."
)


async def search_episodes_agentic(
    query: str,
    *,
    owner_id: str,
    where: Filter,
    app_id: str = "default",
    project_id: str = "default",
    episode_recaller: EpisodeRecaller,
    atomic_fact_recaller: AtomicFactRecaller,
    cluster_store: ClusterStore,
    embed_query_fn: Callable[[str], Awaitable[list[float]]],
    reranker: RerankProvider,
    llm: LLMClient,
    top_k: int,
    radius: float | None = None,
    tz: tzinfo = UTC,
) -> list[SearchEpisodeItem]:
    """Episode AGENTIC search via cluster-scoped MaxSim with bounded rerank work.

    Args:
        query: User search query.
        owner_id: Owner whose memories are searched.
        where: Compiled filter (owner + any request filters).
        episode_recaller: Episode-table sparse + dense + fetch callbacks.
        atomic_fact_recaller: AtomicFact-table sparse + dense callbacks.
        cluster_store: Source of the owner's user-memory clusters.
        embed_query_fn: Async ``(str) -> list[float]`` query embedder.
        reranker: Cross-encoder rerank provider.
        llm: LLM client for sufficiency check + multi-query generation.
        top_k: Maximum episodes to return (maps to ``top_n`` in aagentic_retrieve).
        radius: Cosine floor applied to every dense recall before fusion;
            ``None`` keeps all.

    Returns:
        Ranked list of at most ``top_k`` ``SearchEpisodeItem`` objects.
        Empty when retrieval returns nothing.
    """

    # Every episode recalled on the way, by the entry id the pipeline keys on.
    episodes_by_entry: dict[str, Stored[Episode]] = {}

    def _keep(result: RecallResult[Episode]) -> list[Candidate]:
        episodes_by_entry.update(result.stored_by_id)
        return result.candidates

    # 1. Fact-level child retrieve closures (dense + sparse via both tables).
    async def _fact_dense(q: str, k: int) -> list[Candidate]:
        vec = await embed_query_fn(q)
        if not vec:
            return []
        fact_results, ep_results = await asyncio.gather(
            atomic_fact_recaller.dense_recall(vec, where, limit=k),
            episode_recaller.dense_recall_as_child(vec, where, limit=k),
        )
        return (
            fact_results.within_radius(radius).candidates
            + ep_results.within_radius(radius).candidates
        )

    async def _fact_sparse(q: str, k: int) -> list[Candidate]:
        fact_results, ep_results = await asyncio.gather(
            atomic_fact_recaller.sparse_recall(q, where, limit=k),
            episode_recaller.sparse_recall_as_child(q, where, limit=k),
        )
        return fact_results.candidates + ep_results.candidates

    # 2. parent_fetch: maps entry_ids (from atomic_fact.parent_id) to episodes.
    #    Atomic facts always point to episodes via entry_id regardless of
    #    whether the episode is memcell-based or cluster-merged.
    async def _parent_fetch(parent_ids: list[str]) -> list[Candidate]:
        parents = _keep(await episode_recaller.fetch_parents(parent_ids, where))
        return [_with_doc_metadata(c) for c in parents]

    # 3. MaxSim RetrieveFns: fact vectors/BM25 -> max-pool by memcell -> candidates.
    async def _dense(q: str, k: int) -> list[Candidate]:
        return await amaxsim_retrieve(
            q,
            child_retrieve=_fact_dense,
            parent_fetch=_parent_fetch,
            top_n=k,
            child_candidates=_FACT_CHILD_CANDIDATES,
        )

    async def _sparse(q: str, k: int) -> list[Candidate]:
        return await amaxsim_retrieve(
            q,
            child_retrieve=_fact_sparse,
            parent_fetch=_parent_fetch,
            top_n=k,
            child_candidates=_FACT_CHILD_CANDIDATES,
        )

    # 4. hybrid_full: RRF fusion of dense + sparse MaxSim.
    async def hybrid_full(q: str, k: int) -> list[Candidate]:
        with memory_span(
            "everos.search.recall",
            observation_type="retriever",
            metadata={"phase": "agentic_hybrid"},
        ):
            return await ahybrid_retrieve(
                q,
                dense_retrieve=_dense,
                sparse_retrieve=_sparse,
                top_n=k,
                dense_candidates=_DENSE_CANDIDATES,
                sparse_candidates=_SPARSE_CANDIDATES,
                rrf_k=_HYBRID_RRF_K,
            )

    # 5. Load the cluster snapshot and its in-scope members (entry-id keyed).
    #    Reshape metadata to the everalgo doc contract so the sufficiency /
    #    multi-query LLM prompt (rendered by ``_format_docs``) sees the episode
    #    body and a ms-epoch date instead of the memcell id.
    owner_scope = Scope(
        app_id=app_id, project_id=project_id, owner_id=owner_id, owner_type="user"
    )
    clusters = [
        cluster_mapper.to_algo(c)
        for c in await cluster_store.list_for_owner(owner_scope, "user_memory")
    ]
    clustered = {member for c in clusters for member in c.members}
    all_docs = [
        _with_doc_metadata(c)
        for c in _keep(await episode_recaller.fetch_all_for_owner(where))
        if c.id in clustered
    ]

    # 6. member_retrieve: ranks a cluster scope over the budget by body vector.
    #    No radius: it orders members already in scope, and a scope within the
    #    budget is not floored either.
    async def member_retrieve(
        q: str, member_ids: Sequence[str], k: int
    ) -> list[Candidate]:
        vec = await embed_query_fn(q)
        if not vec:
            return []
        recalled = await episode_recaller.dense_recall_among(
            vec, member_ids, where, limit=k
        )
        return recalled.candidates

    # 7. cluster_scoped: narrows hybrid_full to the top-K clusters' members.
    async def cluster_scoped(q: str, k: int) -> list[Candidate]:
        # No recall span here: cluster_scoped delegates to hybrid_full, which
        # owns the recall span (and does the embedding). Wrapping it too
        # produced a duplicate, same-name everos.search.recall nested in itself.
        if not all_docs:
            return await hybrid_full(q, k)
        candidates = await acluster_retrieve(
            q,
            base_retrieve=hybrid_full,
            base_candidates=_CLUSTER_BASE_CANDIDATES,
            clusters=clusters,
            all_docs=all_docs,
            cluster_top_k=_CLUSTER_TOP_K,
            max_members=_CLUSTER_MAX_MEMBERS,
            member_retrieve=member_retrieve,
        )
        return candidates or await hybrid_full(q, k)

    # 8. Cross-encoder rerank fn (2-arg RerankFn, no internal truncation).
    rerank_fn = build_rerank_fn(
        reranker, text_field="text", instruction=_RERANK_INSTRUCTION
    )

    # 9. aagentic_retrieve — benchmark cluster main path.
    candidates, decision = await aagentic_retrieve(
        query,
        base_retrieve=cluster_scoped,
        round2_retrieve=hybrid_full,
        llm=llm,
        rerank_fn=rerank_fn,
        round2_cap=_ROUND2_CAP,
        top_n=top_k,
        round1_top_n=_ROUND1_TOP_N,
        round1_rerank_top_n=_ROUND1_RERANK_TOP_N,
        refinement_strategy=_REFINEMENT_STRATEGY,
        multi_query_count=_MULTI_QUERY_COUNT,
        rrf_k=_HYBRID_RRF_K,
        tz=tz,
    )

    round_tag = "round1" if decision.is_sufficient else "round2"
    logger.info("agentic_search_decision", round=round_tag, query=query[:80])

    # 10. Shape from the recalled records, keyed by entry id like the candidates.
    return shape_episodes(candidates, episodes_by_entry)


def _with_doc_metadata(candidate: Candidate) -> Candidate:
    """Bridge an episode candidate to the everalgo ``_format_docs`` contract.

    ``aagentic_retrieve`` renders Round-1 candidates into the sufficiency /
    multi-query LLM prompt via ``everalgo.rank.agentic._format_docs``, which
    reads ``metadata["episode"]`` as a dict with ``subject`` + ``content``
    and the date from a ms-epoch ``metadata["timestamp"]``. The recalled
    metadata carries the body as a flat ``episode`` string; the flat body is
    also kept as ``text`` for the cross-encoder. For an empty body (recallable
    by its subject or atomic facts), both consumers use the same nonempty
    passage, so one incomplete episode cannot abort the entire search.
    """
    metadata: dict[str, Any] = dict(candidate.metadata)
    episode = metadata.get("episode")
    if isinstance(episode, str):
        passage = episode
        if not passage.strip():
            passage = (
                (metadata.get("summary") or "").strip()
                or (metadata.get("subject") or "").strip()
                or "(empty)"
            )
        metadata["text"] = passage
        metadata["episode"] = {
            "subject": metadata.get("subject", ""),
            "content": passage,
        }
    return candidate.model_copy(update={"metadata": metadata})
