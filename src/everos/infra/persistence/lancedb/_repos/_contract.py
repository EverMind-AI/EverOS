"""The neutral index contract, spoken natively by the LanceDB repositories.

:class:`LanceIndexContract` is mixed into every per-table repository next to
its chassis base (``LanceRepoBase`` / ``LanceDailyLogRepoBase``). The chassis
speaks LanceDB's SQL-like ``where`` strings; the contract
(:mod:`everos.infra.persistence.index.protocols`) speaks the neutral
:class:`Filter`. The mixin renders one into the other on the way down and
adds the reads the chassis does not have (``count_where``, ``scan``, the two
search routes). Everything else — ``upsert`` merging on the declared
``PRIMARY_KEY``, maintenance, the ``find_by_*`` helpers — is the chassis
method itself.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Final, overload

from lancedb.query import (
    BooleanQuery,
    FullTextOperator,
    FullTextQuery,
    MatchQuery,
)

try:
    from lancedb.query import Occur
except ImportError:  # pragma: no cover
    from lancedb._lancedb import Occur  # type: ignore[attr-defined,no-redef]

from everos.core.utils.datetime import ensure_utc, to_iso_format
from everos.infra.persistence.lancedb._base.indexes import (
    VECTOR_QUERY_NPROBES,
    VECTOR_QUERY_REFINE_FACTOR,
)
from everos.memory.ports.query import (
    All,
    AnyOf,
    ArrayHasAny,
    Comparison,
    Contains,
    Filter,
    In,
    IsNull,
    Scalar,
    all_of,
    eq,
    one_of,
)

_FIELD_NAME: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OPERATORS: Final[dict[str, str]] = {
    "eq": "=",
    "ne": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


def render_predicate(predicate: Filter | None) -> str:
    """Render a neutral predicate as a LanceDB DataFusion expression."""
    if predicate is None:
        return ""
    if isinstance(predicate, Comparison):
        return (
            f"{_field(predicate.field)} {_OPERATORS[predicate.operator]} "
            f"{_literal(predicate.value)}"
        )
    if isinstance(predicate, In):
        values = ", ".join(_literal(value) for value in predicate.values)
        return f"{_field(predicate.field)} IN ({values})"
    if isinstance(predicate, Contains):
        return f"array_has({_field(predicate.field)}, {_literal(predicate.value)})"
    if isinstance(predicate, ArrayHasAny):
        values = ", ".join(_literal(value) for value in predicate.values)
        return f"array_has_any({_field(predicate.field)}, [{values}])"
    if isinstance(predicate, IsNull):
        return f"{_field(predicate.field)} IS NULL"
    if isinstance(predicate, All):
        return _render_group(predicate.children, "AND")
    if isinstance(predicate, AnyOf):
        return _render_group(predicate.children, "OR")
    raise TypeError(f"unsupported predicate: {type(predicate).__name__}")


def _render_group(children: tuple[Filter, ...], operator: str) -> str:
    rendered = [render_predicate(child) for child in children]
    rendered = [item for item in rendered if item]
    if not rendered:
        return ""
    if len(rendered) == 1:
        return rendered[0]
    return "(" + f" {operator} ".join(f"({item})" for item in rendered) + ")"


def _field(value: str) -> str:
    if not _FIELD_NAME.fullmatch(value):
        raise ValueError(f"invalid predicate field: {value!r}")
    return value


def _literal(value: Scalar) -> str:
    if isinstance(value, str):
        return f"'{value.replace(chr(39), chr(39) * 2)}'"
    if isinstance(value, dt.datetime):
        aware = ensure_utc(value)
        assert aware is not None
        return f"TIMESTAMP '{to_iso_format(aware)}'"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return str(value)


def _render_optional(predicate: Filter | None) -> str | None:
    rendered = render_predicate(predicate)
    return rendered or None


def _where(where: Filter | str) -> str:
    """The chassis' own callers pass strings; the contract passes predicates."""
    return where if isinstance(where, str) else render_predicate(where)


def build_or_query(tokens: Sequence[str], column: str) -> FullTextQuery | None:
    """Build LanceDB's OR-mode BM25 query for already-tokenized terms.

    One ``MatchQuery`` with the OR operator holding every distinct token, not
    one clause per token: LanceDB plans every ``BooleanQuery`` clause on its
    own, and each plan prefilters by reading every data file of the table, so
    a six-token query opened each file six times (127 descriptors against 22
    on a soak table; concurrent searches pushed the process to its 8192
    limit). BM25 sums the matched tokens either way, so the score is the
    same. A token the query repeats keeps the weight its repeated clauses
    gave it: clause ``k`` holds the tokens that occur at least ``k`` times, so
    a query without repeats is one clause. Not ``boost``: LanceDB's
    brute-force path (rows not yet in the inverted index) ignores it.
    """
    clean = [token for token in tokens if token]
    if not clean:
        return None
    counts = Counter(clean)  # first-seen order
    clauses = [
        MatchQuery(
            " ".join(token for token, n in counts.items() if n >= k),
            column=column,
            operator=FullTextOperator.OR,
        )
        for k in range(1, max(counts.values()) + 1)
    ]
    if len(clauses) == 1:
        return clauses[0]
    return BooleanQuery([(Occur.SHOULD, clause) for clause in clauses])


class LanceIndexContract[T]:
    """Accept the neutral predicate on the chassis' string-where methods."""

    # ``schema``, ``table_name`` and ``_table()`` come from the chassis base that
    # follows this mixin in the MRO; nothing is declared here so nothing shadows it.

    async def count_where(self, where: Filter | None = None) -> int:
        table = await self._table()
        return await table.count_rows(filter=_render_optional(where))

    async def find_where(
        self, where: Filter | str, *, limit: int = 100, skip_vectors: bool = False
    ) -> list[T]:
        return await super().find_where(  # type: ignore[misc]
            _where(where), limit=limit, skip_vectors=skip_vectors
        )

    async def find_one_where(self, where: Filter | str) -> T | None:
        return await super().find_one_where(_where(where))  # type: ignore[misc]

    async def find_where_paginated(
        self,
        where: Filter | str,
        *,
        sort_by: str,
        descending: bool = True,
        page: int = 1,
        page_size: int = 20,
        max_fetch: int = 20_000,
    ) -> tuple[list[T], int]:
        return await super().find_where_paginated(  # type: ignore[misc]
            _where(where),
            sort_by=sort_by,
            descending=descending,
            page=page,
            page_size=page_size,
            max_fetch=max_fetch,
        )

    async def search(
        self,
        *,
        vector: Sequence[float] | None = None,
        where: Filter | str | None = None,
        limit: int = 10,
        with_vectors: bool = False,
    ) -> list[dict[str, Any]]:
        if vector is not None:
            # Route through dense_search so the metric is pinned to cosine.
            # The chassis search leaves distance_type at the table default
            # (L2), which would not match the Milvus backend's COSINE.
            return await self.dense_search(
                vector, where, limit=limit, with_vectors=with_vectors
            )
        rendered = where if isinstance(where, str) else _render_optional(where)
        return await super().search(  # type: ignore[misc]
            where=rendered, limit=limit, with_vectors=with_vectors
        )

    async def sparse_search(
        self,
        query_terms: Sequence[str],
        where: Filter | str | None,
        *,
        columns: Sequence[str] | None = None,
        limit: int,
        with_vectors: bool = False,
    ) -> list[dict[str, Any]]:
        fields = list(columns or getattr(self.schema, "BM25_FIELDS", ()))
        clean_terms = [term for term in query_terms if term]
        if not clean_terms or not fields:
            return []
        table = await self._table()
        expression = where if isinstance(where, str) else _render_optional(where)

        async def _query_one(field: str) -> list[dict[str, Any]]:
            query = build_or_query(clean_terms, field)
            assert query is not None
            builder = table.query().nearest_to_text(query)
            if expression:
                builder = builder.where(expression)
            return await self._rows(builder.limit(limit), with_vectors=with_vectors)

        per_column = await asyncio.gather(*(_query_one(field) for field in fields))
        best: dict[str, dict[str, Any]] = {}
        for rows in per_column:
            for row in rows:
                rid = row.get("id")
                if not isinstance(rid, str):
                    continue
                score = float(row.get("_score", 0.0))
                prior = best.get(rid)
                if prior is None or score > float(prior.get("_score", 0.0)):
                    shaped = dict(row)
                    shaped["_score"] = score
                    best[rid] = shaped
        return sorted(
            best.values(),
            key=lambda row: float(row.get("_score", 0.0)),
            reverse=True,
        )[:limit]

    async def dense_search(
        self,
        vector: Sequence[float],
        where: Filter | str | None,
        *,
        limit: int,
        with_vectors: bool = False,
    ) -> list[dict[str, Any]]:
        if not vector:
            return []
        table = await self._table()
        builder = (
            table.query()
            .nearest_to(list(vector))
            .column("vector")
            .distance_type("cosine")
            .nprobes(VECTOR_QUERY_NPROBES)
            .refine_factor(VECTOR_QUERY_REFINE_FACTOR)
        )
        expression = where if isinstance(where, str) else _render_optional(where)
        if expression:
            builder = builder.where(expression)
        return await self._rows(builder.limit(limit), with_vectors=with_vectors)

    async def scan(
        self, where: Filter | str | None = None, *, with_vectors: bool = False
    ) -> list[T]:
        """Return all matching records without a hidden row cap; their vector
        fields are ``None`` unless ``with_vectors``."""
        table = await self._table()
        builder = table.query()
        expression = where if isinstance(where, str) else _render_optional(where)
        if expression:
            builder = builder.where(expression)
        rows = await self._rows(builder, with_vectors=with_vectors)
        return [self.schema.model_validate(row) for row in rows]

    async def count_duplicate_keys(self) -> int:
        """Extra rows sharing one declared ``PRIMARY_KEY`` tuple.

        Projects only the key columns before Arrow materialises them, so the
        O(N) scan does not load vectors or full documents (#479).
        """
        key = list(self.schema.PRIMARY_KEY)
        table = await self._table()
        keys = await table.query().select(key).to_arrow()
        return keys.num_rows - keys.group_by(key).aggregate([]).num_rows

    # The daily-log chassis base has these four; the single-file tables do not,
    # and the contract asks every table for them. One predicate-based copy
    # serves all seven (the mixin sits first in the MRO).
    async def find_by_owner_entry(
        self,
        owner_id: str,
        entry_id: str,
        *,
        app_id: str = "default",
        project_id: str = "default",
    ) -> T | None:
        return await self.find_one_where(
            all_of(
                eq("owner_id", owner_id),
                eq("entry_id", entry_id),
                eq("app_id", app_id),
                eq("project_id", project_id),
            )
        )

    @overload
    async def find_by_owner_entries(
        self,
        owner_id: str,
        entry_ids: Sequence[str],
        *,
        app_id: str = "default",
        project_id: str = "default",
        columns: None = None,
        skip_vectors: bool = False,
    ) -> list[T]: ...

    @overload
    async def find_by_owner_entries(
        self,
        owner_id: str,
        entry_ids: Sequence[str],
        *,
        app_id: str = "default",
        project_id: str = "default",
        columns: Sequence[str],
        skip_vectors: bool = False,
    ) -> list[dict[str, Any]]: ...

    async def find_by_owner_entries(
        self,
        owner_id: str,
        entry_ids: Sequence[str],
        *,
        app_id: str = "default",
        project_id: str = "default",
        columns: Sequence[str] | None = None,
        skip_vectors: bool = False,
    ) -> list[T] | list[dict[str, Any]]:
        if not entry_ids:
            return []
        predicate = all_of(
            eq("owner_id", owner_id),
            one_of("entry_id", list(entry_ids)),
            eq("app_id", app_id),
            eq("project_id", project_id),
        )
        if columns is None:
            return await self.find_where(
                predicate, limit=len(entry_ids), skip_vectors=skip_vectors
            )
        # Column projection keeps the vector payload out of the read.
        return await self.project_rows(
            render_predicate(predicate), columns, limit=len(entry_ids)
        )

    async def find_by_session(
        self, owner_id: str, session_id: str, *, limit: int = 100
    ) -> list[T]:
        return await self.find_where(
            all_of(eq("owner_id", owner_id), eq("session_id", session_id)),
            limit=limit,
        )

    async def find_by_parent(
        self, parent_type: str, parent_id: str, *, limit: int = 100
    ) -> list[T]:
        return await self.find_where(
            all_of(eq("parent_type", parent_type), eq("parent_id", parent_id)),
            limit=limit,
        )

    async def update(self, updates: dict[str, Any], *, where: Filter | str) -> None:
        await super().update(updates, where=_where(where))  # type: ignore[misc]

    async def delete(self, predicate: Filter | str) -> None:
        await super().delete(_where(predicate))  # type: ignore[misc]


__all__ = ["LanceIndexContract", "build_or_query", "render_predicate"]
