"""Resolve agent-skill filters through the cases each skill was learned from.

A skill is clustered from cases across sessions, so ``agent_skill`` has none
of the public filter columns (``session_id`` / ``parent_type`` /
``parent_id`` / ``timestamp``). A filter on skills therefore means "skills
learned from a case that matches it": the filter runs on ``agent_case``,
and a skill matches when its ``source_case_ids`` names one of those cases.
``source_case_ids`` holds case *entry ids*, never index row ids.

Contract:

- A request whose filters name no field gets the plain owner scope, with no
  case lookup, so unfiltered reads are unchanged.
- No matching case means no matching skill: the caller returns an empty
  result instead of querying ``agent_skill``.
- The case lookup is bounded by :data:`MAX_LINEAGE_CASES`. A filter that
  matches more cases is invalid input, not a truncated answer.
- ``sender_id`` never gets here: ``agent_case`` has no ``sender_ids``
  column, and callers reject it through
  :func:`everos.memory.search.filters.require_filterable` first.
"""

from __future__ import annotations

from typing import Final

from everos.core.errors import FilterError
from everos.memory.ports import (
    AgentCaseIndex,
    Filter,
    all_of,
    array_has_any,
)

from .dto import FilterNode
from .filters import filter_fields

MAX_LINEAGE_CASES: Final = 10_000
"""Most agent cases a skill filter may resolve to.

The skill predicate intersects ``source_case_ids`` with every matching case
id in one condition, so this is no longer a backend condition-count limit.
It bounds the work of reading the matching case ids and carrying them into
the skill query; a filter that matches more cases is invalid input rather
than a truncated answer.
"""


async def skill_lineage_filter(
    cases: AgentCaseIndex,
    filters: FilterNode | None,
    *,
    case_where: Filter,
    scope_where: Filter,
    limit: int = MAX_LINEAGE_CASES,
) -> Filter | None:
    """The ``agent_skill`` filter equivalent to ``filters``.

    Args:
        cases: The agent-case index the lineage is read from.
        filters: The request's filter DSL.
        case_where: ``filters`` compiled for ``agent_case``, owner scope
            included.
        scope_where: The owner scope alone, compiled the same way.
        limit: Most cases the filter may match.

    Returns:
        ``scope_where`` when ``filters`` names no field; the scope narrowed
        to skills learned from a matching case otherwise; ``None`` when no
        case matches, meaning no skill does either.

    Raises:
        FilterError: ``filters`` matches more than ``limit`` cases.
    """
    if not filter_fields(filters):
        return scope_where
    matched = await cases.entry_ids_where(case_where, limit=limit)
    if matched.total > limit:
        raise FilterError(
            f"the filter matches more than {limit} agent cases; "
            "narrow it to filter agent skills"
        )
    entry_ids = sorted(set(matched.items))
    if not entry_ids:
        return None
    return all_of(scope_where, array_has_any("source_case_ids", entry_ids))


__all__ = ["MAX_LINEAGE_CASES", "skill_lineage_filter"]
