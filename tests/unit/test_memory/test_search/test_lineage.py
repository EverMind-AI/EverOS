"""Unit tests for :func:`skill_lineage_filter`.

Pins the contract agent-skill filters rely on: an unfiltered request skips
the case lookup and keeps the owner scope; a filtered one narrows skills to
those whose ``source_case_ids`` names a matching case's entry id; no
matching case yields ``None``; and a filter matching more cases than the
bound is invalid input rather than a truncated answer.
"""

from __future__ import annotations

from typing import Any

import pytest

from everos.memory.ports import Filter, PageResult, all_of, any_of
from everos.memory.ports import contains as contains_
from everos.memory.search import (
    FilterError,
    FilterNode,
    compile_filters,
    skill_lineage_filter,
)
from everos.memory.search.lineage import MAX_LINEAGE_CASES


class _Cases:
    """An ``AgentCaseIndex`` whose ``entry_ids_where`` answers prepared ids."""

    def __init__(self, entry_ids: list[str], *, total: int | None = None) -> None:
        self._ids = entry_ids
        self._total = len(entry_ids) if total is None else total
        self.calls: list[tuple[Filter, int]] = []

    async def entry_ids_where(self, where: Filter, *, limit: int) -> PageResult[str]:
        self.calls.append((where, limit))
        if self._total > limit:
            return PageResult(items=[], total=self._total)
        return PageResult(items=self._ids[:limit], total=self._total)


_SCOPE = compile_filters(None, owner_id="agent_1", owner_type="agent")


def _node(raw: dict[str, Any]) -> FilterNode:
    return FilterNode.model_validate(raw)


def _case_where(raw: dict[str, Any]) -> Filter:
    return compile_filters(_node(raw), owner_id="agent_1", owner_type="agent")


async def test_no_filter_keeps_the_scope_without_a_case_lookup() -> None:
    cases = _Cases(["ac_1"])
    for filters in (None, _node({}), _node({"AND": []})):
        got = await skill_lineage_filter(
            cases,  # type: ignore[arg-type]
            filters,
            case_where=_SCOPE,
            scope_where=_SCOPE,
        )
        assert got == _SCOPE
    assert cases.calls == []


async def test_filter_narrows_skills_to_matching_cases_entry_ids() -> None:
    cases = _Cases(["ac_2", "ac_1", "ac_2"])
    case_where = _case_where({"session_id": "s1"})
    got = await skill_lineage_filter(
        cases,  # type: ignore[arg-type]
        _node({"session_id": "s1"}),
        case_where=case_where,
        scope_where=_SCOPE,
    )
    assert got == all_of(
        _SCOPE,
        any_of(
            contains_("source_case_ids", "ac_1"),
            contains_("source_case_ids", "ac_2"),
        ),
    )
    assert cases.calls == [(case_where, MAX_LINEAGE_CASES)]


async def test_no_matching_case_means_no_skill() -> None:
    got = await skill_lineage_filter(
        _Cases([]),  # type: ignore[arg-type]
        _node({"session_id": "s1"}),
        case_where=_case_where({"session_id": "s1"}),
        scope_where=_SCOPE,
    )
    assert got is None


async def test_more_cases_than_the_bound_is_invalid_input() -> None:
    cases = _Cases(["ac_1", "ac_2"], total=3)
    with pytest.raises(FilterError, match="more than 2 agent cases"):
        await skill_lineage_filter(
            cases,  # type: ignore[arg-type]
            _node({"timestamp": {"gte": 1}}),
            case_where=_case_where({"timestamp": {"gte": 1}}),
            scope_where=_SCOPE,
            limit=2,
        )
    assert cases.calls[0][1] == 2


async def test_exactly_the_bound_is_accepted() -> None:
    cases = _Cases(["ac_1", "ac_2"])
    got = await skill_lineage_filter(
        cases,  # type: ignore[arg-type]
        _node({"parent_type": "memcell"}),
        case_where=_case_where({"parent_type": "memcell"}),
        scope_where=_SCOPE,
        limit=2,
    )
    assert got is not None
