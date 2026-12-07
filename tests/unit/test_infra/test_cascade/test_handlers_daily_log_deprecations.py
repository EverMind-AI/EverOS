"""``deprecated_entries`` must land on every row it names, or say that it didn't.

Scope: the frontmatter → ``deprecated_by`` propagation on the shared daily-log
chassis, which writes through the index repository's 15 s budget. Recall
filtering, the md writer and the rebuild path are covered elsewhere.

One commit per survivor rather than one per row: the budget counts the wait for
the write lock as well as the write, so a fan-out of a few thousand single-row
updates queues past it and times out in the tail. That used to be caught per row
and logged at warning, so the md file said a fact was superseded while the index
still called it live and recall kept returning it. Measured on a real 2,681-key
day file: 422 rows landed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from everos.core.errors import VectorStoreBusyError
from everos.infra.cascade._projections.atomic_fact import AtomicFactHandler
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.index import All, Comparison, In, one_of
from tests.fakes import handler_deps, index_repositories

OWNER = "u_test"
APP = "default_app"
PROJECT = "default_project"


class _StubTokenizer:
    """Never reached by propagation; :class:`HandlerDeps` just requires one."""

    def tokenize(self, text: str) -> list[str]:
        return [tok for tok in text.split() if tok]

    def tokenize_batch(self, texts):  # type: ignore[no-untyped-def]
        return [self.tokenize(t) for t in texts]


class _RecordingRepo:
    """The atomic_fact table: records every commit, fails the rows it is told to."""

    def __init__(self, *, fail_survivors: tuple[str, ...] = ()) -> None:
        self.commits: list[tuple[str, list[str], dict[str, str]]] = []
        self._fail_survivors = set(fail_survivors)

    async def update(self, values: dict[str, Any], *, where: Any) -> None:
        survivor = str(values["deprecated_by"])
        ids, scope = _split(where)
        if survivor in self._fail_survivors:
            raise VectorStoreBusyError("the write lock budget ran out")
        self.commits.append((survivor, ids, scope))

    def marked(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for survivor, ids, _scope in self.commits:
            out.setdefault(survivor, set()).update(ids)
        return out

    @property
    def commits_per_survivor(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for survivor, _ids, _scope in self.commits:
            counts[survivor] = counts.get(survivor, 0) + 1
        return counts


def _split(where: Any) -> tuple[list[str], dict[str, str]]:
    """Pull the id list and the (owner, app, project) fence out of one predicate."""
    ids: list[str] = []
    scope: dict[str, str] = {}
    assert isinstance(where, All), where
    for node in where.children:
        if isinstance(node, In):
            assert node.field == "entry_id", node
            ids.extend(str(value) for value in node.values)
        elif isinstance(node, Comparison):
            assert node.operator == "eq", node
            scope[node.field] = str(node.value)
    return ids, scope


@pytest.fixture
def memory_root(tmp_path: Path) -> MemoryRoot:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    return mr


def _build_handler(memory_root: MemoryRoot, repo: _RecordingRepo) -> AtomicFactHandler:
    return AtomicFactHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            index=index_repositories(atomic_fact=repo),
        )
    )


async def _propagate(handler: AtomicFactHandler, dropped: dict[str, str]) -> None:
    await handler._propagate_deprecations(
        {"deprecated_entries": dropped}, OWNER, APP, PROJECT
    )


async def test_a_survivor_is_marked_in_one_commit(
    memory_root: MemoryRoot,
) -> None:
    """Two keys replaced by one fact are one commit, not two writes of one value."""
    repo = _RecordingRepo()
    handler = _build_handler(memory_root, repo)
    await _propagate(handler, {"af_1": "af_A", "af_2": "af_A", "af_3": "af_B"})

    assert repo.marked() == {"af_A": {"af_1", "af_2"}, "af_B": {"af_3"}}
    assert len(repo.commits) == 2


async def test_a_map_bigger_than_the_chunk_splits_across_commits(
    memory_root: MemoryRoot,
) -> None:
    chunk = AtomicFactHandler._MARK_CHUNK
    repo = _RecordingRepo()
    handler = _build_handler(memory_root, repo)
    dropped = {f"af_{i}": "af_A" for i in range(chunk + 5)}
    await _propagate(handler, dropped)

    assert sorted(len(ids) for _s, ids, _scope in repo.commits) == [5, chunk]
    assert repo.commits_per_survivor == {"af_A": 2}
    assert {id_ for _s, ids, _scope in repo.commits for id_ in ids} == set(dropped)


async def test_an_id_list_still_carries_the_space_fence(
    memory_root: MemoryRoot,
) -> None:
    """Batching must not widen the update: ids never reach another space's rows."""
    repo = _RecordingRepo()
    handler = _build_handler(memory_root, repo)
    await _propagate(handler, {"af_1": "af_A", "af_2": "af_B"})

    assert [scope for _s, _ids, scope in repo.commits] == [
        {"owner_id": OWNER, "app_id": APP, "project_id": PROJECT},
        {"owner_id": OWNER, "app_id": APP, "project_id": PROJECT},
    ]


async def test_a_failed_group_surfaces_instead_of_drifting_silently(
    memory_root: MemoryRoot,
) -> None:
    """A timed-out batch must reach the worker, not stop at a per-row warning.

    ``VectorStoreBusyError`` is the branch the worker retries as transient;
    swallowing it here is what turned a busy table into permanent drift.
    """
    repo = _RecordingRepo(fail_survivors=("af_B",))
    handler = _build_handler(memory_root, repo)

    with pytest.raises(VectorStoreBusyError):
        await _propagate(handler, {"af_1": "af_A", "af_3": "af_B"})


async def test_an_empty_map_writes_nothing(memory_root: MemoryRoot) -> None:
    repo = _RecordingRepo()
    handler = _build_handler(memory_root, repo)

    await _propagate(handler, {})

    assert repo.commits == []


def test_one_of_rejects_an_empty_id_list() -> None:
    """Guards what :func:`_split` assumes: a batch always names at least one row."""
    with pytest.raises(ValueError):
        one_of("entry_id", [])
