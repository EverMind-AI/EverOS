"""Deleting one owner's whole directory, and finishing it after a crash."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any

import anyio
import pytest

from everos.core.errors import DeletionIncompleteError, PathTraversalError
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.markdown import (
    MarkdownAgentCaseStore,
    MarkdownAgentSkillStore,
    MarkdownAtomicFactStore,
    MarkdownEpisodeStore,
    MarkdownOwnerDirStore,
    MarkdownProfileStore,
    MarkdownReader,
)
from everos.infra.persistence.markdown import owner_dir as owner_dir_module
from everos.memory.models import AgentCase, AgentSkill, AtomicFact, Episode, Profile
from everos.memory.ports import NO_SOURCE_CHECK, Scope

_TS = 1_747_216_800_000


@pytest.fixture
def root(tmp_path: Path) -> MemoryRoot:
    memory_root = MemoryRoot(tmp_path)
    memory_root.ensure()
    return memory_root


def _user(owner: str = "u1") -> Scope:
    return Scope(app_id="app", project_id="p", owner_id=owner, owner_type="user")


def _episode(text: str, session: str = "s1") -> Episode:
    return Episode(
        owner_id="u1",
        episode=text,
        timestamp=_TS,
        subject="s",
        summary="s",
        session_id=session,
        parent_id="mc_1",
    )


async def _seed_user(root: MemoryRoot, scope: Scope) -> list[str]:
    episodes = MarkdownEpisodeStore(root)
    refs = await episodes.append_many(
        scope, [_episode(f"e{i}") for i in range(3)], only_if=NO_SOURCE_CHECK
    )
    await MarkdownAtomicFactStore(root).append_many(
        scope,
        [
            AtomicFact(
                owner_id=scope.owner_id,
                content="f",
                timestamp=_TS,
                parent_id=refs[0].entry_id,
            )
        ],
        only_if=NO_SOURCE_CHECK,
    )
    await MarkdownProfileStore(root).write(
        scope, Profile(owner_id=scope.owner_id, summary="p", timestamp=_TS)
    )
    return [r.entry_id for r in refs]


async def _leave_two_recovery_folders(
    root: MemoryRoot,
) -> tuple[set[str], Path, Path, int]:
    """Leave one healthy and one unreadable owner-trash copy for the same owner."""
    await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("e0")], only_if=NO_SOURCE_CHECK
    )
    owner_dir = root.users_dir("app", "p") / "u1"
    episode_file = next((owner_dir / "episodes").glob("*.md"))
    old_fact_ids: set[str] = set()

    # A readable inventory is not required for a counter restore. Leave an
    # unreadable historical episode so the first delete keeps its first trash.
    historical = owner_dir / "episodes" / "2020-01-01.md"
    historical.write_text(episode_file.read_text(encoding="utf-8"), encoding="utf-8")
    historical.chmod(0)
    with pytest.raises(PermissionError):
        await MarkdownOwnerDirStore(root).delete(_user())
    first = [folder for folder in root.tmp_dir.glob("delete-*")]
    assert len(first) == 1

    (fact_ref,) = await MarkdownAtomicFactStore(root).append_many(
        _user(),
        [AtomicFact(owner_id="u1", content="f2", timestamp=_TS, parent_id="mc_after")],
        only_if=NO_SOURCE_CHECK,
    )
    old_fact_ids.add(fact_ref.entry_id)
    fact_file = next((owner_dir / ".atomic_facts").glob("*.md"))
    fact_mode = stat.S_IMODE(fact_file.stat().st_mode)
    fact_file.chmod(0)
    with pytest.raises((PermissionError, DeletionIncompleteError)):
        await MarkdownOwnerDirStore(root).delete(_user())
    folders = [folder for folder in root.tmp_dir.glob("delete-*")]
    assert len(folders) == 2
    return old_fact_ids, first[0], next(f for f in folders if f != first[0]), fact_mode


def _order_recovery_folders(
    root: MemoryRoot, success: Path, failure: Path, *, success_first: bool
) -> None:
    staging_success = root.tmp_dir / "recovery-success"
    staging_failure = root.tmp_dir / "recovery-failure"
    success.rename(staging_success)
    failure.rename(staging_failure)
    if success_first:
        staging_success.rename(root.tmp_dir / "delete-000")
        staging_failure.rename(root.tmp_dir / "delete-999")
    else:
        staging_failure.rename(root.tmp_dir / "delete-000")
        staging_success.rename(root.tmp_dir / "delete-999")


async def test_owner_delete_counts_and_keeps_today_counter(root: MemoryRoot) -> None:
    """A12 / R26 / A6: refs per table, count = entries + user.md; today's file
    stays (empty) so the next id continues past the deleted ones."""
    old = await _seed_user(root, _user())
    owners = MarkdownOwnerDirStore(root)

    deletion = await owners.delete(_user())

    assert [r.entry_id for r in deletion.refs["episode"]] == old
    assert len(deletion.refs["atomic_fact"]) == 1
    assert set(deletion.refs) == {"episode", "atomic_fact"}
    assert deletion.count == 3 + 1 + 1
    owner_dir = root.users_dir("app", "p") / "u1"
    assert sorted(p.name for p in owner_dir.rglob("*") if p.is_file()) == [
        path.name for path in sorted(owner_dir.rglob("*.md"))
    ]
    assert not (owner_dir / "user.md").exists()
    for md in owner_dir.rglob("*.md"):
        assert (await MarkdownReader.read(md)).entries == []
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old and new.entry_id.endswith("04")
    assert not list(root.tmp_dir.glob("delete-*"))


async def test_agent_owner_delete_counts_skill_dirs(root: MemoryRoot) -> None:
    agent = Scope(app_id="app", project_id="p", owner_id="a1", owner_type="agent")
    await MarkdownAgentCaseStore(root).append(
        agent,
        AgentCase(
            owner_id="a1",
            task_intent="t",
            approach="a",
            quality_score=0.5,
            timestamp=_TS,
            parent_id="mc_1",
            session_id="s1",
        ),
        only_if=NO_SOURCE_CHECK,
    )
    skills = MarkdownAgentSkillStore(root)
    for name in ("x", "y"):
        await skills.write(agent, AgentSkill(id=name, name=name, content="c"))

    deletion = await MarkdownOwnerDirStore(root).delete(agent)

    assert len(deletion.refs["agent_case"]) == 1
    assert deletion.count == 1 + 2
    assert not (root.agents_dir("app", "p") / "a1" / "skills").exists()


async def test_delete_of_missing_owner_is_empty(root: MemoryRoot) -> None:
    deletion = await MarkdownOwnerDirStore(root).delete(_user("nobody"))
    assert (deletion.count, dict(deletion.refs)) == (0, {})


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
@pytest.mark.parametrize(
    ("folder_name", "kind"),
    [("episodes", "episode"), (".atomic_facts", "atomic_fact")],
    ids=["episode-first", "atomic-fact-after-partial-restore"],
)
async def test_failed_owner_delete_does_not_reuse_entry_ids_before_recovery(
    root: MemoryRoot, folder_name: str, kind: str
) -> None:
    """The next write of the affected kind must not reuse its old IDs."""
    await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    today_file = next((owner_dir / folder_name).glob("*.md"))
    old_ids = {entry.id for entry in (await MarkdownReader.read(today_file)).entries}
    original_mode = stat.S_IMODE(today_file.stat().st_mode)
    today_file.chmod(0)
    try:
        with pytest.raises((PermissionError, DeletionIncompleteError)):
            await MarkdownOwnerDirStore(root).delete(_user())
    finally:
        if today_file.exists():
            today_file.chmod(original_mode)
        else:
            for moved_file in root.tmp_dir.glob(f"delete-*/owner/{folder_name}/*.md"):
                moved_file.chmod(original_mode)

    if kind == "episode":
        episodes = MarkdownEpisodeStore(root)

        async def append_next(text: str) -> Any:
            return await episodes.append_many(
                _user(), [_episode(text)], only_if=NO_SOURCE_CHECK
            )
    else:
        facts = MarkdownAtomicFactStore(root)

        async def append_next(text: str) -> Any:
            return await facts.append_many(
                _user(),
                [
                    AtomicFact(
                        owner_id="u1", content=text, timestamp=_TS, parent_id="mc_after"
                    )
                ],
                only_if=NO_SOURCE_CHECK,
            )

    try:
        (new,) = await append_next("after")
    except DeletionIncompleteError:
        # The partially restored episode file makes the live owner directory
        # unsafe to delete; recovery must be completed by sweep first.
        assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
        (new,) = await append_next("after")

    assert new.entry_id not in old_ids
    assert owner_dir.is_dir()
    assert not list(root.tmp_dir.glob("delete-*"))
    assert await MarkdownOwnerDirStore(root).sweep_trash() == 0
    (again,) = await append_next("again")
    assert again.entry_id not in {*old_ids, new.entry_id}


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_failed_rollback_blocks_id_reuse_before_sweep(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rollback rename failure must block the next write until recovery."""
    old = await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    today_file = next((owner_dir / "episodes").glob("*.md"))
    original_mode = stat.S_IMODE(today_file.stat().st_mode)
    today_file.chmod(0)

    real_rename = anyio.Path.rename

    async def deny_rollback(self: anyio.Path, target: object) -> None:
        if ".tmp" in Path(str(self)).parts and Path(target) == owner_dir:
            raise PermissionError(13, "Permission denied", str(self))
        await real_rename(self, target)  # type: ignore[arg-type]

    monkeypatch.setattr(owner_dir_module.anyio.Path, "rename", deny_rollback)
    try:
        with pytest.raises(DeletionIncompleteError):
            await MarkdownOwnerDirStore(root).delete(_user())
    finally:
        for moved_file in root.tmp_dir.glob("delete-*/owner/episodes/*.md"):
            moved_file.chmod(original_mode)

    assert owner_dir.exists() is False
    episodes = MarkdownEpisodeStore(root)
    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await episodes.append_many(
            _user(), [_episode("before sweep")], only_if=NO_SOURCE_CHECK
        )

    assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
    (new,) = await episodes.append_many(
        _user(), [_episode("after sweep")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old


async def test_failed_rollback_preserves_intervening_external_write(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rollback may not delete a Markdown file created while the owner was absent."""
    await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    real_read = owner_dir_module.MarkdownReader.read

    async def read_then_external_write(path: Path, *args: Any, **kwargs: Any) -> Any:
        if ".tmp" in Path(path).parts and "owner" in Path(path).parts:
            owner_dir.mkdir(parents=True, exist_ok=True)
            (owner_dir / "manual.md").write_text("manual edit", encoding="utf-8")
            raise PermissionError(13, "Permission denied", str(path))
        return await real_read(path, *args, **kwargs)

    monkeypatch.setattr(
        owner_dir_module.MarkdownReader,
        "read",
        staticmethod(read_then_external_write),
    )
    with pytest.raises(DeletionIncompleteError):
        await MarkdownOwnerDirStore(root).delete(_user())

    assert (owner_dir / "manual.md").read_text(encoding="utf-8") == "manual edit"
    assert list(root.tmp_dir.glob("delete-*"))


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_secure_dir_failure_after_rename_does_not_reuse_ids(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure before counter restoration is still inside rollback protection."""
    old = await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    real_secure = owner_dir_module.secure_dir

    def deny_moved_owner(path: Path) -> None:
        if Path(path).name == "owner" and ".tmp" in Path(path).parts:
            raise PermissionError(13, "Permission denied", str(path))
        real_secure(path)

    monkeypatch.setattr(owner_dir_module, "secure_dir", deny_moved_owner)
    with pytest.raises(PermissionError):
        await MarkdownOwnerDirStore(root).delete(_user())

    assert owner_dir.is_dir()
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after secure_dir")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old


async def test_rollback_preserves_counter_file_edited_before_snapshot(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit immediately after our counter write must survive a later failure."""
    await _seed_user(root, _user())
    edited: list[Path] = []
    real_write = owner_dir_module.MarkdownWriter.write_markdown

    async def write_then_edit(
        self: owner_dir_module.MarkdownWriter,
        path: Path,
        *,
        frontmatter: Any = None,
        body: str = "",
    ) -> Path:
        replaced = await real_write(self, path, frontmatter=frontmatter, body=body)
        if ".tmp" not in Path(path).parts and Path(path).parent.name == "episodes":
            anyio_path = anyio.Path(path)
            await anyio_path.write_text(
                await anyio_path.read_text(encoding="utf-8") + "\nexternal edit\n",
                encoding="utf-8",
            )
            edited.append(Path(path))
        return replaced

    real_read = owner_dir_module.MarkdownReader.read

    async def fail_atomic_counter_read(path: Path, *args: Any, **kwargs: Any) -> Any:
        if ".tmp" in Path(path).parts and Path(path).parent.name == ".atomic_facts":
            raise PermissionError(13, "Permission denied", str(path))
        return await real_read(path, *args, **kwargs)

    monkeypatch.setattr(
        owner_dir_module.MarkdownWriter, "write_markdown", write_then_edit
    )
    monkeypatch.setattr(
        owner_dir_module.MarkdownReader,
        "read",
        staticmethod(fail_atomic_counter_read),
    )
    with pytest.raises((PermissionError, DeletionIncompleteError)):
        await MarkdownOwnerDirStore(root).delete(_user())

    assert edited and edited[0].exists()
    assert "external edit" in edited[0].read_text(encoding="utf-8")


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_earlier_delete_completion_does_not_clear_later_recovery(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completing an earlier delete outside the lock must not unblock a later one."""
    old = await _seed_user(root, _user())
    owners = MarkdownOwnerDirStore(root)
    owner_dir = root.users_dir("app", "p") / "u1"
    first_paused = asyncio.Event()
    release_first = asyncio.Event()
    real_empty = MarkdownOwnerDirStore._empty
    first = True

    async def paused_empty(self: MarkdownOwnerDirStore, scope: Any, moved: Any) -> Any:
        nonlocal first
        if first:
            first = False
            first_paused.set()
            await release_first.wait()
        return await real_empty(self, scope, moved)

    async def deny_rollback(self: anyio.Path, target: object) -> None:
        if ".tmp" in Path(str(self)).parts and Path(target) == owner_dir:
            raise PermissionError(13, "Permission denied", str(self))
        await real_rename(self, target)  # type: ignore[arg-type]

    monkeypatch.setattr(MarkdownOwnerDirStore, "_empty", paused_empty)
    first_task = asyncio.create_task(owners.delete(_user()))
    await first_paused.wait()

    live_episode = next((owner_dir / "episodes").glob("*.md"))
    original_mode = stat.S_IMODE(live_episode.stat().st_mode)
    live_episode.chmod(0)
    real_rename = anyio.Path.rename
    monkeypatch.setattr(owner_dir_module.anyio.Path, "rename", deny_rollback)
    with pytest.raises(DeletionIncompleteError):
        await owners.delete(_user())
    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await MarkdownEpisodeStore(root).append_many(
            _user(), [_episode("blocked")], only_if=NO_SOURCE_CHECK
        )

    release_first.set()
    await first_task
    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await MarkdownEpisodeStore(root).append_many(
            _user(), [_episode("still blocked")], only_if=NO_SOURCE_CHECK
        )

    for moved_file in root.tmp_dir.glob("delete-*/owner/episodes/*.md"):
        moved_file.chmod(original_mode)
    assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after sweep")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_cancelled_owner_delete_rolls_back_before_propagating(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancellation during counter restore still restores the original IDs."""
    old = await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    real_read = owner_dir_module.MarkdownReader.read
    scope = anyio.CancelScope()

    async def read_then_cancel(path: Path, *args: Any, **kwargs: Any) -> Any:
        result = await real_read(path, *args, **kwargs)
        if ".tmp" in Path(path).parts and "owner" in Path(path).parts:
            scope.cancel()
            await anyio.lowlevel.checkpoint()
        return result

    monkeypatch.setattr(
        owner_dir_module.MarkdownReader,
        "read",
        staticmethod(read_then_cancel),
    )
    with scope:
        await MarkdownOwnerDirStore(root).delete(_user())

    assert scope.cancelled_caught
    assert owner_dir.is_dir()
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after cancel")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
@pytest.mark.parametrize("operation", ["delete", "sweep"])
@pytest.mark.parametrize(
    "success_first", [True, False], ids=["success-first", "failure-first"]
)
async def test_failed_retry_keeps_owner_pending_until_all_counters_restore(
    root: MemoryRoot, operation: str, success_first: bool
) -> None:
    """One restored trash folder must not clear another folder's pending flag."""
    old_fact_ids, success, failure, fact_mode = await _leave_two_recovery_folders(root)
    _order_recovery_folders(root, success, failure, success_first=success_first)
    owners = MarkdownOwnerDirStore(root)

    if operation == "delete":
        with pytest.raises((PermissionError, DeletionIncompleteError)):
            await owners.delete(_user())
    else:
        with pytest.raises(PermissionError):
            await owners.sweep_trash()

    facts = MarkdownAtomicFactStore(root)

    async def append_fact() -> Any:
        return await facts.append_many(
            _user(),
            [
                AtomicFact(
                    owner_id="u1",
                    content="blocked",
                    timestamp=_TS,
                    parent_id="mc_after",
                )
            ],
            only_if=NO_SOURCE_CHECK,
        )

    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await append_fact()

    for path in root.tmp_dir.glob("delete-*/owner/.atomic_facts/*.md"):
        path.chmod(fact_mode)
    for path in root.tmp_dir.glob("delete-*/owner/episodes/*.md"):
        path.chmod(0o600)
    assert await owners.sweep_trash() >= 1
    (new,) = await append_fact()
    assert new.entry_id not in old_fact_ids


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_successful_delete_retry_clears_pending_after_all_restores(
    root: MemoryRoot,
) -> None:
    old_fact_ids, _, _, fact_mode = await _leave_two_recovery_folders(root)
    facts = MarkdownAtomicFactStore(root)

    async def append_fact() -> Any:
        return await facts.append_many(
            _user(),
            [
                AtomicFact(
                    owner_id="u1",
                    content="blocked",
                    timestamp=_TS,
                    parent_id="mc_after",
                )
            ],
            only_if=NO_SOURCE_CHECK,
        )

    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await append_fact()
    for path in root.tmp_dir.glob("delete-*/owner/.atomic_facts/*.md"):
        path.chmod(fact_mode)
    for path in root.tmp_dir.glob("delete-*/owner/episodes/*.md"):
        path.chmod(0o600)

    await MarkdownOwnerDirStore(root).delete(_user())

    assert not list(root.tmp_dir.glob("delete-*"))
    (new,) = await append_fact()
    assert new.entry_id not in old_fact_ids


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_unreadable_manifest_retry_keeps_unrestored_folder_pending(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry that cannot identify every unrecovered trash folder stays blocked."""
    old_fact_ids, healthy, unrecovered, fact_mode = await _leave_two_recovery_folders(
        root
    )
    facts = MarkdownAtomicFactStore(root)

    async def append_fact() -> Any:
        return await facts.append_many(
            _user(),
            [
                AtomicFact(
                    owner_id="u1",
                    content="blocked",
                    timestamp=_TS,
                    parent_id="mc_after",
                )
            ],
            only_if=NO_SOURCE_CHECK,
        )

    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await append_fact()

    # Let the healthy folder finish, and let the retry move the partly
    # re-created live owner. The unrecovered folder's manifest is unreadable,
    # so the retry cannot attribute its counter to this owner.
    for path in healthy.glob("owner/episodes/*.md"):
        path.chmod(0o600)
    manifest = unrecovered / "scope.json"
    real_read_text = Path.read_text

    def deny_manifest(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == manifest:
            raise PermissionError(13, "Permission denied", self)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_manifest)

    await MarkdownOwnerDirStore(root).delete(_user())

    assert (unrecovered / "owner").is_dir()
    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await append_fact()

    # Once the private inputs are readable again the same trash folder can
    # restore its counter and release the owner.
    monkeypatch.setattr(Path, "read_text", real_read_text)
    for path in unrecovered.glob("owner/.atomic_facts/*.md"):
        path.chmod(fact_mode)
    assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
    (new,) = await append_fact()
    assert new.entry_id not in old_fact_ids


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_cancellation_after_partial_restore_keeps_pending(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel after the episode counter is restored, when rollback cannot run."""
    await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    fact_file = next((owner_dir / ".atomic_facts").glob("*.md"))
    old_fact_ids = {
        entry.id for entry in (await MarkdownReader.read(fact_file)).entries
    }
    second_read = asyncio.Event()
    release = asyncio.Event()
    reads = 0
    real_read = owner_dir_module.MarkdownReader.read

    async def pause_on_second_read(path: Path, *args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        result = await real_read(path, *args, **kwargs)
        if ".tmp" in Path(path).parts and "owner" in Path(path).parts:
            reads += 1
            if reads == 2:
                second_read.set()
                await release.wait()
        return result

    monkeypatch.setattr(
        owner_dir_module.MarkdownReader,
        "read",
        staticmethod(pause_on_second_read),
    )
    task = asyncio.create_task(MarkdownOwnerDirStore(root).delete(_user()))
    await second_read.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelled()
    assert owner_dir.is_dir()

    facts = MarkdownAtomicFactStore(root)

    async def append_fact() -> Any:
        return await facts.append_many(
            _user(),
            [
                AtomicFact(
                    owner_id="u1",
                    content="blocked",
                    timestamp=_TS,
                    parent_id="mc_after",
                )
            ],
            only_if=NO_SOURCE_CHECK,
        )

    with pytest.raises(DeletionIncompleteError, match="recovery is pending"):
        await append_fact()
    assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
    (new,) = await append_fact()
    assert new.entry_id not in old_fact_ids


async def test_sweep_finishes_a_deletion_cut_after_the_rename(root: MemoryRoot) -> None:
    """R31: the process died right after moving the directory to the trash --
    the restart puts today's counter back and removes the trash."""
    old = await _seed_user(root, _user())
    owner_dir = root.users_dir("app", "p") / "u1"
    trash = root.tmp_dir / "delete-crashed"
    trash.mkdir(parents=True)
    (trash / "scope.json").write_text(
        json.dumps(
            {"app_id": "app", "project_id": "p", "owner_type": "user", "owner_id": "u1"}
        )
    )
    owner_dir.rename(trash / "owner")
    (root.tmp_dir / "delete-before-manifest").mkdir()  # died even earlier

    assert await MarkdownOwnerDirStore(root).sweep_trash() == 2

    assert not list(root.tmp_dir.glob("delete-*"))
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old


def _rmtree_fails(monkeypatch: pytest.MonkeyPatch, times: int) -> None:
    """The filesystem refuses the trash removal ``times`` times (EACCES)."""
    real = shutil.rmtree
    left = [times]

    def rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        if left[0]:
            left[0] -= 1
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        real(path, *args, **kwargs)

    monkeypatch.setattr(owner_dir_module.shutil, "rmtree", rmtree)


async def test_resend_finishes_a_deletion_that_failed_after_the_rename(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A20: the directory went to the trash, then removing the trash failed
    (500); the same request again reports what was moved and empties it."""
    old = await _seed_user(root, _user())
    owners = MarkdownOwnerDirStore(root)
    _rmtree_fails(monkeypatch, times=1)
    with pytest.raises(PermissionError):
        await owners.delete(_user())

    deletion = await owners.delete(_user())

    assert [r.entry_id for r in deletion.refs["episode"]] == old
    assert deletion.count == 3 + 1 + 1
    assert not list(root.tmp_dir.glob("delete-*"))
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old


async def test_sweep_that_cannot_remove_a_trash_folder_still_starts(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trash folder the filesystem will not remove does not stop the
    start-up: the counter is back, the folder waits for the next sweep."""
    old = await _seed_user(root, _user())
    trash = root.tmp_dir / "delete-stuck"
    trash.mkdir(parents=True)
    (trash / "scope.json").write_text(
        json.dumps(
            {"app_id": "app", "project_id": "p", "owner_type": "user", "owner_id": "u1"}
        )
    )
    (root.users_dir("app", "p") / "u1").rename(trash / "owner")
    _rmtree_fails(monkeypatch, times=1)

    assert await MarkdownOwnerDirStore(root).sweep_trash() == 0

    assert trash.is_dir()
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old
    assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
    assert not trash.exists()


@pytest.mark.parametrize("owner", ["a∕b", "a%2Fb"])
async def test_owner_ids_with_lookalike_separators_stay_literal(
    root: MemoryRoot, owner: str
) -> None:
    """RF4: a Unicode slash or a percent-encoded one is part of a name."""
    await _seed_user(root, _user(owner))
    await _seed_user(root, _user("a"))

    deletion = await MarkdownOwnerDirStore(root).delete(_user(owner))

    assert deletion.count == 5
    assert (root.users_dir("app", "p") / "a" / "user.md").exists()


@pytest.mark.parametrize(
    "owner",
    ["..", "a/../b", ".", "", "../users", *(["a\\b"] if os.sep == "\\" else [])],
)
async def test_owner_delete_rejects_escape(root: MemoryRoot, owner: str) -> None:
    """C7: the second line behind the route's id validation."""
    with pytest.raises(PathTraversalError):
        await MarkdownOwnerDirStore(root).delete(_user(owner))


async def test_owners_with_session(root: MemoryRoot) -> None:
    episodes = MarkdownEpisodeStore(root)
    await episodes.append_many(
        _user("u1"), [_episode("x", "s1")], only_if=NO_SOURCE_CHECK
    )
    await episodes.append_many(
        _user("u2"), [_episode("x", "s10")], only_if=NO_SOURCE_CHECK
    )
    agent = Scope(app_id="app", project_id="p", owner_id="a1", owner_type="agent")
    await MarkdownAgentCaseStore(root).append(
        agent,
        AgentCase(
            owner_id="a1",
            task_intent="t",
            approach="a",
            quality_score=0.5,
            timestamp=_TS,
            parent_id="mc_1",
            session_id="s1",
        ),
        only_if=NO_SOURCE_CHECK,
    )

    found = await MarkdownOwnerDirStore(root).owners_with_session("app", "p", "s1")

    # u2 only mentions s10: the slow path may over-include (its caller
    # matches exactly), so u2 is allowed but u1 and a1 are required.
    assert {(s.owner_type, s.owner_id) for s in found} >= {
        ("user", "u1"),
        ("agent", "a1"),
    }


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
async def test_delete_trash_is_private(root: MemoryRoot) -> None:
    owner_dir = root.users_dir("app", "p") / "u1"
    owner_dir.mkdir(parents=True)
    (owner_dir / "user.md").write_text("secret", encoding="utf-8")
    trash = root.tmp_dir / "delete-private"
    store = MarkdownOwnerDirStore(root)

    await store._move(_user(), owner_dir, trash)

    assert stat.S_IMODE(trash.stat().st_mode) == 0o700
    assert stat.S_IMODE((trash / "scope.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((trash / "owner").stat().st_mode) == 0o700


def _moved_owner_trash(root: MemoryRoot, manifest: str | None) -> tuple[Path, Path]:
    owner_dir = root.users_dir("app", "p") / "u1"
    trash = root.tmp_dir / "delete-test"
    trash.mkdir(parents=True)
    if manifest is not None:
        (trash / "scope.json").write_text(manifest, encoding="utf-8")
    owner_dir.rename(trash / "owner")
    return trash, owner_dir


async def test_sweep_preserves_moved_owner_on_corrupt_manifest(
    root: MemoryRoot,
) -> None:
    old = await _seed_user(root, _user())
    trash, _ = _moved_owner_trash(root, "{")

    with pytest.raises(DeletionIncompleteError, match="unreadable"):
        await MarkdownOwnerDirStore(root).sweep_trash()

    assert trash.is_dir()
    assert (trash / "owner").is_dir()
    assert not (root.users_dir("app", "p") / "u1").exists()

    # Operator repairs the manifest: the counters can still be restored.
    (trash / "scope.json").write_text(
        json.dumps(
            {"app_id": "app", "project_id": "p", "owner_type": "user", "owner_id": "u1"}
        ),
        encoding="utf-8",
    )
    assert await MarkdownOwnerDirStore(root).sweep_trash() == 1
    (new,) = await MarkdownEpisodeStore(root).append_many(
        _user(), [_episode("after")], only_if=NO_SOURCE_CHECK
    )
    assert new.entry_id not in old
    assert new.entry_id.endswith("04")


async def test_sweep_preserves_moved_owner_on_unreadable_manifest(
    root: MemoryRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed_user(root, _user())
    trash, _ = _moved_owner_trash(
        root,
        json.dumps(
            {"app_id": "app", "project_id": "p", "owner_type": "user", "owner_id": "u1"}
        ),
    )
    real_read_text = Path.read_text

    def deny(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == trash / "scope.json":
            raise PermissionError(13, "Permission denied", self)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny)

    with pytest.raises(DeletionIncompleteError, match="unreadable"):
        await MarkdownOwnerDirStore(root).sweep_trash()

    assert trash.is_dir()
    assert (trash / "owner").is_dir()


async def test_sweep_preserves_moved_owner_on_missing_manifest(
    root: MemoryRoot,
) -> None:
    await _seed_user(root, _user())
    trash, _ = _moved_owner_trash(root, None)

    with pytest.raises(DeletionIncompleteError, match=r"no scope\.json"):
        await MarkdownOwnerDirStore(root).sweep_trash()

    assert trash.is_dir()
    assert (trash / "owner").is_dir()


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_sweep_aborts_when_trash_root_is_unreadable(
    root: MemoryRoot,
) -> None:
    await _seed_user(root, _user())
    trash, _ = _moved_owner_trash(
        root,
        json.dumps(
            {"app_id": "app", "project_id": "p", "owner_type": "user", "owner_id": "u1"}
        ),
    )
    root.tmp_dir.chmod(0o300)
    try:
        with pytest.raises(DeletionIncompleteError, match="trash directory"):
            await MarkdownOwnerDirStore(root).sweep_trash()
    finally:
        root.tmp_dir.chmod(0o700)

    assert trash.is_dir()
    assert (trash / "owner").is_dir()


async def test_sweep_preserves_trash_when_owner_is_not_a_directory(
    root: MemoryRoot,
) -> None:
    await _seed_user(root, _user())
    trash = root.tmp_dir / "delete-owner-file"
    trash.mkdir(parents=True)
    (trash / "owner").write_text("not a directory", encoding="utf-8")

    with pytest.raises(DeletionIncompleteError, match="unexpected owner path"):
        await MarkdownOwnerDirStore(root).sweep_trash()

    assert trash.is_dir()
    assert (trash / "owner").is_file()
