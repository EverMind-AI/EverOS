"""Deleting one memory owner's whole directory.

The directory is moved, in one rename under the owner's lock, into a
per-deletion trash folder ``<root>/.tmp/delete-<random>/`` next to a
``scope.json`` naming the owner. Still under the lock, today's daily-log
files are put back empty, carrying their id counters: entries are only ever
appended to today's file, and the next one must not reuse a deleted id.
Then the lock is released, the trash is read (what was removed) and removed.

A crash can stop this between any two steps. :meth:`sweep_trash` (run at
startup, before anything writes) finishes every trash folder it finds: puts
today's counters back where they are missing and removes the folder.
"""

from __future__ import annotations

__all__ = ["MarkdownOwnerDirStore"]

import json
import shutil
import stat
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import anyio

from everos.core.errors import DeletionIncompleteError, PathTraversalError
from everos.core.failpoints import afailpoint
from everos.core.locks import LOCKS
from everos.core.observability.logging import get_logger
from everos.core.utils.datetime import today_with_timezone
from everos.infra.persistence.memory_root import MemoryRoot
from everos.memory.ports import MemoryRef, OwnerDirDeletion, Scope

from ._base import Entry, EntryId, MarkdownReader, MarkdownWriter
from ._base.permissions import secure_dir, secure_file
from ._mds import AgentSkillFrontmatter, UserProfileFrontmatter
from ._writers import (
    AgentCaseWriter,
    AtomicFactWriter,
    BaseDailyWriter,
    EpisodeWriter,
)
from .stores import (
    clear_owner_recovery_pending,
    mark_owner_recovery_pending,
    owner_lock,
)

logger = get_logger(__name__)

_TRASH_PREFIX = "delete-"
_MANIFEST = "scope.json"
MOVED_DIR = "owner"
"""Name of the owner directory inside a ``/delete`` trash folder."""


class MarkdownOwnerDirStore:
    """:class:`~everos.memory.ports.OwnerDirStore` over the memory root.

    Args:
        root: Memory root the owner directories live under.
    """

    def __init__(self, root: MemoryRoot) -> None:
        self._root = root
        self._emptying: set[Path] = set()
        """Trash folders a deletion is inventorying and removing right now."""
        self._md = MarkdownWriter(root)
        self._logs: dict[str, dict[str, BaseDailyWriter]] = {
            "user": {
                "episode": EpisodeWriter(root),
                "atomic_fact": AtomicFactWriter(root),
            },
            "agent": {"agent_case": AgentCaseWriter(root)},
        }

    async def delete(self, scope: Scope) -> OwnerDirDeletion:
        owner_dir = self._owner_dir(scope)
        key = owner_lock(scope)
        trash = self._root.tmp_dir / f"{_TRASH_PREFIX}{uuid.uuid4().hex}"
        async with LOCKS.hold("owner", key):
            # An attempt that failed after its rename left the directory in
            # the trash: this one, the same request again, finishes it.
            moved = [
                t
                for t, held in self._trash_folders()
                if held == scope and t not in self._emptying
            ]
            for earlier in moved:
                await self._keep_today_counters(scope, earlier / MOVED_DIR)
            if await anyio.Path(owner_dir).is_dir():
                await self._move(scope, owner_dir, trash)
                moved.append(trash)
            if not moved:
                return OwnerDirDeletion(refs={}, count=0)
            LOCKS.bump_delete_count(key)
            self._emptying.update(moved)
            if not self._has_unidentified_moved_owner():
                clear_owner_recovery_pending(self._root, scope)
        return await self._empty(scope, moved)

    async def _move(self, scope: Scope, owner_dir: Path, trash: Path) -> None:
        """Move the owner's directory into ``trash``; today's counters stay."""
        await anyio.Path(trash).mkdir(parents=True)
        secure_dir(trash)
        await anyio.Path(trash / _MANIFEST).write_text(
            json.dumps(
                {
                    "app_id": scope.app_id,
                    "project_id": scope.project_id,
                    "owner_type": scope.owner_type,
                    "owner_id": scope.owner_id,
                }
            ),
            encoding="utf-8",
        )
        secure_file(trash / _MANIFEST)
        await anyio.Path(owner_dir).rename(trash / MOVED_DIR)
        try:
            secure_dir(trash / MOVED_DIR)
        except BaseException as exc:
            await self._recover_failed_counter_restore(scope, owner_dir, trash, exc)
            raise
        await afailpoint("delete_owner.after_rename")
        try:
            await self._keep_today_counters(scope, trash / MOVED_DIR)
        except FileNotFoundError as exc:
            if not await anyio.Path(trash).exists():
                return  # a purge of the scope took the trash, counters restored
            await self._recover_failed_counter_restore(scope, owner_dir, trash, exc)
            raise
        except BaseException as exc:
            await self._recover_failed_counter_restore(scope, owner_dir, trash, exc)
            raise
        await afailpoint("delete_owner.after_restore")

    async def _recover_failed_counter_restore(
        self,
        scope: Scope,
        owner_dir: Path,
        trash: Path,
        failure: BaseException,
    ) -> None:
        """Roll back under a shield, or leave the owner blocked for recovery.

        A cancelled task or a failing rollback must not release the owner lock
        with its deleted-ID counters missing. If rollback cannot complete,
        daily-log writes for this owner are refused until every outstanding
        trash copy restores its counters under the owner lock.
        """
        with anyio.CancelScope(shield=True):
            try:
                await self._rollback_move_after_failed_counters(owner_dir, trash)
            except BaseException as rollback_error:
                mark_owner_recovery_pending(self._root, scope)
                if isinstance(failure, anyio.get_cancelled_exc_class()):
                    raise failure from rollback_error
                raise DeletionIncompleteError(
                    "owner deletion could not restore today's counters; "
                    "the trash is preserved for recovery"
                ) from rollback_error
            if not self._has_unidentified_moved_owner():
                clear_owner_recovery_pending(self._root, scope)

    async def _rollback_move_after_failed_counters(
        self, owner_dir: Path, trash: Path
    ) -> None:
        """Put the moved owner back only when the live directory is still absent.

        Any re-created live owner directory may contain our partial counter
        files or an intervening external edit; bytes written by us cannot be
        distinguished safely after the fact. Preserve both sides and let the
        caller mark pending recovery instead of deleting data.
        """
        if await anyio.Path(owner_dir).exists():
            raise DeletionIncompleteError(
                "owner directory appeared during rollback; preserving both copies"
            )
        await anyio.Path(trash / MOVED_DIR).rename(owner_dir)
        try:
            await anyio.to_thread.run_sync(shutil.rmtree, trash)
        except OSError as exc:
            logger.warning(
                "owner_delete_rollback_trash_cleanup_failed",
                trash=trash.name,
                error=repr(exc)[:200],
            )

    async def _empty(self, scope: Scope, moved: Sequence[Path]) -> OwnerDirDeletion:
        """Inventory the trash folders, then remove them."""
        # A purge of the scope may have taken a folder meanwhile: nothing
        # of it is left to count or remove.
        left = [t for t in moved if self._owner_moved(t)]
        try:
            parts = [await self._inventory(scope, t / MOVED_DIR) for t in left]
            for trash in left:
                await anyio.to_thread.run_sync(shutil.rmtree, trash)
        finally:
            self._emptying.difference_update(moved)
        refs: dict[str, list[MemoryRef]] = {}
        for part in parts:
            for table, found in part.refs.items():
                refs.setdefault(table, []).extend(found)
        return OwnerDirDeletion(refs=refs, count=sum(p.count for p in parts))

    @staticmethod
    def _owner_moved(trash: Path) -> bool:
        """Whether the moved owner is a directory; an access error is not False."""
        try:
            info = (trash / MOVED_DIR).stat()
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(info.st_mode):
            raise DeletionIncompleteError(
                f"owner deletion {trash.name} has an unexpected owner path; "
                "recovery requires inspection and the trash is preserved"
            )
        return True

    def _trash_folders(
        self, *, strict: bool = False
    ) -> list[tuple[Path, Scope | None]]:
        """Every trash folder with the owner it holds (``None``: nothing moved).

        ``strict`` is used by startup recovery. A moved owner directory is the
        only carrier of its daily ID counters, so a missing or unreadable
        manifest must stop that recovery instead of being mistaken for a
        crash before the manifest was written.
        """
        tmp = self._root.tmp_dir
        try:
            entries = list(tmp.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            return []
        except OSError as exc:
            if strict:
                raise DeletionIncompleteError(
                    "cannot inspect the deletion trash directory; the owner's "
                    "ID counters are preserved"
                ) from exc
            raise
        found: list[tuple[Path, Scope | None]] = []
        for trash in sorted(
            path for path in entries if path.name.startswith(_TRASH_PREFIX)
        ):
            owner_moved = self._owner_moved(trash)
            try:
                fields = json.loads((trash / _MANIFEST).read_text(encoding="utf-8"))
                scope: Scope | None = Scope(**fields)
            except FileNotFoundError:
                scope = None
                if strict and owner_moved:
                    raise DeletionIncompleteError(
                        f"owner deletion {trash.name} has a moved owner but no "
                        f"{_MANIFEST}; the owner's ID counters are preserved"
                    ) from None
            except (OSError, ValueError, TypeError) as exc:
                scope = None
                if strict and owner_moved:
                    raise DeletionIncompleteError(
                        f"owner deletion {trash.name} has an unreadable "
                        f"{_MANIFEST}; the owner's ID counters are preserved"
                    ) from exc
            found.append((trash, scope if owner_moved else None))
        return found

    def _has_unidentified_moved_owner(self) -> bool:
        """Whether a trash folder holds a moved owner no manifest can attribute.

        Such a folder may hold this owner's missing counters. Clearing the
        pending guard before it is identified would let a later write reuse
        an ID that is still waiting to be restored.
        """
        return any(
            scope is None and self._owner_moved(trash)
            for trash, scope in self._trash_folders()
        )

    async def sweep_trash(self, *, skip: Callable[[Scope], bool] | None = None) -> int:
        finished = 0
        folders = self._trash_folders(strict=True)
        outstanding: dict[Scope, int] = {}
        for _, scope in folders:
            if scope is not None:
                outstanding[scope] = outstanding.get(scope, 0) + 1
        for trash, scope in folders:
            if scope is not None and skip is not None and skip(scope):
                continue  # a running purge owns this one (it restores, then removes)
            if scope is not None:
                async with LOCKS.hold("owner", owner_lock(scope)):
                    await self._keep_today_counters(scope, trash / MOVED_DIR)
                    remaining = outstanding[scope] - 1
                    outstanding[scope] = remaining
                    if remaining == 0:
                        clear_owner_recovery_pending(self._root, scope)
            try:
                await anyio.to_thread.run_sync(shutil.rmtree, trash)
            except OSError as exc:
                # The counters are back; what is left is only bytes. Starting
                # matters more: the next sweep (or a resend) removes it.
                logger.warning(
                    "memory_delete_trash_sweep_failed",
                    trash=trash.name,
                    error=repr(exc)[:200],
                )
                continue
            logger.info("memory_delete_trash_swept", trash=trash.name)
            finished += 1
        return finished

    def trash_folders(self) -> list[tuple[Path, Scope | None]]:
        """Every ``.tmp/delete-*`` folder with the owner it holds."""
        return self._trash_folders()

    async def restore_today_counters(self, scope: Scope, moved_owner_dir: Path) -> None:
        """Put the owner's today's files back, empty, from a moved copy.

        For a purge, which takes no owner lock: a ``/delete`` of the scope
        may be stopped after its rename, holding that lock, and the purge
        must not stall behind it. A write to the scope meanwhile may race
        this put-back; writes during a purge may be partly lost (spec v3 G1).
        """
        await self._keep_today_counters(scope, moved_owner_dir)

    async def owners_with_session(
        self, app_id: str, project_id: str, session_id: str
    ) -> list[Scope]:
        needle = f"**session_id**: {session_id}"
        owners: list[Scope] = []
        for owner_type, logs in self._logs.items():
            base = self._base(owner_type, app_id, project_id)
            if not base.is_dir():
                continue
            for owner_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                scope = Scope(
                    app_id=app_id,
                    project_id=project_id,
                    owner_id=owner_dir.name,
                    owner_type=owner_type,  # type: ignore[arg-type]
                )
                if await self._mentions(scope, logs.values(), needle):
                    owners.append(scope)
        return owners

    # ── internals ─────────────────────────────────────────────────────────

    def _base(self, owner_type: str, app_id: str, project_id: str) -> Path:
        if owner_type == "user":
            return self._root.users_dir(app_id, project_id)
        return self._root.agents_dir(app_id, project_id)

    def _owner_dir(self, scope: Scope) -> Path:
        """The owner's directory; refuses one that resolves anywhere else.

        The routes already reject ids with a path separator or ``..``; this
        is the second line: the directory must be exactly the owner's entry
        under ``users/`` or ``agents/`` of the request's app and project.
        """
        base = self._base(scope.owner_type, scope.app_id, scope.project_id)
        target = base / scope.owner_id
        # ``base / "."`` (or ``""``) is ``base`` itself: the name check refuses
        # it before anything could move the whole users/ or agents/ folder.
        if (
            target.name != scope.owner_id
            or target.resolve() != base.resolve() / scope.owner_id
        ):
            raise PathTraversalError(
                f"owner directory escapes {base}: {scope.owner_id!r}"
            )
        return target

    async def _mentions(
        self, scope: Scope, logs: Iterable[BaseDailyWriter], needle: str
    ) -> bool:
        for writer in logs:
            folder = anyio.Path(
                writer.path_for(
                    scope.owner_id, app_id=scope.app_id, project_id=scope.project_id
                ).parent
            )
            if not await folder.is_dir():
                continue
            async for path in folder.glob("*.md"):
                try:
                    if needle in await MarkdownReader.read_text(path):
                        return True
                except FileNotFoundError:
                    continue
        return False

    async def _keep_today_counters(self, scope: Scope, moved: Path) -> None:
        """Put today's daily-log files back, empty, at their old id counters."""
        owner_dir = self._owner_dir(scope)
        today = today_with_timezone()
        for writer in self._logs[scope.owner_type].values():
            live = writer.path_for(
                scope.owner_id, today, app_id=scope.app_id, project_id=scope.project_id
            )
            old = moved / live.relative_to(owner_dir)
            if not old.is_file():
                continue
            parsed = await MarkdownReader.read(old)
            count = _counter(parsed.frontmatter.get("entry_count"), parsed.entries)
            if live.is_file():  # written to since (only after a crash)
                current = await MarkdownReader.read(live)
                if (
                    _counter(current.frontmatter.get("entry_count"), current.entries)
                    < count
                ):
                    await self._md.patch_frontmatter(live, {"entry_count": count})
                continue
            frontmatter = {
                k: v for k, v in parsed.frontmatter.items() if k != "deprecated_entries"
            }
            frontmatter["entry_count"] = count
            await self._md.write_markdown(live, frontmatter=frontmatter, body="")

    async def _inventory(self, scope: Scope, moved: Path) -> OwnerDirDeletion:
        """What the moved directory held, with refs at their old paths."""
        owner_dir = self._owner_dir(scope)
        refs: dict[str, list[MemoryRef]] = {}
        count = 0
        for table, writer in self._logs[scope.owner_type].items():
            folder = writer.path_for(
                scope.owner_id, app_id=scope.app_id, project_id=scope.project_id
            ).parent.relative_to(owner_dir)
            found: list[MemoryRef] = []
            for path in sorted((moved / folder).glob("*.md")):
                md_path = (owner_dir / path.relative_to(moved)).relative_to(
                    self._root.root
                )
                for entry in (await MarkdownReader.read(path)).entries:
                    found.append(
                        MemoryRef(
                            id=f"{scope.owner_id}_{entry.id}",
                            entry_id=entry.id,
                            md_path=md_path.as_posix(),
                        )
                    )
            refs[table] = found
            count += len(found)
        if (moved / UserProfileFrontmatter.PROFILE_FILENAME).is_file():
            count += 1
        skills = moved / AgentSkillFrontmatter.SKILLS_CONTAINER_NAME
        if skills.is_dir():
            count += sum(
                1
                for d in skills.iterdir()
                if d.is_dir()
                and d.name.startswith(AgentSkillFrontmatter.SKILL_DIR_PREFIX)
            )
        return OwnerDirDeletion(refs=refs, count=count)


def _counter(raw: object, entries: Sequence[Entry]) -> int:
    """The id counter a daily-log file stands at: never below its ids."""
    count = raw if isinstance(raw, int) and not isinstance(raw, bool) else 0
    seqs = []
    for entry in entries:
        try:
            seqs.append(EntryId.parse(entry.id).seq)
        except ValueError:
            continue
    return max([count, *seqs])
