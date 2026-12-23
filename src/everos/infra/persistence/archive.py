"""Portable memory-root archive: export, verify, and restore with integrity checks.

EverOS is local-first with Markdown as the single source of truth. This module
implements the portable archive contract (issue #642):

- **Archive format**: gzip-compressed tar (``.tar.gz``) containing:
  - ``manifest.json`` as the first regular member: schema version, EverOS
    version, UTC creation timestamp, ``includes_input_log`` flag, per-file POSIX
    path / size / SHA-256 checksum list, and entry counts per memory kind.
  - ``data/<relpath>`` for every archived source-of-truth file.
- **Exclusions**:
  - ``.index/`` (derived SQLite + LanceDB indexes) is never archived; restore
    rebuilds it from Markdown.
  - ``.tmp/`` (atomic-write staging and purge/delete trash) and ``.lock``
    (process lock anchor) are never archived.
  - Root-level dotfiles (such as ``.env``) are never archived.
  - ``.input_log/`` (raw ``/add`` conversation audit trail) is excluded by
    default and included only when ``include_input_log=True``.
- **Safety & integrity invariants**:
  - ``manifest.json`` is read and bounded first; member count, per-file size,
    and aggregate archive bytes are capped before streaming ``data/`` payloads.
  - Export rehashes each payload as it writes it and refuses to publish when
    the source no longer matches the manifest, preserving any previous archive.
  - Payloads are hashed in fixed-size chunks (never buffered whole in memory),
    and streamed directly into ``<target_root>/.tmp/`` during extraction so
    mount-point roots never cross filesystems.
  - Directory enumeration and entry classification failures abort the walk, so
    a partial scan cannot produce a backup reported as complete.
  - Cross-platform portability hazards (Windows-reserved names, trailing dots
    or spaces, case/Unicode-folding collisions) emit warnings on ``export`` and
    ``verify`` so valid POSIX roots can always be backed up, while actual
    Windows import reports all unrepresentable file paths before materializing
    payloads. Staging rejects target-filesystem collisions before replacement.
  - Root replacement tracks moved entries individually and rolls back only
    staged/moved items if a move fails mid-swap.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import tomllib
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import IO, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from everos.core.errors import (
    ArchiveConflictError,
    ArchiveIntegrityError,
    DomainError,
    InvalidInputError,
    NotFoundError,
)
from everos.core.utils.datetime import get_utc_now, to_iso_format
from everos.core.utils.redact import is_header_key, is_secret_key, redact_url
from everos.infra.persistence.markdown import (
    AgentCaseDailyFrontmatter,
    AgentSkillFrontmatter,
    AtomicFactDailyFrontmatter,
    BaseFrontmatter,
    EpisodeDailyFrontmatter,
    KnowledgeDocumentFrontmatter,
    KnowledgeTopicFrontmatter,
    UserProfileFrontmatter,
    parse_frontmatter,
    split_entries,
)
from everos.infra.persistence.memory_root import MemoryRoot

__all__ = [
    "ARCHIVE_MANIFEST_VERSION",
    "DATA_PREFIX",
    "ENTRY_KINDS",
    "MANIFEST_FILENAME",
    "MAX_ARCHIVE_FILES",
    "MAX_MANIFEST_BYTES",
    "MAX_SINGLE_FILE_BYTES",
    "MAX_TOTAL_ARCHIVE_BYTES",
    "ArchiveExportResult",
    "ArchiveFileEntry",
    "ArchiveImportResult",
    "ArchiveManifest",
    "ArchiveVerifyResult",
    "count_markdown_entries",
    "count_root_entries",
    "export_archive",
    "extract_archive",
    "is_root_empty",
    "verify_archive",
]

ARCHIVE_MANIFEST_VERSION: Literal[1] = 1
"""Current schema version written into ``manifest.json``."""

MANIFEST_FILENAME = "manifest.json"
"""Top-level manifest member name inside every portable archive."""

DATA_PREFIX = "data/"
"""Member prefix under which source-of-truth root files live inside the archive."""

MAX_MANIFEST_BYTES = 64 * 1024 * 1024
"""Upper bound on ``manifest.json`` size (64 MiB)."""

MAX_ARCHIVE_FILES = 250_000
"""Upper bound on the number of files declared in a portable archive."""

MAX_SINGLE_FILE_BYTES = 256 * 1024 * 1024
"""Upper bound on a single archived file's uncompressed size (256 MiB)."""

MAX_TOTAL_ARCHIVE_BYTES = 8 * 1024 * 1024 * 1024
"""Upper bound on total uncompressed payload bytes in an archive (8 GiB)."""

_STREAM_CHUNK_BYTES = 256 * 1024
_MAX_TAR_EXTENSION_BYTES = 64 * 1024
_MAX_TOTAL_TAR_EXTENSION_BYTES = 64 * 1024 * 1024
_MAX_GLOBAL_PAX_BYTES = 1024 * 1024
_MAX_GLOBAL_PAX_FIELDS = 64
_MAX_TAR_EXTENSION_DEPTH = 8
_TAR_EXTENSION_TYPES = frozenset(
    {
        tarfile.XHDTYPE,
        tarfile.XGLTYPE,
        tarfile.SOLARIS_XHDTYPE,
        tarfile.GNUTYPE_LONGNAME,
        tarfile.GNUTYPE_LONGLINK,
    }
)
_ARCHIVE_BACKUP_PREFIX = ".archive-backup-"
_ARCHIVE_IMPORT_MARKER = ".archive-import-in-progress"
_MAX_WARNING_ITEMS = 20

_SYSTEM_TOP_LEVEL = frozenset({".index", ".tmp", ".lock"})
_MOUNT_OR_RUNTIME_ENTRIES = frozenset(
    {".lock", ".fseventsd", ".Spotlight-V100", ".Trashes", "lost+found", ".DS_Store"}
)
_INPUT_LOG_DIR = ".input_log"
_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_POSIX = os.name == "posix"
_WINDOWS = os.name == "nt"

_ROOT_CONFIG_FILES = frozenset({"everos.toml", "ome.toml"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_FORBIDDEN_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_DAILY_KIND_SCHEMAS: tuple[tuple[str, type[BaseFrontmatter]], ...] = (
    ("episode", EpisodeDailyFrontmatter),
    ("atomic_fact", AtomicFactDailyFrontmatter),
    ("agent_case", AgentCaseDailyFrontmatter),
)

_SINGLE_KIND_SCHEMAS: tuple[tuple[str, type[BaseFrontmatter]], ...] = (
    ("agent_skill", AgentSkillFrontmatter),
    ("user_profile", UserProfileFrontmatter),
    ("knowledge_document", KnowledgeDocumentFrontmatter),
    ("knowledge_topic", KnowledgeTopicFrontmatter),
)

ENTRY_KINDS: tuple[str, ...] = tuple(
    name for name, _ in (*_DAILY_KIND_SCHEMAS, *_SINGLE_KIND_SCHEMAS)
)
"""Canonical memory and knowledge kinds counted in archive manifests."""

_KIND_GLOBS: tuple[tuple[str, PurePosixPath, bool], ...] = (
    *(
        (name, PurePosixPath(schema.path_glob()), True)
        for name, schema in _DAILY_KIND_SCHEMAS
    ),
    *(
        (name, PurePosixPath(schema.path_glob()), False)
        for name, schema in _SINGLE_KIND_SCHEMAS
    ),
)

_KNOWLEDGE_FM_TYPE: dict[str, str] = {
    "knowledge_document": "knowledge_document",
    "knowledge_topic": "knowledge_topic",
}


class ArchiveFileEntry(BaseModel):
    """Per-file metadata and integrity digest stored in ``manifest.json``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    sha256: str
    size: int = Field(ge=0)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError(f"invalid sha256 hex digest: {value!r}")
        return value


class ArchiveManifest(BaseModel):
    """Manifest stored at ``manifest.json`` inside a portable memory archive."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: Literal[1] = ARCHIVE_MANIFEST_VERSION
    everos_version: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    includes_input_log: bool = False
    files: list[ArchiveFileEntry]
    entry_counts: dict[str, int]

    @field_validator("entry_counts")
    @classmethod
    def _validate_entry_counts(cls, value: dict[str, int]) -> dict[str, int]:
        expected = set(ENTRY_KINDS)
        actual = set(value.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"entry_counts keys mismatch (missing={missing}, extra={extra})"
            )
        for kind, count in value.items():
            if isinstance(count, bool) or count < 0:
                raise ValueError(f"invalid entry count for {kind!r}: {count!r}")
        return value


@dataclasses.dataclass(frozen=True)
class ArchiveExportResult:
    """Outcome of exporting a memory root to a portable archive."""

    archive_path: Path
    manifest: ArchiveManifest
    file_count: int
    total_bytes: int
    warnings: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ArchiveVerifyResult:
    """Outcome of verifying a portable archive without touching any live root."""

    archive_path: Path
    manifest: ArchiveManifest
    file_count: int
    total_bytes: int
    entry_counts: dict[str, int]
    warnings: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ArchiveImportResult:
    """Outcome of importing a verified archive and rebuilding its derived index."""

    archive_path: Path
    target_root: Path
    manifest: ArchiveManifest
    files_restored: int
    entry_counts_before: dict[str, int]
    entry_counts_after: dict[str, int]
    rebuilt: bool
    processed_md_files: int
    index_rows: dict[str, int]
    warnings: tuple[str, ...] = ()


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _match_kind(rel_posix: str) -> tuple[str, bool] | None:
    """Return ``(kind_name, is_daily_log)`` for a root-relative POSIX path."""
    path = PurePosixPath(rel_posix)
    for kind, pattern, is_daily in _KIND_GLOBS:
        if len(path.parts) == len(pattern.parts) and path.match(str(pattern)):
            return kind, is_daily
    return None


def _count_single_file_entries(
    rel_posix: str, payload: bytes
) -> tuple[str, int] | None:
    """Count entries in one file if it matches a registered memory/knowledge kind."""
    matched = _match_kind(rel_posix)
    if matched is None:
        return None
    kind, is_daily = matched
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArchiveIntegrityError(
            f"markdown file is not valid UTF-8: {rel_posix}"
        ) from exc

    try:
        frontmatter, body = parse_frontmatter(text)
    except ValueError as exc:
        raise ArchiveIntegrityError(
            f"invalid frontmatter in {rel_posix}: {exc}"
        ) from exc

    if is_daily:
        return kind, len(split_entries(body))
    expected_type = _KNOWLEDGE_FM_TYPE.get(kind)
    if expected_type is not None and frontmatter.get("type") != expected_type:
        return kind, 0
    return kind, 1


def count_markdown_entries(files: Mapping[str, bytes]) -> dict[str, int]:
    """Compute canonical per-kind Markdown entry counts over ``rel_posix -> bytes``."""
    counts: dict[str, int] = {kind: 0 for kind in ENTRY_KINDS}
    for rel_posix in sorted(files):
        counted = _count_single_file_entries(rel_posix, files[rel_posix])
        if counted is not None:
            kind, delta = counted
            counts[kind] += delta
    return counts


def _validate_rel_path(raw: str, *, allow_input_log: bool) -> PurePosixPath:
    """Validate structural and security rules for a ``data/``-relative POSIX path.

    Rejects path traversal, absolute paths, backslashes, Windows drive prefixes,
    control characters, forbidden system directories, and layout violations.
    Platform-specific naming quirks (such as Windows reserved stems or trailing
    dots that EverOS itself may write on POSIX) are surfaced as warnings rather
    than structural errors, and enforced on the destination OS during staging.
    """
    if not raw or raw.startswith("/") or "\\" in raw:
        raise ArchiveIntegrityError(f"invalid archive path: {raw!r}")
    if len(raw) >= 2 and raw[1] == ":":
        raise ArchiveIntegrityError(f"drive-prefixed path not allowed: {raw!r}")

    path = PurePosixPath(raw)
    parts = path.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ArchiveIntegrityError(f"unsafe archive path segment: {raw!r}")
    if path.as_posix() != raw:
        raise ArchiveIntegrityError(f"non-canonical archive path: {raw!r}")
    for part in parts:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in part):
            raise ArchiveIntegrityError(
                f"control character in archive path segment: {raw!r}"
            )

    top = parts[0]
    if top in _SYSTEM_TOP_LEVEL:
        raise ArchiveIntegrityError(
            f"derived or runtime directory is not allowed in archive: {raw!r}"
        )
    if _INPUT_LOG_DIR in parts and not allow_input_log:
        raise ArchiveIntegrityError(
            f"archive contains .input_log file while includes_input_log is false: "
            f"{raw!r}"
        )

    if len(parts) == 1:
        if top not in _ROOT_CONFIG_FILES:
            raise ArchiveIntegrityError(
                f"unexpected top-level file in archive layout: {raw!r}"
            )
        return path

    if len(parts) < 3:
        raise ArchiveIntegrityError(
            f"path violates <app>/<project>/... memory-root layout: {raw!r}"
        )
    if parts[0].startswith(".") or parts[1].startswith("."):
        raise ArchiveIntegrityError(
            f"hidden app/project directory not allowed in archive layout: {raw!r}"
        )
    return path


def _portable_fold(path: str) -> str:
    """Normalize a POSIX path for case-insensitive and Unicode-normalizing checks."""
    return unicodedata.normalize("NFC", path).casefold()


def _windows_segment_issue(part: str) -> str | None:
    """Return a reason string if ``part`` cannot be represented cleanly on Windows."""
    if any(ch in _WINDOWS_FORBIDDEN_CHARS for ch in part):
        return f"contains Windows-forbidden character in segment {part!r}"
    if part.endswith((" ", ".")):
        return f"trailing space or dot in segment {part!r} is stripped on Windows"
    if part.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        return f"Windows-reserved device name in segment {part!r}"
    return None


def _windows_path_issue(parts: tuple[str, ...]) -> str | None:
    for part in parts:
        issue = _windows_segment_issue(part)
        if issue is not None:
            return issue
    return None


def _validate_windows_archive_paths(rel_paths: Iterable[str]) -> None:
    issues: list[str] = []
    for rel_posix in sorted(rel_paths):
        issue = _windows_path_issue(PurePosixPath(rel_posix).parts)
        if issue is not None:
            issues.append(f"  {rel_posix!r}: {issue}")
    if issues:
        raise ArchiveIntegrityError(
            "archive paths cannot be materialized on Windows:\n" + "\n".join(issues)
        )


def _secret_paths(value: object, path: str = "") -> Iterable[str]:
    """Find credential paths in parsed TOML without ever returning their values.

    Only a non-blank string counts: ``api_key = ""`` from the ``everos init``
    template holds nothing, and numbers such as ``hard_token_limit`` or
    ``session_lock_timeout_seconds`` merely share a word with credentials.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            if is_secret_key(key) and _filled(item):
                yield child
            if isinstance(item, Mapping) and is_header_key(key):
                # Header names need not look secret; every value is private.
                yield from (f"{child}.{name}" for name, v in item.items() if _filled(v))
            yield from _secret_paths(item, child)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _secret_paths(item, f"{path}.{index}")
    elif isinstance(value, str) and redact_url(value) != value:
        yield path


def _filled(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _collect_portability_warnings(
    rel_paths: Iterable[str], *, everos_toml_bytes: bytes | None = None
) -> tuple[str, ...]:
    """Collect advisory cross-platform portability and secret warnings."""
    warnings: list[str] = []

    if everos_toml_bytes is not None:
        try:
            config = tomllib.loads(everos_toml_bytes.decode("utf-8"))
        except (UnicodeDecodeError, tomllib.TOMLDecodeError):
            warnings.append(
                "everos.toml may contain credentials; keep the archive "
                "private or move credentials to environment variables"
            )
        else:
            for path in dict.fromkeys(_secret_paths(config)):
                warnings.append(
                    f"everos.toml contains a credential setting at {path}; "
                    "keep the archive private or move credentials "
                    "to environment variables"
                )

    seen_files: dict[str, str] = {}
    seen_dirs: dict[str, str] = {}
    warned_dirs: set[str] = set()

    for rel_posix in sorted(rel_paths):
        parts = PurePosixPath(rel_posix).parts
        issue = _windows_path_issue(parts)
        if issue is not None:
            warnings.append(f"non-Windows-portable path {rel_posix!r}: {issue}")

        folded = _portable_fold(rel_posix)
        if folded in seen_files:
            warnings.append(
                "paths collide on case-insensitive or Unicode-normalizing "
                f"filesystems: {seen_files[folded]!r} and {rel_posix!r}"
            )
        else:
            seen_files[folded] = rel_posix

        for idx in range(1, len(parts)):
            dir_posix = "/".join(parts[:idx])
            dir_folded = _portable_fold(dir_posix)
            existing_dir = seen_dirs.get(dir_folded)
            if (
                existing_dir is not None
                and existing_dir != dir_posix
                and dir_folded not in warned_dirs
            ):
                warned_dirs.add(dir_folded)
                warnings.append(
                    "directory paths collide on case-insensitive or "
                    f"Unicode-normalizing filesystems: {existing_dir!r} and "
                    f"{dir_posix!r}"
                )
            else:
                seen_dirs.setdefault(dir_folded, dir_posix)

    for folded, rel_posix in seen_files.items():
        if folded in seen_dirs:
            warnings.append(
                "file collides with directory path on case-insensitive or "
                f"Unicode-normalizing filesystems: {rel_posix!r} and "
                f"{seen_dirs[folded]!r}"
            )

    if len(warnings) > _MAX_WARNING_ITEMS:
        extra = len(warnings) - _MAX_WARNING_ITEMS
        return (*warnings[:_MAX_WARNING_ITEMS], f"... and {extra} more warning(s)")
    return tuple(warnings)


def _walk_archive_root(
    base: Path, *, include_input_log: bool
) -> Iterator[tuple[Path, tuple[str, ...], list[str], list[str]]]:
    """Walk ``base`` with archive exclusions, propagating enumeration errors.

    ``os.walk`` treats a failed directory enumeration or a failed
    ``DirEntry.is_dir`` classification as an absent directory when no
    ``onerror`` callback is given. That makes a partial export look complete,
    so this explicit ``scandir`` walk raises ``ArchiveIntegrityError`` instead.
    """

    def _walk(
        current: Path, rel_parts: tuple[str, ...]
    ) -> Iterator[tuple[Path, tuple[str, ...], list[str], list[str]]]:
        rel_dir = current.relative_to(base)
        where = rel_dir.as_posix() if rel_dir.parts else "."
        try:
            with os.scandir(current) as scanned:
                entries = sorted(scanned, key=lambda entry: entry.name)
        except OSError as exc:
            raise ArchiveIntegrityError(
                f"cannot enumerate source directory {where!r}: {exc}"
            ) from exc
        kept_dirs: list[str] = []
        files: list[str] = []
        for entry in entries:
            candidate = Path(entry.path)
            rel_posix = candidate.relative_to(base).as_posix()
            try:
                symlink = entry.is_symlink()
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                raise ArchiveIntegrityError(
                    f"cannot classify source entry {rel_posix!r}: {exc}"
                ) from exc
            if symlink:
                raise ArchiveIntegrityError(
                    f"symlinks are not supported in portable archives: {rel_posix}"
                )
            if is_dir:
                if not rel_parts:
                    if (
                        entry.name in _SYSTEM_TOP_LEVEL
                        or entry.name in _MOUNT_OR_RUNTIME_ENTRIES
                        or entry.name.startswith(".")
                    ):
                        continue
                elif (len(rel_parts) == 1 and entry.name.startswith(".")) or (
                    entry.name == _INPUT_LOG_DIR and not include_input_log
                ):
                    continue
                kept_dirs.append(entry.name)
            else:
                if not rel_parts:
                    if entry.name not in _ROOT_CONFIG_FILES:
                        continue
                elif len(rel_parts) < 2:
                    continue
                files.append(entry.name)

        yield current, rel_parts, kept_dirs, files
        for dirname in kept_dirs:
            yield from _walk(current / dirname, (*rel_parts, dirname))

    yield from _walk(base, ())


def count_root_entries(root: MemoryRoot) -> dict[str, int]:
    """Count Markdown entries per kind incrementally without retaining payloads."""
    base = root.root
    if not base.exists():
        raise NotFoundError(f"memory root does not exist: {base}")
    if not base.is_dir():
        raise InvalidInputError(f"memory root is not a directory: {base}")

    counts: dict[str, int] = {kind: 0 for kind in ENTRY_KINDS}
    for current, _rel_parts, _dirs, filenames in _walk_archive_root(
        base, include_input_log=False
    ):
        for filename in sorted(filenames):
            candidate = current / filename
            rel_posix = candidate.relative_to(base).as_posix()
            _validate_rel_path(rel_posix, allow_input_log=False)
            if _match_kind(rel_posix) is None:
                continue

            md_buf = bytearray()
            size = 0
            with candidate.open("rb") as fh:
                while chunk := fh.read(_STREAM_CHUNK_BYTES):
                    size += len(chunk)
                    if size > MAX_SINGLE_FILE_BYTES:
                        raise ArchiveIntegrityError(
                            f"file {rel_posix!r} exceeds per-file archive limit "
                            f"({MAX_SINGLE_FILE_BYTES} bytes)"
                        )
                    md_buf.extend(chunk)

            counted = _count_single_file_entries(rel_posix, bytes(md_buf))
            if counted is not None:
                kind, delta = counted
                counts[kind] += delta

    return counts


def _is_ignorable_empty_entry(entry: Path, ignored: frozenset[str]) -> bool:
    if entry.name in ignored:
        return True
    if entry.name == ".tmp" and entry.is_dir() and not entry.is_symlink():
        try:
            return not any(entry.iterdir())
        except OSError:
            return False
    return False


def is_root_empty(
    root: MemoryRoot, *, ignore_names: frozenset[str] = frozenset()
) -> bool:
    """Return ``True`` if ``root`` is absent or holds only runtime/mount entries."""
    if not root.root.exists():
        return True
    if not root.root.is_dir():
        raise InvalidInputError(f"target root is not a directory: {root.root}")
    ignored = ignore_names | _MOUNT_OR_RUNTIME_ENTRIES
    return all(
        _is_ignorable_empty_entry(entry, ignored) for entry in root.root.iterdir()
    )


class _VerifiedSourceReader:
    """Feed tarfile the source bytes while proving they match the manifest.

    The export reads each source file twice: once to build the manifest and
    once to stream it into the archive. Hashing the second read in flight
    closes the gap between them without a third full pass over the root.
    """

    def __init__(self, fileobj: IO[bytes], entry: ArchiveFileEntry) -> None:
        self._file = fileobj
        self._entry = entry
        self._hasher = hashlib.sha256()
        self._seen = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            chunk = self._file.read()
        else:
            parts: list[bytes] = []
            remaining = size
            while remaining > 0:
                part = self._file.read(remaining)
                if not part:
                    break
                parts.append(part)
                remaining -= len(part)
            chunk = b"".join(parts)
        if not chunk:
            if self._seen < self._entry.size:
                raise ArchiveIntegrityError(
                    f"source file {self._entry.path!r} changed during export: "
                    f"expected {self._entry.size} bytes, read {self._seen}"
                )
            return b""
        if (
            size >= 0
            and len(chunk) < size
            and self._seen + len(chunk) < self._entry.size
        ):
            raise ArchiveIntegrityError(
                f"source file {self._entry.path!r} changed during export: "
                f"expected {self._entry.size} bytes, read {self._seen + len(chunk)}"
            )
        self._seen += len(chunk)
        if self._seen > self._entry.size:
            raise ArchiveIntegrityError(
                f"source file {self._entry.path!r} changed during export: "
                f"expected {self._entry.size} bytes, read at least {self._seen}"
            )
        self._hasher.update(chunk)
        return chunk

    def finish(self) -> None:
        if self._seen != self._entry.size:
            raise ArchiveIntegrityError(
                f"source file {self._entry.path!r} changed during export: "
                f"expected {self._entry.size} bytes, read {self._seen}"
            )
        if self._file.read(1):
            raise ArchiveIntegrityError(
                f"source file {self._entry.path!r} changed during export: "
                f"grew past the manifest size ({self._entry.size} bytes)"
            )
        actual = self._hasher.hexdigest()
        if actual != self._entry.sha256:
            raise ArchiveIntegrityError(
                f"source file {self._entry.path!r} changed during export: "
                f"sha256 {actual} does not match manifest {self._entry.sha256}"
            )


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tar.addfile(info, io.BytesIO(payload))


def export_archive(
    root: MemoryRoot,
    output_path: Path,
    *,
    everos_version: str,
    include_input_log: bool = False,
    force: bool = False,
) -> ArchiveExportResult:
    """Package source-of-truth Markdown, root configs, and a manifest into ``.tar.gz``.

    Args:
        root: Source memory root to archive.
        output_path: Destination ``.tar.gz`` path.
        everos_version: Current EverOS package version written to the manifest.
        include_input_log: Include ``.input_log/`` files (excluded by default).
        force: Overwrite ``output_path`` if it already exists.

    Returns:
        :class:`ArchiveExportResult` with the written path, manifest, totals,
        and any cross-platform portability warnings.
    """
    resolved_out = output_path.expanduser().resolve()
    if resolved_out.is_dir():
        raise InvalidInputError(f"output path is a directory: {resolved_out}")
    try:
        resolved_out.relative_to(root.root)
    except ValueError:
        pass
    else:
        raise InvalidInputError(
            f"output archive path cannot be inside the memory root being exported: "
            f"{resolved_out}"
        )

    if resolved_out.exists() and not force:
        raise ArchiveConflictError(
            f"output archive already exists (pass --force to overwrite): {resolved_out}"
        )

    base = root.root
    if not base.exists():
        raise NotFoundError(f"memory root does not exist: {base}")
    if not base.is_dir():
        raise InvalidInputError(f"memory root is not a directory: {base}")

    # Stream two light passes: build manifest metadata/counts without keeping
    # non-Markdown payloads in RAM, then stream files into the tar.gz archive.
    rel_paths: list[str] = []
    everos_toml_bytes: bytes | None = None
    for current, _rel_parts, _dirs, filenames in _walk_archive_root(
        base, include_input_log=include_input_log
    ):
        for filename in sorted(filenames):
            candidate = current / filename
            rel_posix = candidate.relative_to(base).as_posix()
            _validate_rel_path(rel_posix, allow_input_log=include_input_log)
            rel_paths.append(rel_posix)

    rel_paths.sort()
    if len(rel_paths) > MAX_ARCHIVE_FILES:
        raise ArchiveIntegrityError(
            f"memory root file count ({len(rel_paths)}) exceeds archive limit "
            f"({MAX_ARCHIVE_FILES})"
        )

    entry_counts: dict[str, int] = {kind: 0 for kind in ENTRY_KINDS}
    file_entries: list[ArchiveFileEntry] = []
    total_bytes = 0

    for rel_posix in rel_paths:
        src_file = base / PurePosixPath(rel_posix)
        hasher = hashlib.sha256()
        size = 0
        is_md = _match_kind(rel_posix) is not None
        md_buf = bytearray() if is_md else None
        is_everos_toml = rel_posix == "everos.toml"
        toml_buf = bytearray() if is_everos_toml else None

        with src_file.open("rb") as fh:
            while chunk := fh.read(_STREAM_CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_SINGLE_FILE_BYTES:
                    raise ArchiveIntegrityError(
                        f"file {rel_posix!r} exceeds per-file archive limit "
                        f"({MAX_SINGLE_FILE_BYTES} bytes)"
                    )
                hasher.update(chunk)
                if md_buf is not None:
                    md_buf.extend(chunk)
                if toml_buf is not None:
                    toml_buf.extend(chunk)

        total_bytes += size
        if total_bytes > MAX_TOTAL_ARCHIVE_BYTES:
            raise ArchiveIntegrityError(
                f"total archive payload exceeds limit ({MAX_TOTAL_ARCHIVE_BYTES} bytes)"
            )
        if md_buf is not None:
            counted = _count_single_file_entries(rel_posix, bytes(md_buf))
            if counted is not None:
                kind, delta = counted
                entry_counts[kind] += delta
        if toml_buf is not None:
            everos_toml_bytes = bytes(toml_buf)

        file_entries.append(
            ArchiveFileEntry(
                path=rel_posix,
                sha256=hasher.hexdigest(),
                size=size,
            )
        )

    warnings = _collect_portability_warnings(
        rel_paths, everos_toml_bytes=everos_toml_bytes
    )

    manifest = ArchiveManifest(
        manifest_version=ARCHIVE_MANIFEST_VERSION,
        everos_version=everos_version,
        created_at=to_iso_format(get_utc_now()),
        includes_input_log=include_input_log,
        files=file_entries,
        entry_counts=entry_counts,
    )
    manifest_bytes = (
        json.dumps(
            manifest.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".everos-export-",
        suffix=".tmp",
        dir=resolved_out.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tar:
            _add_tar_bytes(tar, MANIFEST_FILENAME, manifest_bytes)
            for entry in file_entries:
                src_file = base / PurePosixPath(entry.path)
                info = tarfile.TarInfo(name=f"{DATA_PREFIX}{entry.path}")
                info.size = entry.size
                info.mode = (
                    _PRIVATE_FILE_MODE
                    if _INPUT_LOG_DIR in PurePosixPath(entry.path).parts
                    else 0o644
                )
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with src_file.open("rb") as fh:
                    reader = _VerifiedSourceReader(fh, entry)
                    tar.addfile(info, reader)
                    reader.finish()
        os.replace(tmp_path, resolved_out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return ArchiveExportResult(
        archive_path=resolved_out,
        manifest=manifest,
        file_count=len(file_entries),
        total_bytes=total_bytes,
        warnings=warnings,
    )


def _normalize_tar_member_name(raw_name: str) -> str:
    """Normalize a tar member name while rejecting traversal or unsafe prefixes."""
    name = raw_name.removeprefix("./")
    if not name or name.startswith("/") or "\\" in name:
        raise ArchiveIntegrityError(f"unsafe tar member path: {raw_name!r}")
    if len(name) >= 2 and name[1] == ":":
        raise ArchiveIntegrityError(f"drive-prefixed tar member path: {raw_name!r}")
    parts = PurePosixPath(name).parts
    if any(part in ("", ".", "..") for part in parts):
        raise ArchiveIntegrityError(f"path traversal in tar member: {raw_name!r}")
    return name.rstrip("/")


def _open_staged_file(
    staging_resolved: Path,
    rel_posix: str,
    created_dirs: set[str],
) -> IO[bytes]:
    """Create parent directories and open ``rel_posix`` exclusively under staging."""
    parts = PurePosixPath(rel_posix).parts
    for idx in range(1, len(parts)):
        dir_posix = "/".join(parts[:idx])
        if dir_posix in created_dirs:
            continue
        dir_path = staging_resolved / PurePosixPath(dir_posix)
        if dir_path.exists():
            raise ArchiveIntegrityError(
                "target filesystem merges distinct archive directory path "
                f"{dir_posix!r} onto an existing path"
            )
        is_private_dir = _INPUT_LOG_DIR in parts[:idx]
        try:
            if is_private_dir:
                dir_path.mkdir(mode=_PRIVATE_DIR_MODE)
                if _POSIX:
                    os.chmod(dir_path, _PRIVATE_DIR_MODE)
            else:
                dir_path.mkdir()
        except OSError as exc:
            raise ArchiveIntegrityError(
                f"cannot create directory for {rel_posix!r} on target filesystem: {exc}"
            ) from exc
        created_dirs.add(dir_posix)

    dest = staging_resolved / PurePosixPath(rel_posix)
    try:
        dest.resolve().relative_to(staging_resolved)
    except ValueError as exc:
        raise ArchiveIntegrityError(
            f"extracted path escaped target root: {rel_posix!r}"
        ) from exc

    is_private_file = _INPUT_LOG_DIR in parts
    try:
        if is_private_file and _POSIX:
            fd = os.open(
                dest,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                _PRIVATE_FILE_MODE,
            )
            try:
                os.chmod(dest, _PRIVATE_FILE_MODE)
            except BaseException:
                os.close(fd)
                raise
            return os.fdopen(fd, "wb")
        return dest.open("xb")
    except FileExistsError as exc:
        raise ArchiveIntegrityError(
            f"target filesystem path collision while staging {rel_posix!r}"
        ) from exc
    except OSError as exc:
        raise ArchiveIntegrityError(
            f"cannot materialize {rel_posix!r} on target filesystem: {exc}"
        ) from exc


def _parse_and_validate_manifest_bytes(
    raw_manifest: bytes,
) -> tuple[ArchiveManifest, dict[str, ArchiveFileEntry], int]:
    """Parse ``manifest.json`` bytes and enforce file-count and size ceilings."""
    try:
        manifest_obj = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchiveIntegrityError(f"invalid manifest.json: {exc}") from exc

    try:
        manifest = ArchiveManifest.model_validate(manifest_obj)
    except ValidationError as exc:
        raise ArchiveIntegrityError(
            f"manifest schema validation failed: {exc}"
        ) from exc

    if len(manifest.files) > MAX_ARCHIVE_FILES:
        raise ArchiveIntegrityError(
            f"manifest declares {len(manifest.files)} files, exceeding limit "
            f"({MAX_ARCHIVE_FILES})"
        )

    manifest_map: dict[str, ArchiveFileEntry] = {}
    total_declared = 0
    for entry in manifest.files:
        _validate_rel_path(entry.path, allow_input_log=manifest.includes_input_log)
        if entry.path in manifest_map:
            raise ArchiveIntegrityError(
                f"duplicate file path in manifest: {entry.path!r}"
            )
        if entry.size > MAX_SINGLE_FILE_BYTES:
            raise ArchiveIntegrityError(
                f"manifest entry {entry.path!r} size ({entry.size}) exceeds "
                f"per-file limit ({MAX_SINGLE_FILE_BYTES})"
            )
        total_declared += entry.size
        if total_declared > MAX_TOTAL_ARCHIVE_BYTES:
            raise ArchiveIntegrityError(
                f"manifest total size ({total_declared}) exceeds archive limit "
                f"({MAX_TOTAL_ARCHIVE_BYTES})"
            )
        manifest_map[entry.path] = entry

    return manifest, manifest_map, total_declared


class _ArchiveTarInfo(tarfile.TarInfo):
    """Check raw headers before tarfile reads or interprets tar extensions."""

    def _proc_member(self, tar: _ArchiveTarFile) -> tarfile.TarInfo:
        # TarFile iteration hides these headers, and reading a PAX or GNU
        # extension can recurse into the next header before yielding a member.
        tar.header_count += 1
        max_headers = MAX_ARCHIVE_FILES * 3 + 64
        if tar.header_count > max_headers:
            raise ArchiveIntegrityError(
                f"archive exceeds tar header limit ({max_headers})"
            )
        # Global PAX fields are applied to every following member.
        if len(tar.pax_headers) > _MAX_GLOBAL_PAX_FIELDS:
            raise ArchiveIntegrityError("archive exceeds global PAX field limit")
        if self.type == tarfile.GNUTYPE_SPARSE:
            raise ArchiveIntegrityError("sparse tar members are not supported")
        if self.type not in _TAR_EXTENSION_TYPES:
            return super()._proc_member(tar)

        if not 0 <= self.size <= _MAX_TAR_EXTENSION_BYTES:
            raise ArchiveIntegrityError(
                f"tar extended header size ({self.size}) exceeds limit "
                f"({_MAX_TAR_EXTENSION_BYTES} bytes)"
            )
        tar.extension_bytes += self.size
        if tar.extension_bytes > _MAX_TOTAL_TAR_EXTENSION_BYTES:
            raise ArchiveIntegrityError(
                "archive exceeds total tar extended header limit"
            )
        if self.type == tarfile.XGLTYPE:
            tar.global_pax_bytes += self.size
            if tar.global_pax_bytes > _MAX_GLOBAL_PAX_BYTES:
                raise ArchiveIntegrityError("archive exceeds global PAX header limit")
        if tar.extension_depth >= _MAX_TAR_EXTENSION_DEPTH:
            raise ArchiveIntegrityError(
                "archive exceeds nested tar extended header limit"
            )

        tar.extension_depth += 1
        try:
            return super()._proc_member(tar)
        finally:
            tar.extension_depth -= 1

    def _proc_gnusparse_10(
        self,
        member: tarfile.TarInfo,
        pax_headers: dict[str, str],
        tar: tarfile.TarFile,
    ) -> None:
        # This PAX variant reads its sparse map from the data member itself.
        raise ArchiveIntegrityError("sparse tar members are not supported")


class _ArchiveTarFile(tarfile.TarFile):
    tarinfo = _ArchiveTarInfo
    header_count = 0
    extension_bytes = 0
    global_pax_bytes = 0
    extension_depth = 0


def _stream_archive(
    archive_path: Path,
    *,
    staging_dir: Path | None = None,
) -> ArchiveVerifyResult:
    """Stream-verify ``archive_path`` and optionally stage into ``staging_dir``."""
    resolved = archive_path.expanduser().resolve()
    if not resolved.exists():
        raise NotFoundError(f"archive does not exist: {resolved}")
    if not resolved.is_file():
        raise ArchiveIntegrityError(f"archive path is not a file: {resolved}")

    staging_resolved = staging_dir.resolve() if staging_dir is not None else None
    created_dirs: set[str] = set()
    manifest: ArchiveManifest | None = None
    manifest_map: dict[str, ArchiveFileEntry] = {}
    total_declared = 0
    seen_data_files: set[str] = set()
    computed_counts: dict[str, int] = {kind: 0 for kind in ENTRY_KINDS}
    everos_toml_bytes: bytes | None = None

    try:
        with _ArchiveTarFile.open(resolved, mode="r:*") as tar:
            for member in tar:
                # tarfile may cache TarInfo objects. Keep their resolved fields
                # without retaining a copy of the PAX metadata for each member.
                member.pax_headers.clear()
                if member.issparse():
                    raise ArchiveIntegrityError("sparse tar members are not supported")
                if member.issym() or member.islnk():
                    raise ArchiveIntegrityError(
                        f"link member not allowed in portable archive: {member.name!r}"
                    )
                if not (member.isfile() or member.isdir()):
                    raise ArchiveIntegrityError(
                        f"unsupported tar member type for {member.name!r}"
                    )

                name = _normalize_tar_member_name(member.name)
                if member.isdir():
                    continue

                if manifest is None:
                    if name != MANIFEST_FILENAME:
                        raise ArchiveIntegrityError(
                            f"archive is missing {MANIFEST_FILENAME!r} as its first "
                            f"file member (got {name!r})"
                        )
                    if member.size < 0 or member.size > MAX_MANIFEST_BYTES:
                        raise ArchiveIntegrityError(
                            f"manifest.json size ({member.size}) exceeds limit "
                            f"({MAX_MANIFEST_BYTES})"
                        )
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        raise ArchiveIntegrityError("cannot extract manifest.json")
                    raw_manifest = extracted.read(MAX_MANIFEST_BYTES + 1)
                    if len(raw_manifest) != member.size:
                        raise ArchiveIntegrityError(
                            "manifest.json stream length disagrees with tar header"
                        )
                    manifest, manifest_map, total_declared = (
                        _parse_and_validate_manifest_bytes(raw_manifest)
                    )
                    if staging_resolved is not None and _WINDOWS:
                        _validate_windows_archive_paths(manifest_map)
                    continue

                if name == MANIFEST_FILENAME:
                    raise ArchiveIntegrityError("duplicate manifest.json in archive")
                if not name.startswith(DATA_PREFIX):
                    raise ArchiveIntegrityError(
                        f"unexpected archive member outside {DATA_PREFIX!r}: {name!r}"
                    )

                rel_posix = name[len(DATA_PREFIX) :]
                _validate_rel_path(
                    rel_posix, allow_input_log=manifest.includes_input_log
                )
                if rel_posix in seen_data_files:
                    raise ArchiveIntegrityError(f"duplicate archive member: {name!r}")

                entry = manifest_map.get(rel_posix)
                if entry is None:
                    raise ArchiveIntegrityError(
                        "archive file list does not match manifest "
                        f"(extra={[rel_posix]})"
                    )
                if member.size != entry.size:
                    raise ArchiveIntegrityError(
                        f"size mismatch for {rel_posix!r}: "
                        f"expected {entry.size}, got {member.size}"
                    )

                seen_data_files.add(rel_posix)
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise ArchiveIntegrityError(
                        f"cannot extract archive member: {name!r}"
                    )

                is_md = _match_kind(rel_posix) is not None
                md_buf = bytearray() if is_md else None
                toml_buf = bytearray() if rel_posix == "everos.toml" else None
                hasher = hashlib.sha256()
                bytes_read = 0

                out_fh: IO[bytes] | None = None
                if staging_resolved is not None:
                    out_fh = _open_staged_file(
                        staging_resolved, rel_posix, created_dirs
                    )

                try:
                    while chunk := extracted.read(_STREAM_CHUNK_BYTES):
                        bytes_read += len(chunk)
                        if bytes_read > entry.size:
                            raise ArchiveIntegrityError(
                                f"size mismatch for {rel_posix!r}: stream exceeded "
                                f"{entry.size} bytes"
                            )
                        hasher.update(chunk)
                        if md_buf is not None:
                            md_buf.extend(chunk)
                        if toml_buf is not None:
                            toml_buf.extend(chunk)
                        if out_fh is not None:
                            out_fh.write(chunk)
                except OSError as exc:
                    if isinstance(exc, tarfile.TarError):
                        raise
                    raise ArchiveIntegrityError(
                        f"failed writing {rel_posix!r} to staging: {exc}"
                    ) from exc
                finally:
                    if out_fh is not None:
                        out_fh.close()

                if bytes_read != entry.size:
                    raise ArchiveIntegrityError(
                        f"size mismatch for {rel_posix!r}: "
                        f"expected {entry.size}, got {bytes_read}"
                    )
                digest = hasher.hexdigest()
                if digest != entry.sha256:
                    raise ArchiveIntegrityError(
                        f"sha256 checksum mismatch for {rel_posix!r}: "
                        f"expected {entry.sha256}, got {digest}"
                    )

                if md_buf is not None:
                    counted = _count_single_file_entries(rel_posix, bytes(md_buf))
                    if counted is not None:
                        kind, delta = counted
                        computed_counts[kind] += delta
                if toml_buf is not None:
                    everos_toml_bytes = bytes(toml_buf)
    except (tarfile.TarError, EOFError) as exc:
        raise ArchiveIntegrityError(
            f"corrupt or unreadable tar archive: {exc}"
        ) from exc

    if manifest is None:
        raise ArchiveIntegrityError(f"archive is missing {MANIFEST_FILENAME}")

    missing = sorted(set(manifest_map) - seen_data_files)
    if missing:
        raise ArchiveIntegrityError(
            f"archive file list does not match manifest (missing={missing[:5]})"
        )

    if computed_counts != manifest.entry_counts:
        raise ArchiveIntegrityError(
            f"entry_counts mismatch: manifest={manifest.entry_counts}, "
            f"computed={computed_counts}"
        )

    if staging_resolved is not None:
        materialized = sum(len(files) for _, _, files in os.walk(staging_resolved))
        if materialized != len(manifest_map):
            raise ArchiveIntegrityError(
                "staged file count mismatch on target filesystem: "
                f"expected={len(manifest_map)}, actual={materialized}"
            )

    warnings = _collect_portability_warnings(
        manifest_map.keys(), everos_toml_bytes=everos_toml_bytes
    )

    return ArchiveVerifyResult(
        archive_path=resolved,
        manifest=manifest,
        file_count=len(manifest.files),
        total_bytes=total_declared,
        entry_counts=dict(manifest.entry_counts),
        warnings=warnings,
    )


def verify_archive(archive_path: Path) -> ArchiveVerifyResult:
    """Verify checksums, layout, and entry counts without modifying any root."""
    return _stream_archive(archive_path, staging_dir=None)


def _remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def assert_no_interrupted_import(target_root: MemoryRoot) -> None:
    """Refuse a root left by a killed archive import before any emptiness check."""
    marker = target_root.tmp_dir / _ARCHIVE_IMPORT_MARKER
    if marker.exists():
        raise ArchiveIntegrityError(
            "a previous archive import did not finish; recovery material is "
            f"under {target_root.tmp_dir}. Inspect it and remove the marker only "
            "after restoring or discarding the partial import."
        )


def _commit_staged_root(
    staging_dir: Path,
    target_root: MemoryRoot,
    *,
    preserve_names: frozenset[str] = frozenset(),
) -> None:
    """Swap ``staging_dir`` children into ``target_root`` with exact rollback.

    Both ``staging_dir`` and ``backup_dir`` live inside ``<target_root>/.tmp/``,
    so every ``os.replace`` stays on the target root's own filesystem (including
    container volume mount points). On mid-swap failure, only entries actually
    moved from staging are removed and only entries actually moved to backup are
    moved back. Unmoved entries in ``target_root`` are never touched, and any
    backup entries that cannot be restored are retained for recovery.
    """
    root_dir = target_root.root
    tmp_dir = target_root.tmp_dir
    tmp_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(prefix=_ARCHIVE_BACKUP_PREFIX, dir=tmp_dir))
    marker = tmp_dir / _ARCHIVE_IMPORT_MARKER
    marker.write_text(
        json.dumps(
            {
                "backup": str(backup_dir),
                "staging": str(staging_dir),
                "started_at": to_iso_format(get_utc_now()),
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    skip_top = preserve_names | _MOUNT_OR_RUNTIME_ENTRIES | {".tmp"}
    moved_to_backup: list[str] = []
    moved_from_staging: list[str] = []

    try:
        for child in sorted(root_dir.iterdir()):
            if child.name in skip_top:
                continue
            os.replace(child, backup_dir / child.name)
            moved_to_backup.append(child.name)

        for staged_child in sorted(staging_dir.iterdir()):
            os.replace(staged_child, root_dir / staged_child.name)
            moved_from_staging.append(staged_child.name)
    except BaseException as exc:
        rollback_error: OSError | None = None
        for name in reversed(moved_from_staging):
            placed = root_dir / name
            try:
                os.replace(placed, staging_dir / name)
            except OSError:
                try:
                    _remove_path(placed)
                except OSError as error:
                    rollback_error = rollback_error or error
        for name in reversed(moved_to_backup):
            try:
                os.replace(backup_dir / name, root_dir / name)
            except OSError as error:
                rollback_error = rollback_error or error
        if rollback_error is not None:
            raise ArchiveIntegrityError(
                f"failed to replace target memory root: {exc}. "
                f"Rollback incomplete: {rollback_error}. "
                f"Recovery backup retained at {backup_dir}"
            ) from exc
        # Remove the marker first: if this fails, the backup must remain so
        # the recovery message still points at real material.
        marker.unlink(missing_ok=True)
        shutil.rmtree(backup_dir, ignore_errors=True)
        if isinstance(exc, OSError) and not isinstance(exc, DomainError):
            raise ArchiveIntegrityError(
                f"failed to replace target memory root (rolled back cleanly): {exc}"
            ) from exc
        raise

    # Remove the marker first: a crash before the backup cleanup leaves a
    # stray backup, never a marker without its recovery material.
    marker.unlink(missing_ok=True)
    shutil.rmtree(backup_dir, ignore_errors=True)
    # Keep recovery backups from earlier failed swaps.
    for tmp_entry in list(tmp_dir.iterdir()):
        if tmp_entry.name != staging_dir.name and not tmp_entry.name.startswith(
            _ARCHIVE_BACKUP_PREFIX
        ):
            _remove_path(tmp_entry)


def _prune_empty_dir(path: Path) -> None:
    try:
        if path.is_dir() and not path.is_symlink() and not any(path.iterdir()):
            path.rmdir()
    except OSError:
        pass


def extract_archive(
    archive_path: Path,
    target_root: MemoryRoot,
    *,
    force: bool = False,
    preserve_names: frozenset[str] = frozenset(),
) -> tuple[ArchiveVerifyResult, int, dict[str, int]]:
    """Stream-verify and extract a portable archive into ``target_root``.

    Streams and verifies the archive once directly into ``<target_root>/.tmp/``
    before replacing any existing entry in ``target_root``. When ``target_root``
    is non-empty, extraction fails unless ``force=True``, in which case existing
    contents are swapped out cleanly with rollback protection.

    Returns:
        ``(verify_result, files_restored, restored_entry_counts)``.
    """
    resolved_archive = archive_path.expanduser().resolve()
    if not resolved_archive.exists():
        raise NotFoundError(f"archive does not exist: {resolved_archive}")
    if not resolved_archive.is_file():
        raise ArchiveIntegrityError(f"archive path is not a file: {resolved_archive}")

    marker = target_root.tmp_dir / _ARCHIVE_IMPORT_MARKER
    if marker.exists():
        raise ArchiveIntegrityError(
            "a previous archive import did not finish; recovery material is "
            f"under {target_root.tmp_dir}. Inspect it and remove the marker only "
            "after restoring or discarding the partial import."
        )

    if not is_root_empty(target_root, ignore_names=preserve_names) and not force:
        raise ArchiveConflictError(
            f"target memory root is not empty (pass --force to overwrite): "
            f"{target_root.root}"
        )

    root_existed = target_root.root.exists()
    tmp_existed = target_root.tmp_dir.exists()
    try:
        target_root.tmp_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(prefix=".archive-stage-", dir=target_root.tmp_dir)
        )
    except OSError as exc:
        raise ArchiveIntegrityError(
            f"cannot create staging directory under {target_root.tmp_dir}: {exc}"
        ) from exc

    committed = False
    try:
        verified = _stream_archive(resolved_archive, staging_dir=staging_dir)
        restored_counts = count_root_entries(MemoryRoot(staging_dir))
        if restored_counts != verified.entry_counts:
            raise ArchiveIntegrityError(
                f"restored entry_counts mismatch after staging: "
                f"expected={verified.entry_counts}, actual={restored_counts}"
            )
        _commit_staged_root(
            staging_dir,
            target_root,
            preserve_names=preserve_names,
        )
        committed = True
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if not tmp_existed or committed:
            _prune_empty_dir(target_root.tmp_dir)
        if not committed and not root_existed:
            _prune_empty_dir(target_root.root)

    return verified, verified.file_count, restored_counts
