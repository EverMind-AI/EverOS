"""Unit tests for :mod:`everos.infra.persistence.archive`.

Pins the portable archive contract (issue #642):
- ``ENTRY_KINDS`` stays in lockstep with :data:`everos.infra.cascade.KIND_REGISTRY`.
- Export packages Markdown and root config, excludes ``.index/``, ``.tmp/``,
  ``.lock``, root dotfiles, and excludes ``.input_log/`` unless opted in.
- Verification rejects corrupt checksums, size mismatches, tampered entry counts,
  missing/extra files, forbidden ``.index/`` or unrequested ``.input_log/`` files,
  symlinks, hardlinks, path traversal, duplicate members, and invalid layout.
- Extraction rejects corrupt archives before any write, refuses non-empty roots
  unless ``force=True``, and replaces cleanly (never merges) with ``force=True``.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath

import pytest

from everos.core.errors import (
    ArchiveConflictError,
    ArchiveIntegrityError,
    InvalidInputError,
    NotFoundError,
)
from everos.infra.cascade import KIND_REGISTRY
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.archive import (
    DATA_PREFIX,
    ENTRY_KINDS,
    MANIFEST_FILENAME,
    export_archive,
    extract_archive,
    verify_archive,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_archive_warns_with_nested_credential_paths_and_preserves_config(
    tmp_path: Path,
) -> None:
    root = MemoryRoot(tmp_path / "root")
    config = """
[llm.extra]
items = [{ password = "synthetic-password" }]
extra_headers = { X-Custom = "synthetic-header" }
[milvus]
token = "synthetic-token"
uri = "https://user:synthetic-url-pass@example.invalid/db?%74oken=synthetic-query"
[observability]
langfuse_secret_key = "synthetic-langfuse"
"""
    _write(root.root / "everos.toml", config)
    archive = tmp_path / "archive.tar.gz"
    exported = export_archive(root, archive, everos_version="1.8.0")
    verified = verify_archive(archive)
    for warnings in (exported.warnings, verified.warnings):
        text = "\n".join(warnings)
        assert "synthetic-" not in text
        for path in (
            "llm.extra.items.0.password",
            "llm.extra.extra_headers.X-Custom",
            "milvus.token",
            "milvus.uri",
            "observability.langfuse_secret_key",
        ):
            assert path in text
        assert "keep the archive private" in text
    with tarfile.open(archive) as contents:
        stored = contents.extractfile("data/everos.toml")
        assert stored is not None
        # Byte for byte as on disk: on Windows the file was written with CRLF.
        assert stored.read() == (root.root / "everos.toml").read_bytes()


@pytest.mark.parametrize(
    "config,warning",
    [
        # The `everos init` template's blank key holds nothing to protect.
        ('[llm]\napi_key = ""\n', None),
        ('[milvus]\ntoken = "   "\n', None),
        # Numbers that merely share a word with credentials are not credentials.
        (
            "[boundary_detection]\nhard_token_limit = 65536\n"
            "[memorize]\nsession_lock_timeout_seconds = 30\n",
            None,
        ),
        ('[llm]\napi_key = "synthetic-secret"\n', "llm.api_key"),
        ('[memory]\ntimezone = "UTC"\n', None),
        ('[llm\napi_key = "synthetic-secret"\n', "may contain credentials"),
    ],
)
def test_archive_credential_warning_for_empty_safe_and_invalid_config(
    tmp_path: Path,
    config: str,
    warning: str | None,
) -> None:
    root = MemoryRoot(tmp_path / "root")
    _write(root.root / "everos.toml", config)
    result = export_archive(root, tmp_path / "archive.tar.gz", everos_version="1.8.0")
    text = "\n".join(result.warnings)
    assert "synthetic-secret" not in text
    if warning is None:
        assert not result.warnings
    else:
        assert warning in text


def _seed_root(root_dir: Path) -> MemoryRoot:
    """Seed a root with all 7 kinds, configs, .index, and .input_log."""
    root = MemoryRoot(root_dir)
    _write(root_dir / "everos.toml", "[memory]\ntimezone = 'UTC'\n")
    _write(root_dir / "ome.toml", "# ome\n")
    _write(root_dir / ".env", "OPENAI_API_KEY=secret-do-not-export\n")

    # Derived & runtime files that MUST be excluded.
    _write(root_dir / ".index" / "sqlite" / "system.db", "fake-sqlite")
    _write(root_dir / ".index" / "lancedb" / "episode.lance" / "data", "fake-lance")
    _write(root_dir / ".tmp" / "scratch.tmp", "temp")
    _write(root_dir / ".lock", "")

    scope = root_dir / "default_app" / "default_project"
    # Raw input log (excluded by default, opt-in via include_input_log=True).
    _write(
        scope / ".input_log" / "2026-06-01.jsonl",
        '{"session_id":"s1","messages":[{"role":"user","content":"hi"}]}\n',
    )

    # 1. episode (2 entries in one daily file)
    _write(
        scope / "users" / "u_alice" / "episodes" / "episode-2026-06-01.md",
        "---\n"
        "id: episode_log_u_alice_2026-06-01\n"
        "type: episode_daily\n"
        "schema_version: 1\n"
        "user_id: u_alice\n"
        "track: user\n"
        "date: '2026-06-01'\n"
        "entry_count: 2\n"
        "---\n"
        "<!-- entry:ep_20260601_00000001 -->\n"
        "## ep_20260601_00000001\n\n"
        "**owner_id**: u_alice\n"
        "**session_id**: s1\n"
        "**timestamp**: 2026-06-01T10:00:00+00:00\n\n"
        "### Subject\nCoffee\n\n"
        "### Summary\nAlice prefers pour-over Ethiopian coffee.\n\n"
        "### Content\nAlice mentioned enjoying single-origin Ethiopian pour-over.\n"
        "<!-- /entry:ep_20260601_00000001 -->\n\n"
        "<!-- entry:ep_20260601_00000002 -->\n"
        "## ep_20260601_00000002\n\n"
        "**owner_id**: u_alice\n"
        "**session_id**: s2\n"
        "**timestamp**: 2026-06-01T11:00:00+00:00\n\n"
        "### Subject\nHiking\n\n"
        "### Summary\nAlice hiked Mount Rainier.\n\n"
        "### Content\nAlice completed a day hike near Paradise.\n"
        "<!-- /entry:ep_20260601_00000002 -->\n",
    )

    # 2. atomic_fact (1 entry)
    _write(
        scope / "users" / "u_alice" / ".atomic_facts" / "atomic_fact-2026-06-01.md",
        "---\n"
        "id: atomic_fact_log_u_alice_2026-06-01\n"
        "type: atomic_fact_daily\n"
        "schema_version: 1\n"
        "user_id: u_alice\n"
        "track: user\n"
        "date: '2026-06-01'\n"
        "entry_count: 1\n"
        "---\n"
        "<!-- entry:af_20260601_00000001 -->\n"
        "## af_20260601_00000001\n\n"
        "**owner_id**: u_alice\n"
        "**session_id**: s1\n"
        "**timestamp**: 2026-06-01T10:00:00+00:00\n\n"
        "### Fact\nAlice drinks pour-over coffee.\n"
        "<!-- /entry:af_20260601_00000001 -->\n",
    )

    # 3. user_profile (1 entry)
    _write(
        scope / "users" / "u_alice" / "user.md",
        "---\n"
        "id: profile_u_alice\n"
        "type: user_profile\n"
        "schema_version: 1\n"
        "user_id: u_alice\n"
        "track: user\n"
        "summary: Coffee and hiking enthusiast.\n"
        "explicit_info: []\n"
        "implicit_traits: []\n"
        "profile_timestamp_ms: 1780308000000\n"
        "---\n"
        "Coffee and hiking enthusiast.\n",
    )

    # 4. agent_case (1 entry)
    _write(
        scope / "agents" / "a_ops" / ".cases" / "agent_case-2026-06-01.md",
        "---\n"
        "id: agent_case_log_a_ops_2026-06-01\n"
        "type: agent_case_daily\n"
        "schema_version: 1\n"
        "agent_id: a_ops\n"
        "track: agent\n"
        "date: '2026-06-01'\n"
        "entry_count: 1\n"
        "---\n"
        "<!-- entry:ac_20260601_00000001 -->\n"
        "## ac_20260601_00000001\n\n"
        "**owner_id**: a_ops\n"
        "**session_id**: s3\n"
        "**timestamp**: 2026-06-01T12:00:00+00:00\n"
        "**quality_score**: 0.95\n\n"
        "### TaskIntent\nVerify backups\n\n"
        "### Approach\nCheck SHA-256 digests\n\n"
        "### KeyInsight\nAlways validate before writing.\n"
        "<!-- /entry:ac_20260601_00000001 -->\n",
    )

    # 5. agent_skill (1 entry + sibling reference file)
    _write(
        scope / "agents" / "a_ops" / "skills" / "skill_backup" / "SKILL.md",
        "---\n"
        "id: skill_a_ops_backup\n"
        "type: agent_skill\n"
        "schema_version: 1\n"
        "agent_id: a_ops\n"
        "track: agent\n"
        "name: backup\n"
        "description: Export and verify memory archives.\n"
        "confidence: 0.9\n"
        "maturity_score: 0.8\n"
        "---\n"
        "Run everos export and everos verify.\n",
    )
    _write(
        scope
        / "agents"
        / "a_ops"
        / "skills"
        / "skill_backup"
        / "references"
        / "notes.md",
        "Keep archives off-host.\n",
    )

    # 6 & 7. knowledge_document (1) + knowledge_topic (1) + taxonomy
    _write(scope / "knowledge" / ".taxonomy.md", "# Taxonomy\n")
    _write(
        scope / "knowledge" / "ops" / "runbook" / "index.md",
        "---\n"
        "id: doc_runbook\n"
        "type: knowledge_document\n"
        "schema_version: 1\n"
        "doc_id: doc_runbook\n"
        "category_id: ops\n"
        "title: Runbook\n"
        "---\n"
        "Operations runbook summary.\n",
    )
    _write(
        scope / "knowledge" / "ops" / "runbook" / "01_backup.md",
        "---\n"
        "id: node_backup_1\n"
        "type: knowledge_topic\n"
        "schema_version: 1\n"
        "node_id: node_backup_1\n"
        "doc_id: doc_runbook\n"
        "category_id: ops\n"
        "topic_index: 1\n"
        "topic_name: Backup Procedure\n"
        "topic_path: Runbook > Backup Procedure\n"
        "summary: How to export and verify EverOS archives.\n"
        "depth: 1\n"
        "---\n"
        "Export with everos export and verify checksums.\n",
    )
    return root


def _rewrite_tar(
    source: Path,
    dest: Path,
    transform: Callable[[dict[str, bytes]], None],
    *,
    tar_format: int = tarfile.PAX_FORMAT,
) -> None:
    """Copy ``source`` tar.gz to ``dest`` applying ``transform(members_dict)``."""
    members: dict[str, bytes] = {}
    with tarfile.open(source, "r:gz") as src:
        for info in src.getmembers():
            if info.isfile():
                extracted = src.extractfile(info)
                assert extracted is not None
                members[info.name] = extracted.read()
    transform(members)
    ordered_names = ([MANIFEST_FILENAME] if MANIFEST_FILENAME in members else []) + [
        name for name in members if name != MANIFEST_FILENAME
    ]
    with tarfile.open(dest, "w:gz", format=tar_format) as out:
        for name in ordered_names:
            data = members[name]
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))


def test_entry_kinds_match_cascade_kind_registry() -> None:
    """Archive kind list stays in lockstep with cascade's KIND_REGISTRY."""
    assert set(ENTRY_KINDS) == {spec.name for spec in KIND_REGISTRY}


def test_export_excludes_index_runtime_env_and_input_log_by_default(
    tmp_path: Path,
) -> None:
    root = _seed_root(tmp_path / "src_root")
    out = tmp_path / "backup.tar.gz"

    exported = export_archive(root, out, everos_version="1.8.0")
    assert exported.archive_path == out.resolve()
    assert exported.manifest.everos_version == "1.8.0"
    assert exported.manifest.includes_input_log is False

    paths = {entry.path for entry in exported.manifest.files}
    assert "everos.toml" in paths
    assert "ome.toml" in paths
    assert ".env" not in paths
    assert not any(p.startswith(".index/") for p in paths)
    assert not any(p.startswith(".tmp/") for p in paths)
    assert ".lock" not in paths
    assert not any(".input_log" in p for p in paths)
    assert (
        "default_app/default_project/agents/a_ops/skills/skill_backup/"
        "references/notes.md" in paths
    )
    assert "default_app/default_project/knowledge/.taxonomy.md" in paths

    assert exported.manifest.entry_counts == {
        "episode": 2,
        "atomic_fact": 1,
        "agent_case": 1,
        "agent_skill": 1,
        "user_profile": 1,
        "knowledge_document": 1,
        "knowledge_topic": 1,
    }

    verified = verify_archive(out)
    assert verified.entry_counts == exported.manifest.entry_counts
    assert verified.file_count == exported.file_count


def _drift_on_second_read(
    monkeypatch: pytest.MonkeyPatch, target: Path, replacement: str
) -> None:
    """Replace ``target`` after the manifest pass and before the tar pass."""
    real_open = Path.open
    reads = 0

    def tracking_open(self: Path, mode: str = "r", *args: object, **kwargs: object):
        nonlocal reads
        if self == target and "r" in mode:
            reads += 1
            if reads == 2:
                target.write_text(replacement, encoding="utf-8")
        return real_open(self, mode, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", tracking_open)


def test_export_rejects_same_size_source_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _seed_root(tmp_path / "src_root")
    target = root.root / "everos.toml"
    original = target.read_text(encoding="utf-8")
    replacement = original.replace("'UTC'", "'GMT'")
    assert len(replacement) == len(original)

    out = tmp_path / "backup.tar.gz"
    _drift_on_second_read(monkeypatch, target, replacement)

    with pytest.raises(ArchiveIntegrityError, match="sha256"):
        export_archive(root, out, everos_version="1.8.0")

    assert not out.exists()
    assert not list(tmp_path.glob(".everos-export-*.tmp"))


def test_failed_export_preserves_existing_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _seed_root(tmp_path / "src_root")
    target = root.root / "everos.toml"
    original = target.read_text(encoding="utf-8")
    out = tmp_path / "backup.tar.gz"
    export_archive(root, out, everos_version="1.8.0")
    before = out.read_bytes()

    _drift_on_second_read(monkeypatch, target, original.replace("'UTC'", "'GMT'"))
    with pytest.raises(ArchiveIntegrityError, match="sha256"):
        export_archive(root, out, everos_version="1.8.0", force=True)
    monkeypatch.undo()

    assert out.read_bytes() == before
    verify_archive(out)
    assert not list(tmp_path.glob(".everos-export-*.tmp"))


def test_export_rejects_source_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _seed_root(tmp_path / "src_root")
    target = root.root / "everos.toml"
    out = tmp_path / "backup.tar.gz"

    _drift_on_second_read(monkeypatch, target, "[memory]\n")

    with pytest.raises(ArchiveIntegrityError, match="changed during export"):
        export_archive(root, out, everos_version="1.8.0")

    assert not out.exists()
    assert not list(tmp_path.glob(".everos-export-*.tmp"))


def test_export_rejects_source_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _seed_root(tmp_path / "src_root")
    target = root.root / "everos.toml"
    original = target.read_text(encoding="utf-8")
    out = tmp_path / "backup.tar.gz"

    _drift_on_second_read(monkeypatch, target, original + "# grew\n")

    with pytest.raises(ArchiveIntegrityError, match="changed during export"):
        export_archive(root, out, everos_version="1.8.0")

    assert not out.exists()
    assert not list(tmp_path.glob(".everos-export-*.tmp"))


def test_unchanged_export_still_verifies(tmp_path: Path) -> None:
    root = _seed_root(tmp_path / "src_root")
    out = tmp_path / "backup.tar.gz"

    exported = export_archive(root, out, everos_version="1.8.0")

    verified = verify_archive(out)
    assert verified.manifest == exported.manifest
    assert verified.file_count == exported.file_count


def test_export_includes_input_log_when_opted_in(tmp_path: Path) -> None:
    root = _seed_root(tmp_path / "src_root")
    out = tmp_path / "with_log.tar.gz"

    exported = export_archive(root, out, everos_version="1.8.0", include_input_log=True)
    assert exported.manifest.includes_input_log is True
    paths = {entry.path for entry in exported.manifest.files}
    assert "default_app/default_project/.input_log/2026-06-01.jsonl" in paths

    verified = verify_archive(out)
    assert verified.manifest.includes_input_log is True


def _fail_scandir(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
    """Make ``os.scandir`` raise PermissionError for the given directories."""
    import os

    from everos.infra.persistence import archive as archive_mod

    targets = {path for path in paths}
    real_scandir = os.scandir

    def failing(path: object) -> object:
        if Path(path) in targets:  # type: ignore[arg-type]
            raise PermissionError("permission denied")
        return real_scandir(path)  # type: ignore[arg-type]

    monkeypatch.setattr(archive_mod.os, "scandir", failing)


def test_export_aborts_on_unreadable_source_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from everos.core.errors import ArchiveIntegrityError

    root = _seed_root(tmp_path / "src_root")
    episodes = (
        root.root / "default_app" / "default_project" / "users" / "u_alice" / "episodes"
    )
    out = tmp_path / "backup.tar.gz"
    _fail_scandir(monkeypatch, episodes)

    with pytest.raises(
        ArchiveIntegrityError, match="cannot enumerate source directory"
    ):
        export_archive(root, out, everos_version="1.8.0")

    assert not out.exists()


def test_export_aborts_on_directory_classification_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from everos.core.errors import ArchiveIntegrityError
    from everos.infra.persistence import archive as archive_mod

    root = _seed_root(tmp_path / "src_root")
    owner_dir = root.root / "default_app" / "default_project" / "users" / "u_alice"
    episodes = owner_dir / "episodes"
    real_scandir = os.scandir

    class _BadEntry:
        name = "episodes"
        path = str(episodes)

        def is_symlink(self) -> bool:
            return False

        def is_dir(self, *, follow_symlinks: bool = False) -> bool:
            raise PermissionError("classification failed")

    class _Scan:
        def __enter__(self) -> Iterator[_BadEntry]:
            return iter([_BadEntry()])

        def __exit__(self, *exc: object) -> bool:
            return False

    def fail_on_owner(path: object) -> object:
        if Path(path) == owner_dir:  # type: ignore[arg-type]
            return _Scan()
        return real_scandir(path)  # type: ignore[arg-type]

    monkeypatch.setattr(archive_mod.os, "scandir", fail_on_owner)
    out = tmp_path / "backup.tar.gz"

    with pytest.raises(ArchiveIntegrityError, match="cannot classify source entry"):
        export_archive(root, out, everos_version="1.8.0")

    assert not out.exists()


def test_export_preserves_previous_archive_on_scan_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from everos.core.errors import ArchiveIntegrityError

    root = _seed_root(tmp_path / "src_root")
    out = tmp_path / "backup.tar.gz"
    export_archive(root, out, everos_version="1.8.0")
    before = out.read_bytes()
    episodes = (
        root.root / "default_app" / "default_project" / "users" / "u_alice" / "episodes"
    )
    _fail_scandir(monkeypatch, episodes)

    with pytest.raises(
        ArchiveIntegrityError, match="cannot enumerate source directory"
    ):
        export_archive(root, out, everos_version="1.8.0", force=True)
    monkeypatch.undo()

    assert out.read_bytes() == before
    verify_archive(out)
    assert not list(tmp_path.glob(".everos-export-*.tmp"))


def test_export_still_skips_excluded_runtime_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    root = _seed_root(tmp_path / "src_root")
    scope = root.root / "default_app" / "default_project"
    excluded = {root.root / ".index", root.root / ".tmp", scope / ".input_log"}
    real_scandir = os.scandir

    def fail_excluded(path: object) -> object:
        if Path(path) in excluded:  # type: ignore[arg-type]
            raise AssertionError(f"excluded directory was scanned: {path}")
        return real_scandir(path)  # type: ignore[arg-type]

    from everos.infra.persistence import archive as archive_mod

    monkeypatch.setattr(archive_mod.os, "scandir", fail_excluded)
    out = tmp_path / "backup.tar.gz"

    export_archive(root, out, everos_version="1.8.0")

    verified = verify_archive(out)
    assert verified.file_count > 0


def test_count_root_entries_aborts_on_unreadable_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from everos.core.errors import ArchiveIntegrityError
    from everos.infra.persistence.archive import count_root_entries

    root = _seed_root(tmp_path / "src_root")
    episodes = (
        root.root / "default_app" / "default_project" / "users" / "u_alice" / "episodes"
    )
    _fail_scandir(monkeypatch, episodes)

    with pytest.raises(
        ArchiveIntegrityError, match="cannot enumerate source directory"
    ):
        count_root_entries(root)


def test_export_guards_conflict_missing_root_and_output_inside_root(
    tmp_path: Path,
) -> None:
    root = _seed_root(tmp_path / "src_root")
    out = tmp_path / "backup.tar.gz"

    export_archive(root, out, everos_version="1.8.0")
    with pytest.raises(ArchiveConflictError, match="already exists"):
        export_archive(root, out, everos_version="1.8.0")

    # Overwrite succeeds with force=True.
    export_archive(root, out, everos_version="1.8.0", force=True)

    # Output inside source root is rejected.
    with pytest.raises(InvalidInputError, match="inside the memory root"):
        export_archive(root, root.root / "inside.tar.gz", everos_version="1.8.0")

    # Missing root fails with NotFoundError.
    with pytest.raises(NotFoundError, match="does not exist"):
        export_archive(
            MemoryRoot(tmp_path / "missing_root"),
            out,
            everos_version="1.8.0",
            force=True,
        )


def test_verify_rejects_corrupt_checksum_and_extract_does_not_write(
    tmp_path: Path,
) -> None:
    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    corrupt = tmp_path / "corrupt.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    def tamper_manifest(members: dict[str, bytes]) -> None:
        manifest = json.loads(members[MANIFEST_FILENAME].decode("utf-8"))
        manifest["files"][0]["sha256"] = "0" * 64
        members[MANIFEST_FILENAME] = json.dumps(manifest).encode("utf-8")

    _rewrite_tar(good, corrupt, tamper_manifest)

    with pytest.raises(ArchiveIntegrityError, match="sha256 checksum mismatch"):
        verify_archive(corrupt)

    target_dir = tmp_path / "untouched_target"
    with pytest.raises(ArchiveIntegrityError, match="sha256 checksum mismatch"):
        extract_archive(corrupt, MemoryRoot(target_dir))
    assert not target_dir.exists()


def test_verify_rejects_tampered_entry_counts_extra_file_and_index_path(
    tmp_path: Path,
) -> None:
    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    # 1. Tampered entry count.
    bad_counts = tmp_path / "bad_counts.tar.gz"

    def tamper_counts(members: dict[str, bytes]) -> None:
        manifest = json.loads(members[MANIFEST_FILENAME].decode("utf-8"))
        manifest["entry_counts"]["episode"] = 99
        members[MANIFEST_FILENAME] = json.dumps(manifest).encode("utf-8")

    _rewrite_tar(good, bad_counts, tamper_counts)
    with pytest.raises(ArchiveIntegrityError, match="entry_counts mismatch"):
        verify_archive(bad_counts)

    # 2. Extra unmanifested file inside data/.
    extra_file = tmp_path / "extra.tar.gz"

    def add_extra(members: dict[str, bytes]) -> None:
        members[f"{DATA_PREFIX}default_app/default_project/extra.md"] = b"stray"

    _rewrite_tar(good, extra_file, add_extra)
    with pytest.raises(ArchiveIntegrityError, match="does not match manifest"):
        verify_archive(extra_file)

    # 3. Forbidden .index/ member.
    with_index = tmp_path / "with_index.tar.gz"

    def add_index(members: dict[str, bytes]) -> None:
        members[f"{DATA_PREFIX}.index/sqlite/system.db"] = b"db"

    _rewrite_tar(good, with_index, add_index)
    with pytest.raises(ArchiveIntegrityError, match="not allowed in archive"):
        verify_archive(with_index)


def test_verify_rejects_traversal_and_symlink_members(tmp_path: Path) -> None:
    traversal = tmp_path / "traversal.tar.gz"
    with tarfile.open(traversal, "w:gz") as tar:
        info = tarfile.TarInfo(name="data/../escape.txt")
        data = b"boom"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ArchiveIntegrityError, match="path traversal"):
        verify_archive(traversal)

    symlink_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(symlink_tar, "w:gz") as tar:
        info = tarfile.TarInfo(name="data/everos.toml")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(ArchiveIntegrityError, match="link member not allowed"):
        verify_archive(symlink_tar)


def test_extract_refuses_non_empty_root_and_replaces_with_force(
    tmp_path: Path,
) -> None:
    root = _seed_root(tmp_path / "src_root")
    archive = tmp_path / "backup.tar.gz"
    export_archive(root, archive, everos_version="1.8.0")

    target_dir = tmp_path / "target_root"
    _write(target_dir / "existing_app" / "p1" / "stale.md", "stale content")

    with pytest.raises(ArchiveConflictError, match="not empty"):
        extract_archive(archive, MemoryRoot(target_dir), force=False)
    assert (target_dir / "existing_app" / "p1" / "stale.md").exists()

    # With force=True, existing contents are replaced cleanly (not merged).
    verified, files_restored, counts = extract_archive(
        archive, MemoryRoot(target_dir), force=True
    )
    assert files_restored == verified.file_count
    assert counts == verified.entry_counts
    assert not (target_dir / "existing_app").exists()
    assert (target_dir / "everos.toml").is_file()


def _add_manifest_file(
    members: dict[str, bytes], rel_posix: str, payload: bytes
) -> None:
    """Insert a data member and matching manifest entry (with valid sha256)."""
    import hashlib

    members[f"{DATA_PREFIX}{rel_posix}"] = payload
    manifest = json.loads(members[MANIFEST_FILENAME].decode("utf-8"))
    manifest["files"].append(
        {
            "path": rel_posix,
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    )
    manifest["files"].sort(key=lambda item: item["path"])
    members[MANIFEST_FILENAME] = json.dumps(manifest).encode("utf-8")


def test_verify_warns_on_case_collision_and_extract_rejects_on_colliding_fs(
    tmp_path: Path,
) -> None:
    """Case-colliding files warn on verify and fail staging on case-insensitive FS."""
    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    colliding = tmp_path / "case_collision.tar.gz"

    def add_case_collision(members: dict[str, bytes]) -> None:
        base = "default_app/default_project/agents/a_ops/skills/skill_backup/references"
        _add_manifest_file(members, f"{base}/Notes.md", b"Upper-case variant\n")

    _rewrite_tar(good, colliding, add_case_collision)

    verified = verify_archive(colliding)
    assert any("collide" in warning for warning in verified.warnings)

    probe_dir = tmp_path / "case_probe"
    (probe_dir / "Upper").mkdir(parents=True)
    if (probe_dir / "upper").exists():
        target_dir = tmp_path / "existing_root"
        sentinel = target_dir / "existing_app" / "p1" / "keep.md"
        _write(sentinel, "do not lose me")

        with pytest.raises(ArchiveIntegrityError, match="collision"):
            extract_archive(colliding, MemoryRoot(target_dir), force=True)
        assert sentinel.read_text(encoding="utf-8") == "do not lose me"


@pytest.mark.parametrize(
    ("bad_name", "match"),
    [
        ("CON.md", "Windows-reserved"),
        ("nul.txt", "Windows-reserved"),
        ("bad:name.md", "Windows-forbidden"),
        ("trailing_dot.", "trailing space or dot"),
    ],
)
def test_windows_target_rejects_unrepresentable_segments_without_clearing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_name: str, match: str
) -> None:
    """Verify warns on non-Windows names; Windows target rejects safely."""
    from everos.infra.persistence import archive as archive_mod

    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    bad_archive = tmp_path / f"bad_{bad_name.replace(':', '_')}.tar.gz"

    def add_bad_member(members: dict[str, bytes]) -> None:
        base = "default_app/default_project/agents/a_ops/skills/skill_backup/references"
        _add_manifest_file(members, f"{base}/{bad_name}", b"payload\n")

    _rewrite_tar(good, bad_archive, add_bad_member)

    verified = verify_archive(bad_archive)
    assert any(match in warning for warning in verified.warnings)

    monkeypatch.setattr(archive_mod, "_WINDOWS", True)
    target_dir = tmp_path / "existing_root"
    sentinel = target_dir / "existing_app" / "p1" / "keep.md"
    _write(sentinel, "still intact")

    with pytest.raises(ArchiveIntegrityError, match=match):
        archive_mod.extract_archive(bad_archive, MemoryRoot(target_dir), force=True)
    assert sentinel.read_text(encoding="utf-8") == "still intact"


def test_windows_import_lists_every_incompatible_path_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from everos.infra.persistence import archive as archive_mod

    source = _seed_root(tmp_path / "source")
    original = tmp_path / "original.tar.gz"
    export_archive(source, original, everos_version="1.8.0")
    archive = tmp_path / "nonportable.tar.gz"
    project = "default_app/default_project"
    bad_paths = (
        f"{project}/agents/a_ops/skills/skill_Deploy_the_app./references/notes.md",
        f"{project}/users/aux/notes.txt",
    )

    def add_bad_members(members: dict[str, bytes]) -> None:
        for path in bad_paths:
            _add_manifest_file(members, path, b"portable test payload")

    _rewrite_tar(original, archive, add_bad_members)
    warnings = verify_archive(archive).warnings
    assert all(any(path in warning for warning in warnings) for path in bad_paths)

    target = MemoryRoot(tmp_path / "existing_root")
    sentinel = target.root / "existing_app" / "keep.md"
    _write(sentinel, "still intact")
    open_staged_file = Mock(wraps=archive_mod._open_staged_file)
    monkeypatch.setattr(archive_mod, "_open_staged_file", open_staged_file)
    monkeypatch.setattr(archive_mod, "_WINDOWS", True)

    with pytest.raises(
        ArchiveIntegrityError, match="cannot be materialized on Windows"
    ) as error:
        extract_archive(archive, target, force=True)
    message = str(error.value)
    assert all(path in message for path in bad_paths)
    assert "trailing space or dot" in message
    assert "Windows-reserved device name" in message
    open_staged_file.assert_not_called()
    assert sentinel.read_text(encoding="utf-8") == "still intact"


def test_export_allows_valid_everos_posix_names_with_warnings(tmp_path: Path) -> None:
    """EverOS-valid POSIX names (trailing dot, aux, con.smith@...) export."""
    import os

    root_dir = tmp_path / "everos_valid_names"
    _seed_root(root_dir)
    _write(
        root_dir / "everos.toml",
        '[memory]\ntimezone = "UTC"\n[embedding]\napi_key = "sk-inline-secret"\n',
    )

    if os.name != "nt":
        scope = root_dir / "default_app" / "default_project"
        _write(
            scope
            / "agents"
            / "a_ops"
            / "skills"
            / "skill_Deploy_the_app."
            / "SKILL.md",
            "---\n"
            "id: skill_a_ops_deploy\n"
            "type: agent_skill\n"
            "schema_version: 1\n"
            "agent_id: a_ops\n"
            "track: agent\n"
            "name: Deploy the app.\n"
            "description: Deploy workflow.\n"
            "confidence: 0.9\n"
            "maturity_score: 0.8\n"
            "---\n"
            "Deploy steps.\n",
        )
        for uid in ("aux", "con.smith@example.com"):
            _write(
                scope / "users" / uid / "user.md",
                "---\n"
                f"id: profile_{uid}\n"
                "type: user_profile\n"
                "schema_version: 1\n"
                f"user_id: {uid}\n"
                "track: user\n"
                "confidence: 0.9\n"
                "---\n"
                f"Profile for {uid}.\n",
            )

    archive_path = tmp_path / "valid_names.tar.gz"
    exported = export_archive(
        MemoryRoot(root_dir), archive_path, everos_version="1.8.0"
    )
    assert any("api_key" in w for w in exported.warnings)
    if os.name != "nt":
        assert any("skill_Deploy_the_app." in w for w in exported.warnings)
        assert any("aux" in w for w in exported.warnings)
        assert any("con.smith@example.com" in w for w in exported.warnings)

        verified = verify_archive(archive_path)
        assert verified.entry_counts["agent_skill"] == 2
        assert verified.entry_counts["user_profile"] == 3

        restored_dir = tmp_path / "restored_posix"
        _, _, restored_counts = extract_archive(
            archive_path, MemoryRoot(restored_dir), force=False
        )
        assert restored_counts == verified.entry_counts


def test_extract_force_preserves_existing_root_on_staging_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If staging fails on the target filesystem, the existing root is untouched."""
    from everos.infra.persistence import archive as archive_mod

    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    target_dir = tmp_path / "existing_root"
    sentinel = target_dir / "existing_app" / "p1" / "keep.md"
    _write(sentinel, "precious data")

    original_open = Path.open

    def failing_open(self: Path, mode: str = "r", *args: object, **kwargs: object):
        if mode == "xb" and self.name == "notes.md":
            raise OSError("simulated filesystem error")
        return original_open(self, mode, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(ArchiveIntegrityError, match="cannot materialize"):
        archive_mod.extract_archive(good, MemoryRoot(target_dir), force=True)

    assert sentinel.read_text(encoding="utf-8") == "precious data"
    assert not (target_dir / ".tmp").exists()


def test_extract_force_preserves_existing_root_on_staging_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Target-filesystem FileExistsError during staging leaves existing root intact."""
    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    target_dir = tmp_path / "existing_root"
    sentinel = target_dir / "existing_app" / "p1" / "keep.md"
    _write(sentinel, "keep intact")

    original_open = Path.open

    def colliding_open(self: Path, mode: str = "r", *args: object, **kwargs: object):
        if mode == "xb" and self.name == "notes.md":
            raise FileExistsError("simulated Unicode/case collision")
        return original_open(self, mode, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", colliding_open)
    with pytest.raises(ArchiveIntegrityError, match="target filesystem path collision"):
        extract_archive(good, MemoryRoot(target_dir), force=True)

    assert sentinel.read_text(encoding="utf-8") == "keep intact"
    assert not (target_dir / ".tmp").exists()


@pytest.mark.parametrize(
    ("path_a", "path_b"),
    [
        (
            "Sales/default_project/users/alice/notes.md",
            "sales/default_project/users/bob/notes.md",
        ),
        (
            "default_app/Alpha/users/alice/notes.md",
            "default_app/alpha/users/bob/notes.md",
        ),
        (
            "caf\u00e9/default_project/users/alice/notes.md",
            "cafe\u0301/default_project/users/bob/notes.md",
        ),
    ],
)
def test_directory_aliases_warn_on_verify_and_fail_staging_when_fs_merges(
    tmp_path: Path, path_a: str, path_b: str
) -> None:
    """Directory aliases warn on verify and fail staging when target FS merges them."""
    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    aliased = tmp_path / "dir_alias.tar.gz"

    def add_aliased_dirs(members: dict[str, bytes]) -> None:
        _add_manifest_file(members, path_a, b"alice notes\n")
        _add_manifest_file(members, path_b, b"bob notes\n")

    _rewrite_tar(good, aliased, add_aliased_dirs)

    verified = verify_archive(aliased)
    assert any("directory paths collide" in w for w in verified.warnings)

    probe = tmp_path / "alias_probe"
    (probe / PurePosixPath(path_a).parts[0]).mkdir(parents=True)
    second_first_part = PurePosixPath(path_b).parts[0]
    first_merges = (probe / second_first_part).exists() and (
        PurePosixPath(path_a).parts[0] != second_first_part
    )
    probe2 = tmp_path / "alias_probe2"
    (probe2 / "Alpha").mkdir(parents=True)
    case_insensitive = (probe2 / "alpha").exists()

    if first_merges or (case_insensitive and path_a.lower() == path_b.lower()):
        target_dir = tmp_path / "existing_root"
        sentinel = target_dir / "existing_app" / "p1" / "keep.md"
        _write(sentinel, "keep scope intact")

        with pytest.raises(ArchiveIntegrityError, match="merges distinct archive"):
            extract_archive(aliased, MemoryRoot(target_dir), force=True)
        assert sentinel.read_text(encoding="utf-8") == "keep scope intact"


def test_archive_bounds_reject_missing_manifest_and_oversized_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Header-only bombs and size/count limit violations fail before payload reads."""
    from everos.infra.persistence import archive as archive_mod

    # 1. Tar header declaring a 1 GiB member with no manifest.json first:
    # rejected immediately at the first header without reading payload bytes.
    header_bomb = tmp_path / "header_bomb.tar.gz"
    with GzipRawTarWithoutManifest(header_bomb, declared_size=1024**3):
        pass
    with pytest.raises(ArchiveIntegrityError, match="first file member"):
        verify_archive(header_bomb)

    # 2. Enforce MAX_SINGLE_FILE_BYTES, MAX_TOTAL_ARCHIVE_BYTES, and MAX_ARCHIVE_FILES.
    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    monkeypatch.setattr(archive_mod, "MAX_ARCHIVE_FILES", 2)
    with pytest.raises(ArchiveIntegrityError, match="exceeding limit"):
        verify_archive(good)
    monkeypatch.undo()

    monkeypatch.setattr(archive_mod, "MAX_SINGLE_FILE_BYTES", 10)
    with pytest.raises(ArchiveIntegrityError, match="per-file limit"):
        verify_archive(good)
    monkeypatch.undo()

    monkeypatch.setattr(archive_mod, "MAX_TOTAL_ARCHIVE_BYTES", 50)
    with pytest.raises(ArchiveIntegrityError, match="archive limit"):
        verify_archive(good)
    monkeypatch.undo()

    monkeypatch.setattr(archive_mod, "MAX_MANIFEST_BYTES", 16)
    with pytest.raises(ArchiveIntegrityError, match=r"manifest\.json size"):
        verify_archive(good)


@pytest.mark.parametrize(
    "tar_format", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT], ids=["pax", "gnu"]
)
def test_verify_and_extract_bound_long_path_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tar_format: int
) -> None:
    """A normal long path round-trips and obeys the metadata read budget."""
    from everos.infra.persistence import archive as archive_mod

    source = _seed_root(tmp_path / "source")
    original = tmp_path / "original.tar.gz"
    export_archive(source, original, everos_version="1.8.0")
    # Cross tar's name field without exhausting a Windows staging path under tmp_path.
    path = f"default_app/default_project/{'memo-' * 15}.txt"
    assert len(path.encode("utf-8")) > tarfile.LENGTH_NAME
    extended = tmp_path / "long-path.tar.gz"
    _rewrite_tar(
        original,
        extended,
        lambda members: _add_manifest_file(members, path, b"normal long-path memo"),
        tar_format=tar_format,
    )

    target = MemoryRoot(tmp_path / "target")
    verified = verify_archive(extended)
    assert any(entry.path == path for entry in verified.manifest.files)
    extract_archive(extended, target)
    assert (target.root / path).read_text(encoding="utf-8") == "normal long-path memo"

    with monkeypatch.context() as limited:
        limited.setattr(archive_mod, "_MAX_TAR_EXTENSION_BYTES", 64)
        with pytest.raises(ArchiveIntegrityError, match="tar extended header size"):
            verify_archive(extended)
        with pytest.raises(ArchiveIntegrityError, match="tar extended header size"):
            extract_archive(extended, target, force=True)
    assert (target.root / path).read_text(encoding="utf-8") == "normal long-path memo"

    monkeypatch.setattr(archive_mod, "_MAX_TOTAL_TAR_EXTENSION_BYTES", 64)
    with pytest.raises(ArchiveIntegrityError, match="total tar extended header limit"):
        verify_archive(extended)


class GzipRawTarWithoutManifest:
    """Write a minimal valid gzip tar stream declaring ``declared_size``."""

    def __init__(self, path: Path, *, declared_size: int) -> None:
        self._path = path
        self._declared_size = declared_size

    def __enter__(self) -> None:
        import gzip

        info = tarfile.TarInfo(name="data/everos.toml")
        info.size = self._declared_size
        header_bytes = info.tobuf()
        with gzip.open(self._path, "wb") as gz:
            gz.write(header_bytes)

    def __exit__(self, *_: object) -> None:
        return None


def test_swap_stays_inside_target_root_and_partial_swap_preserves_all_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Swap stays inside target_root and partial move failure loses nothing."""
    import os

    root = _seed_root(tmp_path / "src_root")
    good = tmp_path / "good.tar.gz"
    export_archive(root, good, everos_version="1.8.0")

    # 1. Every os.replace during extract stays strictly inside target_dir.
    mount_root = tmp_path / "mounted_volume"
    _write(mount_root / "old_a" / "f.txt", "old")
    real_replace = os.replace
    replace_pairs: list[tuple[Path, Path]] = []

    def tracking_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        src_p, dst_p = Path(src).resolve(), Path(dst).resolve()
        replace_pairs.append((src_p, dst_p))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", tracking_replace)
    extract_archive(good, MemoryRoot(mount_root), force=True)
    monkeypatch.undo()

    mount_resolved = mount_root.resolve()
    assert replace_pairs
    for src_p, dst_p in replace_pairs:
        assert src_p.is_relative_to(mount_resolved)
        assert dst_p.is_relative_to(mount_resolved)

    # 2. Fault injection during backup moves (3rd os.replace fails):
    # unmoved children c and d MUST NOT be deleted, and a and b MUST be restored!
    partial_root = tmp_path / "partial_backup_fail"
    for name in ("a", "b", "c", "d"):
        _write(partial_root / name / "keep.txt", f"payload-{name}")

    calls = 0

    def fail_on_third_move(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise PermissionError("simulated move failure on c")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_third_move)
    with pytest.raises(ArchiveIntegrityError, match="rolled back cleanly"):
        extract_archive(good, MemoryRoot(partial_root), force=True)
    monkeypatch.undo()

    for name in ("a", "b", "c", "d"):
        assert (partial_root / name / "keep.txt").read_text(encoding="utf-8") == (
            f"payload-{name}"
        )

    # 3. Fault injection during staged moves into target_root (6th os.replace fails,
    # after a..d moved to backup and 1st staged entry moved in): all a..d restored!
    partial_root2 = tmp_path / "partial_stage_in_fail"
    for name in ("a", "b", "c", "d"):
        _write(partial_root2 / name / "keep.txt", f"payload2-{name}")

    calls2 = 0

    def fail_on_sixth_move(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        nonlocal calls2
        calls2 += 1
        if calls2 == 6:
            raise OSError("simulated failure mid stage-in")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_sixth_move)
    with pytest.raises(ArchiveIntegrityError, match="rolled back cleanly"):
        extract_archive(good, MemoryRoot(partial_root2), force=True)
    monkeypatch.undo()

    for name in ("a", "b", "c", "d"):
        assert (partial_root2 / name / "keep.txt").read_text(encoding="utf-8") == (
            f"payload2-{name}"
        )
    assert not (partial_root2 / "everos.toml").exists()


def test_extract_keeps_backup_when_rollback_cannot_restore_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unrestored originals survive both rollback and a later import."""
    import os

    source = _seed_root(tmp_path / "source")
    archive = tmp_path / "original.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")
    target = MemoryRoot(tmp_path / "target")
    for name in ("a", "b", "c"):
        _write(target.root / name / "keep.txt", name)

    real_replace = os.replace

    def fail_swap_and_restore(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        src_path, dst_path = Path(src), Path(dst)
        if src_path == target.root / "c":
            raise PermissionError("simulated backup move failure")
        if dst_path == target.root / "b":
            raise PermissionError("simulated restore failure")
        real_replace(src, dst)

    with monkeypatch.context() as failures:
        failures.setattr(os, "replace", fail_swap_and_restore)
        with pytest.raises(ArchiveIntegrityError, match="Rollback incomplete") as error:
            extract_archive(archive, target, force=True)

    (backup,) = target.tmp_dir.glob(".archive-backup-*")
    assert str(backup) in str(error.value)
    assert "simulated restore failure" in str(error.value)
    assert (backup / "b/keep.txt").read_text(encoding="utf-8") == "b"
    assert (target.root / "a/keep.txt").read_text(encoding="utf-8") == "a"
    assert (target.root / "c/keep.txt").read_text(encoding="utf-8") == "c"
    assert not list(target.tmp_dir.glob(".archive-stage-*"))

    with pytest.raises(ArchiveIntegrityError, match="did not finish"):
        extract_archive(archive, target, force=True)
    assert (backup / "b/keep.txt").read_text(encoding="utf-8") == "b"


def test_input_log_restored_with_private_permissions_and_runtime_empty_root(
    tmp_path: Path,
) -> None:
    """Restored .input_log is 0700/0600 on POSIX; .lock/.fseventsd are empty."""
    import os
    import stat

    from everos.infra.persistence.archive import is_root_empty

    # 1. Runtime / mount metadata entries do not block non-forced import retries.
    retry_root = tmp_path / "retry_root"
    _write(retry_root / ".lock", "")
    (retry_root / ".fseventsd").mkdir(parents=True)
    (retry_root / "lost+found").mkdir(parents=True)
    (retry_root / ".tmp").mkdir(parents=True)
    assert is_root_empty(MemoryRoot(retry_root)) is True

    # 2. Restored .input_log gets 0700 directory and 0600 files on POSIX (#636).
    src = _seed_root(tmp_path / "src_with_log")
    arc = tmp_path / "with_log.tar.gz"
    export_archive(src, arc, everos_version="1.8.0", include_input_log=True)

    extract_archive(arc, MemoryRoot(retry_root), force=False)
    log_dir = retry_root / "default_app" / "default_project" / ".input_log"
    log_file = log_dir / "2026-06-01.jsonl"
    assert log_file.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(log_file.stat().st_mode) == 0o600


def test_post_staging_count_pass_skips_non_markdown_and_never_calls_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """count_root_entries never calls read_bytes or opens non-Markdown files."""
    from everos.infra.persistence.archive import count_root_entries

    root = _seed_root(tmp_path / "src_root")
    arc = tmp_path / "with_log.tar.gz"
    export_archive(root, arc, everos_version="1.8.0", include_input_log=True)

    # Forbid Path.read_bytes so no whole-root dict[str, bytes] pass can exist.
    def fail_read_bytes(self: Path) -> bytes:
        raise AssertionError(f"unexpected Path.read_bytes() call on {self}")

    opened_for_read: list[str] = []
    real_open = Path.open

    def tracking_open(self: Path, mode: str = "r", *args: object, **kwargs: object):
        if "r" in mode:
            opened_for_read.append(self.name)
        return real_open(self, mode, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)
    monkeypatch.setattr(Path, "open", tracking_open)

    restored = tmp_path / "restored"
    verified, files_restored, restored_counts = extract_archive(
        arc, MemoryRoot(restored), force=False
    )
    assert files_restored == verified.file_count
    assert restored_counts == verified.entry_counts

    # Non-counted files (skill references, configs, input logs) were never read back.
    assert "notes.md" not in opened_for_read
    assert "everos.toml" not in opened_for_read
    assert "ome.toml" not in opened_for_read
    assert "2026-06-01.jsonl" not in opened_for_read

    opened_for_read.clear()
    assert count_root_entries(MemoryRoot(restored)) == verified.entry_counts
    assert "notes.md" not in opened_for_read
    assert "2026-06-01.jsonl" not in opened_for_read


@pytest.mark.parametrize("content", [b'[llm]\napi_key = "unterminated-secret', b"\xff"])
def test_unparseable_config_exports_with_generic_credential_warning(
    tmp_path: Path, content: bytes
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "everos.toml").write_bytes(content)
    output = tmp_path / "archive.tar.gz"
    result = export_archive(MemoryRoot(root), output, everos_version="test")
    assert any(
        "everos.toml may contain credentials" in warning for warning in result.warnings
    )
    assert "unterminated-secret" not in repr(result.warnings)
    with tarfile.open(output) as archive:
        config = archive.extractfile("data/everos.toml")
        assert config is not None
        assert config.read() == content


def test_successful_import_removes_the_in_progress_marker(tmp_path: Path) -> None:
    source = _seed_root(tmp_path / "source")
    archive = tmp_path / "archive.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")
    target = MemoryRoot(tmp_path / "target")

    extract_archive(archive, target, force=True)

    assert not (target.tmp_dir / ".archive-import-in-progress").exists()


def test_interrupted_import_marker_refuses_a_retry(tmp_path: Path) -> None:
    source = _seed_root(tmp_path / "source")
    archive = tmp_path / "archive.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")
    target = MemoryRoot(tmp_path / "target")
    target.tmp_dir.mkdir(parents=True, exist_ok=True)
    marker = target.tmp_dir / ".archive-import-in-progress"
    marker.write_text("{}", encoding="utf-8")

    with pytest.raises(ArchiveIntegrityError, match="did not finish"):
        extract_archive(archive, target, force=True)

    assert marker.exists()


def test_marker_is_removed_before_backup_on_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _seed_root(tmp_path / "source")
    archive = tmp_path / "archive.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")
    target = MemoryRoot(tmp_path / "target")
    for name in ("a", "b"):
        _write(target.root / name / "keep.txt", name)
    real_rmtree = shutil.rmtree

    def checking_rmtree(path, *args, **kwargs):
        if ".archive-backup-" in str(path):
            assert not (target.tmp_dir / ".archive-import-in-progress").exists()
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", checking_rmtree)
    extract_archive(archive, target, force=True)


def test_marker_is_removed_before_backup_on_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    source = _seed_root(tmp_path / "source")
    archive = tmp_path / "archive.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")
    target = MemoryRoot(tmp_path / "target")
    for name in ("a", "b", "c"):
        _write(target.root / name / "keep.txt", name)
    real_replace = os.replace
    real_rmtree = shutil.rmtree
    calls = 0

    def fail_move(src, dst):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise PermissionError("simulated backup move failure")
        real_replace(src, dst)

    def checking_rmtree(path, *args, **kwargs):
        if ".archive-backup-" in str(path):
            assert not (target.tmp_dir / ".archive-import-in-progress").exists()
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_move)
    monkeypatch.setattr(shutil, "rmtree", checking_rmtree)
    with pytest.raises(ArchiveIntegrityError, match="rolled back cleanly"):
        extract_archive(archive, target, force=True)


def test_marker_removal_failure_keeps_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _seed_root(tmp_path / "source")
    archive = tmp_path / "archive.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")
    target = MemoryRoot(tmp_path / "target")
    for name in ("a", "b"):
        _write(target.root / name / "keep.txt", name)
    real_unlink = Path.unlink

    def fail_marker_unlink(self, *args, **kwargs):
        if self.name == ".archive-import-in-progress":
            raise OSError("cannot remove marker")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_marker_unlink)
    with pytest.raises(OSError, match="cannot remove marker"):
        extract_archive(archive, target, force=True)

    (backup,) = target.tmp_dir.glob(".archive-backup-*")
    assert backup.is_dir()
