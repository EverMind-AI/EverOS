"""The public import path must surface an interrupted swap first."""

from __future__ import annotations

from pathlib import Path

import pytest

from everos.core.errors import ArchiveIntegrityError
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.archive import export_archive
from everos.service.bootstrap import import_memory_archive


async def test_import_surfaces_interrupted_marker_before_non_empty_root(
    tmp_path: Path,
) -> None:
    source = MemoryRoot(tmp_path / "source")
    source.ensure()
    user_file = source.root / "default_app" / "default_project" / "users" / "u1"
    user_file.mkdir(parents=True)
    (user_file / "user.md").write_text("# u1\n", encoding="utf-8")
    archive = tmp_path / "archive.tar.gz"
    export_archive(source, archive, everos_version="1.8.0")

    target = MemoryRoot(tmp_path / "target")
    target.root.mkdir(parents=True)
    target.tmp_dir.mkdir(parents=True)
    (target.tmp_dir / ".archive-import-in-progress").write_text("{}", encoding="utf-8")
    (target.root / "partially-installed.md").write_text("partial", encoding="utf-8")

    with pytest.raises(ArchiveIntegrityError, match="did not finish"):
        await import_memory_archive(archive, root=target.root, rebuild=False)
