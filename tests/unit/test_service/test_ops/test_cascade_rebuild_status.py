"""A rebuild is complete only when every source is present in the index."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from everos.core.errors import IndexRebuildIncompleteError
from everos.infra.persistence import MemoryRoot
from everos.service.ops import _cascade


class _Admin:
    def __init__(self, *, pending: int = 0, failed: int = 0, retryable: int = 0):
        self.summary = SimpleNamespace(
            pending=pending,
            failed_permanent=failed,
            failed_retryable=retryable,
        )
        self.attested = False

    async def reset_ledger(self) -> int:
        return 0

    async def drop_index_tables(self) -> list[str]:
        return []

    async def ensure_index(self) -> None:
        return None

    async def queue_summary(self):
        return self.summary

    async def attest_rebuilt_embedding(self) -> None:
        self.attested = True


class _Cascade:
    async def drain_fully(self) -> int:
        return 7


async def test_keyword_only_rebuild_rejects_queued_failures(
    tmp_path: Path,
) -> None:
    admin = _Admin(pending=1, failed=2, retryable=3)
    with pytest.raises(IndexRebuildIncompleteError) as excinfo:
        await _cascade.rebuild(
            admin,  # type: ignore[arg-type]
            _Cascade(),  # type: ignore[arg-type]
            root=MemoryRoot(tmp_path),
            embedding=False,
        )
    message = str(excinfo.value)
    assert "1 pending" in message
    assert "2 permanently failed" in message
    assert "3 retryable" in message
    assert admin.attested is False


async def test_clean_keyword_only_rebuild_does_not_attest(
    tmp_path: Path,
) -> None:
    admin = _Admin()
    result = await _cascade.rebuild(
        admin,  # type: ignore[arg-type]
        _Cascade(),  # type: ignore[arg-type]
        root=MemoryRoot(tmp_path),
        embedding=False,
    )
    assert result.processed == 7
    assert admin.attested is False


async def test_embedding_rebuild_keeps_the_provenance_error(
    tmp_path: Path,
) -> None:
    from everos.core.errors import EmbeddingProvenanceError

    admin = _Admin(failed=1)
    with pytest.raises(EmbeddingProvenanceError, match="rebuild incomplete"):
        await _cascade.rebuild(
            admin,  # type: ignore[arg-type]
            _Cascade(),  # type: ignore[arg-type]
            root=MemoryRoot(tmp_path),
            embedding=True,
        )
    assert admin.attested is False


async def test_scan_failure_aborts_rebuild(tmp_path: Path) -> None:
    """A scanner access failure must not reach the rebuild success result."""

    class _ScanFails:
        async def drain_fully(self) -> int:
            raise PermissionError(13, "Permission denied")

    admin = _Admin()
    with pytest.raises(PermissionError):
        await _cascade.rebuild(
            admin,  # type: ignore[arg-type]
            _ScanFails(),  # type: ignore[arg-type]
            root=MemoryRoot(tmp_path),
            embedding=True,
        )
    assert admin.attested is False
