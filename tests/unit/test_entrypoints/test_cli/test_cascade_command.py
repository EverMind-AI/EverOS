"""``everos cascade`` — structural smoke + pure helper tests.

The orchestrator paths require live sqlite + lancedb singletons; those
are exercised by integration tests. Here we cover:

- subcommand registration (sync / status / fix / rebuild)
- ``--help`` exit codes
- ``_resolve_relative`` (path arithmetic vs. memory root)
- ``_print_failed_table`` (formatting of failed rows)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from everos.entrypoints.cli.commands import cascade as cascade_mod
from everos.service import build_application


def test_app_registers_expected_commands() -> None:
    names = {cmd.name for cmd in cascade_mod.app.registered_commands}
    assert names == {"sync", "status", "fix", "backfill", "rebuild"}


def test_help_exits_zero() -> None:
    result = CliRunner().invoke(cascade_mod.app, ["--help"])
    assert result.exit_code == 0
    assert "sync" in result.stdout
    assert "status" in result.stdout
    assert "fix" in result.stdout
    assert "rebuild" in result.stdout


def test_status_help_lists_duplicates_flag() -> None:
    result = CliRunner().invoke(cascade_mod.app, ["status", "--help"])
    assert result.exit_code == 0
    # rich may colour the help and split `--duplicates` around escapes.
    assert "--duplicates" in re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)


def test_resolve_relative_under_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    from everos.config import load_settings

    load_settings.cache_clear()

    ops = build_application(load_settings()).ops
    rel = cascade_mod._resolve_relative(ops, tmp_path / "users" / "u1" / "x.md")
    assert rel == "users/u1/x.md"


def test_resolve_relative_outside_root_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path / "memory"))
    from everos.config import load_settings

    load_settings.cache_clear()

    other = tmp_path / "somewhere-else.md"
    with pytest.raises(typer.BadParameter, match="not under memory root"):
        cascade_mod._resolve_relative(build_application(load_settings()).ops, other)


@dataclass
class _FailedRow:
    md_path: str
    retryable: bool
    retry_count: int
    last_attempt_at: object
    error: str | None


def test_print_failed_table_formats_rows(capsys: pytest.CaptureFixture[str]) -> None:
    from datetime import UTC, datetime

    rows = [
        _FailedRow(
            md_path="users/u1/a.md",
            retryable=True,
            retry_count=2,
            last_attempt_at=datetime(2026, 1, 1, tzinfo=UTC),
            error="boom",
        ),
        _FailedRow(
            md_path="users/u2/b.md",
            retryable=False,
            retry_count=5,
            last_attempt_at=None,
            error=None,
        ),
    ]
    cascade_mod._print_failed_table(rows)  # type: ignore[arg-type]
    out = capsys.readouterr().out
    assert "2 failed row(s):" in out
    assert "users/u1/a.md" in out
    assert "TRUE" in out
    assert "users/u2/b.md" in out
    assert "FALSE" in out
    # Header row present
    assert "md_path" in out and "retries" in out


def _forbid_index_session(monkeypatch: pytest.MonkeyPatch) -> None:
    from everos.service import OpsService

    async def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("index_session must not run for a half-imported root")

    monkeypatch.setattr(OpsService, "index_session", forbidden)


def test_status_refuses_an_interrupted_archive_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real CLI path must check the marker before opening storage."""
    from everos.config import load_settings

    root = tmp_path / "root"
    (root / ".tmp").mkdir(parents=True)
    (root / ".tmp" / ".archive-import-in-progress").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("EVEROS_ROOT", str(root))
    monkeypatch.setenv("EVEROS_LLM__API_KEY", "test-key")
    for section in ("DECIDER", "MULTIMODAL", "EMBEDDING", "RERANK"):
        monkeypatch.setenv(f"EVEROS_{section}__API_KEY", "")
    load_settings.cache_clear()
    _forbid_index_session(monkeypatch)

    result = CliRunner().invoke(cascade_mod.app, ["status"])

    assert result.exit_code == 3
    assert "did not finish" in result.output


def test_rebuild_refuses_an_interrupted_archive_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`rebuild` checks the marker before its lock probe, so map it to exit 3."""
    from everos.config import load_settings

    root = tmp_path / "root"
    (root / ".tmp").mkdir(parents=True)
    (root / ".tmp" / ".archive-import-in-progress").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("EVEROS_ROOT", str(root))
    monkeypatch.setenv("EVEROS_LLM__API_KEY", "test-key")
    for section in ("DECIDER", "MULTIMODAL", "EMBEDDING", "RERANK"):
        monkeypatch.setenv(f"EVEROS_{section}__API_KEY", "")
    load_settings.cache_clear()
    _forbid_index_session(monkeypatch)

    result = CliRunner().invoke(cascade_mod.app, ["rebuild", "--yes"])

    assert result.exit_code == 3
    assert "did not finish" in result.output
