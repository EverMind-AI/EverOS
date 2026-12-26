"""``cascade sync`` must not report success while the queue still has work.

A handler can fail permanently on a malformed markdown file. The old CLI
printed ``sync complete`` and exited 0 even though the ledger still held that
failed row and the index did not contain it. The drain now exits 4 with the
outstanding counts after the queue is inspected.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from everos.entrypoints.cli.commands import cascade as cascade_mod
from everos.infra.persistence.sqlite import QueueSummary

from .conftest import hermetic_env

BAD_USER_PROFILE = textwrap.dedent(
    """\
    ---
    id: profile_u1
    type: user_profile
    schema_version: 1
    track: user
    summary: Likes long hikes.
    explicit_info: []
    implicit_traits: []
    profile_timestamp_ms: 1700000000000
    ---
    display text
    """
)
"""A user profile without ``user_id``: the projection handler rejects it."""


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "everos.entrypoints.cli.main", *argv],
        capture_output=True,
        encoding="utf-8",
        check=False,
        env=hermetic_env(plain_output=True),
    )


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_sync_exits_four_when_a_projection_row_fails_permanently(
    tmp_path: Path,
) -> None:
    root = str(tmp_path)
    assert _run(["init", "--root", root]).returncode == 0
    md = tmp_path / "default_app" / "default_project" / "users" / "u1" / "user.md"
    md.parent.mkdir(parents=True)
    md.write_text(BAD_USER_PROFILE, encoding="utf-8")

    result = _run(["cascade", "sync", "--root", root])
    out = _plain(result.stdout)
    err = _plain(result.stderr)

    assert result.returncode == 4, err
    assert "sync incomplete" in out
    assert "sync complete" not in out
    assert "1 permanently failed" in out
    assert "0 pending" in out
    assert "processed 1 row(s)" in out
    assert "cascade status" in out

    status = _run(["cascade", "status", "--root", root])
    assert status.returncode == 0, status.stderr
    plain_status = _plain(status.stdout)
    assert "failed (retryable=FALSE): 1" in plain_status
    assert "user_profile:            0" in plain_status


def test_sync_still_reports_complete_for_a_clean_queue(tmp_path: Path) -> None:
    root = str(tmp_path)
    assert _run(["init", "--root", root]).returncode == 0

    result = _run(["cascade", "sync", "--root", root])
    out = _plain(result.stdout)

    assert result.returncode == 0, _plain(result.stderr)
    assert "sync complete — processed 0 row(s)" in out
    assert "sync incomplete" not in out


class _FakeOps:
    def __init__(self, summary: QueueSummary) -> None:
        self.summary = summary
        self.synced = 0

    async def cascade_sync(self) -> int:
        self.synced += 1
        return 7

    async def cascade_queue_summary(self) -> QueueSummary:
        return self.summary


def _invoke_with_summary(
    monkeypatch: pytest.MonkeyPatch, summary: QueueSummary
) -> tuple[int, str]:
    ops = _FakeOps(summary)

    @asynccontextmanager
    async def fake_runtime(settings: object, *, exclusive: bool = False):
        yield ops

    monkeypatch.setattr(
        cascade_mod,
        "_command_settings",
        lambda ctx, *, root=None, verbose=None: object(),
    )
    monkeypatch.setattr(cascade_mod, "_runtime", fake_runtime)

    result = CliRunner().invoke(cascade_mod.app, ["sync"])
    return result.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def test_pending_rows_exit_four_and_point_at_fix_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = QueueSummary(
        pending=2,
        done=0,
        failed_retryable=0,
        failed_permanent=0,
        max_lsn=2,
        last_processed_lsn=0,
    )

    code, out = _invoke_with_summary(monkeypatch, summary)

    assert code == 4
    assert "sync incomplete" in out
    assert "2 pending" in out
    assert "sync complete" not in out
    assert "cascade fix --apply" in out


def test_retryable_failures_exit_four_and_point_at_fix_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = QueueSummary(
        pending=0,
        done=0,
        failed_retryable=1,
        failed_permanent=0,
        max_lsn=1,
        last_processed_lsn=1,
    )

    code, out = _invoke_with_summary(monkeypatch, summary)

    assert code == 4
    assert "1 retryable failures" in out
    assert "cascade fix --apply" in out


def test_clean_summary_prints_complete_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = QueueSummary(
        pending=0,
        done=0,
        failed_retryable=0,
        failed_permanent=0,
        max_lsn=0,
        last_processed_lsn=0,
    )

    code, out = _invoke_with_summary(monkeypatch, summary)

    assert code == 0
    assert "sync complete — processed 7 row(s)" in out
    assert "sync incomplete" not in out
