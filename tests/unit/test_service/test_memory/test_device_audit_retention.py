"""Device-add audit lines obey retention and purge, not only session deletion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from everos.config import InputLogSettings
from everos.infra.persistence import app_dir_name, project_dir_name
from everos.service.memory import InputLogWriter


def _directory(root: Path) -> Path:
    return root / app_dir_name("default") / project_dir_name("default") / ".input_log"


def _writer(root: Path, *, retention_days: int = 30) -> InputLogWriter:
    return InputLogWriter(
        root=root,
        settings=InputLogSettings(enabled=True, retention_days=retention_days),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )


def _payload() -> dict:
    """The normalized shape ``add_device`` hands to ``log_add``."""
    return {
        "app_id": "default",
        "project_id": "default",
        "session_id": "s1",
        "messages": [
            {
                "role": "user",
                "sender_id": "dev1@a",
                "timestamp": 1,
                "content": [{"type": "text", "text": "hello"}],
            }
        ],
    }


async def test_retention_removes_old_device_lines(tmp_path: Path) -> None:
    directory = _directory(tmp_path)
    directory.mkdir(parents=True)
    old = directory / "2020-01-01.jsonl"
    old.write_text("{}\n")

    await _writer(tmp_path, retention_days=1).log_add(_payload(), request_id="r1")

    assert not old.exists()
    assert len(list(directory.glob("*.jsonl"))) == 1


async def test_purge_removes_the_scope_device_lines(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    await writer.log_add(_payload(), request_id="r1")

    await writer.purge_scope(SimpleNamespace(kind="space"))

    assert not _directory(tmp_path).exists()
