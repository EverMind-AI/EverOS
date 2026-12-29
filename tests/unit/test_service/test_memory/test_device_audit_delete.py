"""Device-add audit lines are removed with the session or owner that owns them."""

from __future__ import annotations

import json
from pathlib import Path

from everos.config import InputLogSettings
from everos.infra.persistence import app_dir_name, project_dir_name
from everos.service.memory import InputLogWriter


def _writer(root: Path) -> InputLogWriter:
    return InputLogWriter(
        root=root,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )


def _device_payload(*messages: dict) -> dict:
    """The normalized shape ``add_device`` hands to ``log_add``."""
    return {
        "app_id": "default",
        "project_id": "default",
        "session_id": "s1",
        "messages": list(messages),
    }


def _message(sender: str, text: str) -> dict:
    return {
        "role": "user",
        "sender_id": sender,
        "timestamp": 1,
        "content": [{"type": "text", "text": text}],
    }


def _lines(root: Path) -> list[dict]:
    directory = (
        root / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    files = list(directory.glob("*.jsonl"))
    if not files:
        return []
    return [json.loads(line) for line in files[0].read_text().splitlines()]


async def test_owner_deletion_removes_only_that_speakers_device_lines(
    tmp_path: Path,
) -> None:
    writer = _writer(tmp_path)
    await writer.log_add(_device_payload(_message("dev1@a", "one")), request_id="r1")
    await writer.log_add(_device_payload(_message("dev1@b", "two")), request_id="r2")

    await writer.delete_owner(
        app_id="default", project_id="default", owner_id="dev1@a", session_id="s1"
    )

    lines = _lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["messages"][0]["sender_id"] == "dev1@b"


async def test_session_deletion_removes_every_device_line(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    await writer.log_add(_device_payload(_message("dev1@a", "one")), request_id="r1")
    await writer.log_add(_device_payload(_message("dev1@b", "two")), request_id="r2")

    await writer.delete_session(app_id="default", project_id="default", session_id="s1")

    assert _lines(tmp_path) == []
