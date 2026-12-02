"""Input log writer for accepted /add requests (issue #537, first PR)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from everos.config import InputLogSettings
from everos.infra.persistence import app_dir_name, project_dir_name
from everos.service.memory import InputLogWriter


def _payload(*, base64: str | None = None) -> dict:
    content = [{"type": "text", "text": "hello"}]
    if base64 is not None:
        content.append({"type": "image", "base64": base64, "ext": "png"})
    return {
        "app_id": "default",
        "project_id": "default",
        "session_id": "s1",
        "messages": [
            {"role": "user", "sender_id": "u1", "timestamp": 1, "content": content}
        ],
    }


def _lines(root: Path) -> list[dict]:
    files = list(
        (
            root / app_dir_name("default") / project_dir_name("default") / ".input_log"
        ).glob("*.jsonl")
    )
    if not files:
        return []
    return [json.loads(line) for line in files[0].read_text().splitlines()]


async def test_disabled_log_writes_nothing(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=False),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    assert not (
        tmp_path / app_dir_name("default") / project_dir_name("default") / ".input_log"
    ).exists()


async def test_enabled_log_appends_one_jsonl_line(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    lines = _lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["request_id"] == "r1"
    assert lines[0]["session_id"] == "s1"
    assert "received_at" in lines[0]


async def test_retention_sweeps_old_daily_files(tmp_path: Path) -> None:
    directory = (
        tmp_path / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    directory.mkdir(parents=True)
    old = directory / "2020-01-01.jsonl"
    old.write_text("{}\n")
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True, retention_days=1),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    assert not old.exists()
    assert len(_lines(tmp_path)) == 1


async def test_large_attachment_is_replaced_by_length_and_sha(tmp_path: Path) -> None:
    big = "A" * 5000
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True, max_inline_bytes=100),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(base64=big), request_id="r1")

    item = _lines(tmp_path)[0]["messages"][0]["content"][1]
    assert item["base64"] is None
    assert item["extras"]["base64_bytes"] == len(big)
    assert item["extras"]["base64_sha256"] == hashlib.sha256(big.encode()).hexdigest()


async def test_startup_sweep_expires_idle_scopes(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True, retention_days=1),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    directory = (
        tmp_path / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    directory.mkdir(parents=True)
    old = directory / "2020-01-01.jsonl"
    old.write_text("{}\n")
    fresh = directory / "2999-01-01.jsonl"
    fresh.write_text("{}\n")

    await writer.sweep_retention()

    assert not old.exists()
    assert fresh.exists()


async def test_large_string_content_is_retained(tmp_path: Path) -> None:
    content = "x" * 500
    payload = _payload()
    payload["messages"][0]["content"] = content
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True, max_inline_bytes=100),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(payload, request_id="r1")

    lines = _lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["messages"][0]["content"] == content


async def test_write_failure_does_not_escape(tmp_path: Path, monkeypatch) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )

    def _boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(writer, "_append_sync", _boom)
    await writer.log_add(_payload(), request_id="r1")  # must not raise


def test_settings_default_is_enabled() -> None:
    assert InputLogSettings().enabled is True
    assert InputLogSettings().retention_days == 30


async def test_delete_session_removes_only_that_sessions_lines(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    other = _payload()
    other["session_id"] = "s2"
    await writer.log_add(other, request_id="r2")

    await writer.delete_session(app_id="default", project_id="default", session_id="s1")

    lines = _lines(tmp_path)
    assert [line["session_id"] for line in lines] == ["s2"]


async def test_delete_session_removes_an_empty_file(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    await writer.delete_session(app_id="default", project_id="default", session_id="s1")

    directory = (
        tmp_path / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    assert list(directory.glob("*.jsonl")) == []


async def test_purge_scope_propagates_removal_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from everos.core.purge_marks import PurgeScope

    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    scope = PurgeScope(
        "project",
        app_id="default",
        project_id="default",
        app_dir=app_dir_name("default"),
        project_dir=project_dir_name("default"),
    )

    def _denied(*args: object, **kwargs: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("shutil.rmtree", _denied)
    with pytest.raises(PermissionError):
        await writer.purge_scope(scope)


async def test_purge_scope_removes_the_log_directory(tmp_path: Path) -> None:
    from everos.core.purge_marks import PurgeScope

    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    scope = PurgeScope(
        "project",
        app_id="default",
        project_id="default",
        app_dir=app_dir_name("default"),
        project_dir=project_dir_name("default"),
    )

    await writer.purge_scope(scope)

    directory = (
        tmp_path / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    assert not directory.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
async def test_log_files_are_private_and_tighten_existing(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    directory = (
        tmp_path / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    path = next(directory.glob("*.jsonl"))
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    os.chmod(directory, 0o755)
    os.chmod(path, 0o644)
    await writer.log_add(_payload(), request_id="r2")
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


async def test_delete_owner_drops_a_whole_line_with_other_owners(
    tmp_path: Path,
) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    payload = _payload()
    payload["messages"].append(
        {"role": "assistant", "sender_id": "u2", "timestamp": 2, "content": "hi"}
    )
    await writer.log_add(payload, request_id="r1")

    await writer.delete_owner(app_id="default", project_id="default", owner_id="u1")

    assert _lines(tmp_path) == []


async def test_delete_owner_keeps_a_line_without_the_owner(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    payload = _payload()
    payload["messages"] = [
        {"role": "user", "sender_id": "u2", "timestamp": 1, "content": "hi"}
    ]
    await writer.log_add(payload, request_id="r1")

    await writer.delete_owner(app_id="default", project_id="default", owner_id="u1")

    assert len(_lines(tmp_path)) == 1


async def test_delete_owner_can_be_limited_to_one_session(tmp_path: Path) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    first = _payload()
    second = _payload()
    second["session_id"] = "s2"
    await writer.log_add(first, request_id="r1")
    await writer.log_add(second, request_id="r2")

    await writer.delete_owner(
        app_id="default", project_id="default", owner_id="u1", session_id="s1"
    )

    lines = _lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["session_id"] == "s2"


async def test_session_delete_streams_instead_of_reading_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")

    def _forbidden(*args: object, **kwargs: object) -> str:
        raise AssertionError("delete must not read the whole daily file")

    monkeypatch.setattr(Path, "read_text", _forbidden)
    await writer.delete_session(app_id="default", project_id="default", session_id="s1")


async def test_delete_in_one_scope_does_not_block_another_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    writer = InputLogWriter(
        root=tmp_path,
        settings=InputLogSettings(enabled=True),
        app_dir=app_dir_name,
        project_dir=project_dir_name,
    )
    await writer.log_add(_payload(), request_id="r1")
    started = threading.Event()
    release = threading.Event()
    original = writer._delete_session_sync

    def _slow(directory: Path, session_id: str) -> None:
        started.set()
        release.wait(timeout=2)
        original(directory, session_id)

    monkeypatch.setattr(writer, "_delete_session_sync", _slow)
    delete = asyncio.create_task(
        writer.delete_session(app_id="default", project_id="default", session_id="s1")
    )
    assert await asyncio.to_thread(started.wait, 1)
    other = _payload()
    other["project_id"] = "p2"
    await asyncio.wait_for(writer.log_add(other, request_id="r2"), timeout=1)
    release.set()
    await delete


def _hold_lock_in_child(directory: str, started: object, release: object) -> None:
    from everos.service.memory._input_log import _directory_lock

    with _directory_lock(Path(directory)):
        started.set()  # type: ignore[attr-defined]
        release.wait(timeout=5)  # type: ignore[attr-defined]


def _acquire_lock_in_child(directory: str, acquired: object) -> None:
    from everos.service.memory._input_log import _directory_lock

    with _directory_lock(Path(directory)):
        acquired.set()  # type: ignore[attr-defined]


def test_directory_lock_excludes_another_process(tmp_path: Path) -> None:
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    directory = tmp_path / "scope" / ".input_log"
    started = ctx.Event()
    release = ctx.Event()
    acquired = ctx.Event()
    holder = ctx.Process(
        target=_hold_lock_in_child, args=(str(directory), started, release)
    )
    waiter = ctx.Process(target=_acquire_lock_in_child, args=(str(directory), acquired))
    try:
        holder.start()
        assert started.wait(timeout=5)
        waiter.start()
        assert not acquired.wait(timeout=0.5)
        release.set()
        assert acquired.wait(timeout=5)
    finally:
        release.set()
        holder.join(timeout=5)
        waiter.join(timeout=5)
        if holder.is_alive():
            holder.terminate()
        if waiter.is_alive():
            waiter.terminate()
