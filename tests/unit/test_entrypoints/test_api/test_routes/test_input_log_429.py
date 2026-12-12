"""A 429 still leaves the validated request in the raw input log."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from everos.config import InputLogSettings, load_settings
from everos.entrypoints.api.app import create_app
from everos.infra.persistence import app_dir_name, project_dir_name
from everos.service.memory import InputLogWriter
from tests.fakes import StubMemoryService, make_application


class _RecordingMemory(StubMemoryService):
    """Stub facade that records the route's audit call before admission."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._writer = InputLogWriter(
            root=root,
            settings=InputLogSettings(enabled=True),
            app_dir=app_dir_name,
            project_dir=project_dir_name,
        )

    async def log_add(self, payload: dict[str, Any], *, request_id: str) -> None:
        await self._writer.log_add(payload, request_id=request_id)


@pytest.fixture
def memory(tmp_path: Path) -> _RecordingMemory:
    return _RecordingMemory(tmp_path)


@pytest.fixture
def app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory: _RecordingMemory
) -> FastAPI:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    load_settings.cache_clear()
    application = create_app(application=make_application(memory=memory))
    yield application
    load_settings.cache_clear()


@pytest.fixture
async def client(app: FastAPI):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


def _body() -> dict[str, Any]:
    return {
        "session_id": "s1",
        "messages": [
            {
                "sender_id": "alice",
                "role": "user",
                "timestamp": 1_700_000_000_000,
                "content": "hi",
            }
        ],
    }


def _lines(root: Path) -> list[dict[str, Any]]:
    directory = (
        root / app_dir_name("default") / project_dir_name("default") / ".input_log"
    )
    files = list(directory.glob("*.jsonl"))
    if not files:
        return []
    return [json.loads(line) for line in files[0].read_text().splitlines()]


async def test_saturated_429_still_has_one_input_log_line(
    client: AsyncClient, memory: _RecordingMemory, tmp_path: Path
) -> None:
    memory.saturated = True

    resp = await client.post("/api/v2/memory/add", json={**_body(), "async_mode": True})

    assert resp.status_code == 429
    assert resp.json()["error"]["code"] == "QUEUE_SATURATED"
    lines = _lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["session_id"] == "s1"


async def test_accepted_202_has_one_input_log_line(
    client: AsyncClient, memory: _RecordingMemory, tmp_path: Path
) -> None:
    resp = await client.post("/api/v2/memory/add", json={**_body(), "async_mode": True})

    assert resp.status_code == 202
    assert len(_lines(tmp_path)) == 1


async def test_lone_surrogate_is_422_and_never_reaches_the_input_log(
    client: AsyncClient, memory: _RecordingMemory, tmp_path: Path
) -> None:
    body = _body()
    body["messages"][0]["content"] = "\ud800"

    resp = await client.post(
        "/api/v2/memory/add",
        content=json.dumps(body, ensure_ascii=True),
        headers={"content-type": "application/json"},
    )

    assert resp.status_code == 422
    assert _lines(tmp_path) == []
