# SPDX-License-Identifier: Apache-2.0

"""HTTP API v2 client tests using httpx.MockTransport (zero live network required)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from everos_nemo_relay.client import EverOSClient, EverOSClientError
from everos_nemo_relay.config import resolve_settings


def _mock_client(
    handler: Any,
    *,
    config: dict[str, Any] | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
    api_key: str | None = None,
) -> EverOSClient:
    if monkeypatch is not None:
        if api_key is None:
            monkeypatch.delenv("EVEROS_API_KEY", raising=False)
        else:
            monkeypatch.setenv("EVEROS_API_KEY", api_key)
    settings = resolve_settings(config or {})
    return EverOSClient(settings, transport=httpx.MockTransport(handler))


async def test_search_sends_canonical_v2_payload_and_bearer_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.headers), json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "request_id": "abc123",
                "data": {"episodes": [{"subject": "Cabin", "summary": "Prefers 22C"}]},
            },
        )

    client = _mock_client(
        handler,
        config={"app_id": "myapp", "project_id": "proj1", "user_id": "alice"},
        monkeypatch=monkeypatch,
        api_key="tok-xyz",
    )
    try:
        data = await client.search("cabin temperature")
    finally:
        await client.aclose()

    assert data["episodes"][0]["summary"] == "Prefers 22C"
    path, headers, payload = seen[0]
    assert path == "/api/v2/memory/search"
    assert headers["authorization"] == "Bearer tok-xyz"
    assert payload == {
        "app_id": "myapp",
        "project_id": "proj1",
        "user_id": "alice",
        "query": "cabin temperature",
        "method": "hybrid",
        "top_k": 5,
        "include_profile": True,
    }


async def test_add_and_flush_sanitize_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"request_id": "r1", "data": {"status": "ok"}})

    client = _mock_client(handler, monkeypatch=monkeypatch)
    try:
        await client.add(
            "sess/with spaces:1",
            [{"sender_id": "alice", "role": "user", "timestamp": 1700000000000, "content": "hi"}],
        )
        await client.flush("sess/with spaces:1")
    finally:
        await client.aclose()

    assert calls[0][0] == "/api/v2/memory/add"
    assert calls[0][1]["session_id"] == "sess_with_spaces_1"
    assert calls[1][0] == "/api/v2/memory/flush"
    assert calls[1][1]["session_id"] == "sess_with_spaces_1"


async def test_error_envelope_and_timeout_raise_structured_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={"request_id": "e1", "error": {"code": "INVALID_INPUT", "message": "bad field"}},
        )

    client = _mock_client(err_handler, monkeypatch=monkeypatch)
    try:
        with pytest.raises(EverOSClientError) as exc_info:
            await client.search("hello")
        assert exc_info.value.code == "INVALID_INPUT"
        assert exc_info.value.status == 422
    finally:
        await client.aclose()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    slow_client = _mock_client(timeout_handler, monkeypatch=monkeypatch)
    try:
        with pytest.raises(EverOSClientError) as exc_info2:
            await slow_client.search("hello")
        assert exc_info2.value.code == "timeout"
    finally:
        await slow_client.aclose()
