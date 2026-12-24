"""Contract tests for :class:`EverOS` and :class:`AsyncEverOS` HTTP SDKs.

Covers lazy top-level re-exports from ``everos``, request serialization against
``/api/v2/memory/*`` and ``/health``, error handling, context formatting, and
end-to-end ASGI wire compatibility with :func:`create_app`.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

import everos
from everos import (
    AddResult,
    AsyncEverOS,
    EverOS,
    EverOSClientError,
    FlushResult,
    HealthSnapshot,
    SearchResult,
)
from everos.entrypoints.api.app import create_app
from everos.memory.get.dto import GetData, GetProfileItem, GetResponse
from everos.memory.search.dto import SearchData, SearchResponse
from tests.fakes import make_application


def _mock_sync_client(
    handler: Any, *, base_url: str = "http://127.0.0.1:8000", **kwargs: Any
) -> EverOS:
    transport = httpx.MockTransport(handler)
    raw = httpx.Client(base_url=base_url, transport=transport)
    return EverOS(base_url=base_url, http_client=raw, **kwargs)


def _mock_async_client(
    handler: Any, *, base_url: str = "http://127.0.0.1:8000", **kwargs: Any
) -> AsyncEverOS:
    transport = httpx.MockTransport(handler)
    raw = httpx.AsyncClient(base_url=base_url, transport=transport)
    return AsyncEverOS(base_url=base_url, http_client=raw, **kwargs)


def test_top_level_lazy_exports_and_unknown_attr() -> None:
    assert everos.EverOS is EverOS
    assert everos.AsyncEverOS is AsyncEverOS
    with pytest.raises(AttributeError):
        _ = everos.does_not_exist  # type: ignore[attr-defined]


def test_env_base_url_and_api_key_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_BASE_URL", "http://10.0.0.5:9000/")
    monkeypatch.setenv("EVEROS_API_KEY", "secret-token")
    client = EverOS()
    try:
        assert client.base_url == "http://10.0.0.5:9000"
        assert client._client.headers["authorization"] == "Bearer secret-token"
    finally:
        client.close()


def test_add_string_with_flush_and_search_sync() -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        calls.append((request.method, request.url.path, body))
        if request.url.path == "/api/v2/memory/add":
            return httpx.Response(
                200,
                json={
                    "request_id": "req-1",
                    "data": {"message_count": 1, "status": "accumulated"},
                },
            )
        if request.url.path == "/api/v2/memory/flush":
            return httpx.Response(
                200,
                json={"request_id": "req-2", "data": {"status": "extracted"}},
            )
        if request.url.path == "/api/v2/memory/search":
            return httpx.Response(
                200,
                json={
                    "request_id": "req-3",
                    "data": {
                        "episodes": [
                            {
                                "id": "alice_ep_20261224_0001",
                                "timestamp": "2026-12-24T01:00:00Z",
                                "subject": "Terminal setup",
                                "summary": "Prefers concise Rust examples.",
                                "episode": "Full text",
                                "score": 0.91,
                            }
                        ],
                        "profiles": [
                            {
                                "id": "alice_profile",
                                "profile_data": {"language": "Rust"},
                            }
                        ],
                        "agent_cases": [],
                        "agent_skills": [],
                        "total_count": 2,
                    },
                },
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    with _mock_sync_client(handler, user_id="alice") as mem:
        added = mem.add("I prefer concise Rust examples.", session_id="s-1", flush=True)
        assert isinstance(added, AddResult)
        assert added.session_id == "s-1"
        assert added.status == "accumulated"
        assert added.message_count == 1
        assert added.flush_status == "extracted"
        assert added.request_id == "req-1"

        hits = mem.search("Rust", include_profile=True)
        assert isinstance(hits, SearchResult)
        assert not hits.is_empty
        assert hits.total_count == 2
        ctx = hits.format_context()
        assert "User profile:" in ctx
        assert "language: Rust" in ctx
        assert "[2026-12-24] Prefers concise Rust examples." in ctx

    assert [c[1] for c in calls] == [
        "/api/v2/memory/add",
        "/api/v2/memory/flush",
        "/api/v2/memory/search",
    ]
    add_msg = calls[0][2]["messages"][0]
    assert add_msg["sender_id"] == "alice"
    assert add_msg["role"] == "user"
    assert isinstance(add_msg["timestamp"], int) and add_msg["timestamp"] > 0


def test_add_message_list_skips_system_and_validates() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(
            202,
            json={
                "request_id": "req-q",
                "data": {"status": "queued", "message_count": 2, "pending": 1},
            },
        )

    mem = _mock_sync_client(handler, user_id="alice", agent_id="coder")
    res = mem.add(
        [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "Use uv for Python."},
            {"role": "assistant", "content": "Noted, using uv."},
        ],
        async_mode=True,
    )
    assert res.status == "queued"
    assert res.pending == 1
    assert res.session_id.startswith("sdk-")
    msgs = captured[0]["messages"]
    assert len(msgs) == 2
    assert msgs[0]["sender_id"] == "alice"
    assert msgs[1]["sender_id"] == "coder"

    with pytest.raises(ValueError, match="must not be empty"):
        mem.add("   ")
    with pytest.raises(ValueError, match="unsupported message role"):
        mem.add([{"role": "moderator", "content": "hi"}])
    with pytest.raises(ValueError, match="at least one non-empty item"):
        mem.add([{"role": "system", "content": "only system"}])


def test_add_preserves_assistant_tool_calls_with_none_content() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "request_id": "req-tc",
                "data": {"status": "accumulated", "message_count": 3},
            },
        )

    mem = _mock_sync_client(handler, user_id="alice", agent_id="coder")
    res = mem.add(
        [
            {"role": "user", "content": "Check disk usage."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "df", "arguments": {"path": "/"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "42% used"},
        ],
        session_id="s-tc",
    )
    assert res.message_count == 3
    msgs = captured[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[1]["content"] == ""
    assert msgs[1]["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "df", "arguments": '{"path": "/"}'},
        }
    ]
    assert msgs[2]["tool_call_id"] == "call_1"
    assert msgs[2]["content"] == "42% used"


def test_profile_get_delete_health_and_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v2/memory/get":
            body = json.loads(request.content.decode())
            if body["memory_type"] == "profile" and body["user_id"] == "alice":
                return httpx.Response(
                    200,
                    json={
                        "request_id": "req-p",
                        "data": {"items": [{"profile_data": {"editor": "neovim"}}]},
                    },
                )
            return httpx.Response(
                200, json={"request_id": "req-e", "data": {"items": []}}
            )
        if path == "/api/v2/memory/delete":
            return httpx.Response(
                200,
                json={
                    "request_id": "req-d",
                    "data": {"filters": ["session_id"], "count": 3},
                },
            )
        if path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "version": "1.8.0",
                    "pid": 1234,
                    "capabilities": {"llm": True, "embedding": True},
                    "disabled_features": [],
                    "cascade": {"healthy": True},
                },
            )
        return httpx.Response(
            422,
            json={"error": {"code": "VALIDATION_ERROR", "message": "bad payload"}},
        )

    mem = _mock_sync_client(handler, user_id="alice")
    assert mem.profile() == {"editor": "neovim"}
    assert mem.profile(user_id="bob") is None

    deleted = mem.delete(session_id="s-1")
    assert deleted["data"]["count"] == 3

    snap = mem.health()
    assert isinstance(snap, HealthSnapshot)
    assert snap.status == "ok"
    assert snap.version == "1.8.0"
    assert snap.capabilities["llm"] is True

    with pytest.raises(ValueError, match="not both"):
        mem.search("q", user_id="a", agent_id="b")
    with pytest.raises(ValueError, match="at least one"):
        mem.delete()

    with pytest.raises(EverOSClientError) as exc_info:
        mem._request("POST", "/api/v2/memory/unknown")
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert "bad payload" in str(exc_info.value)


def test_transport_error_raises_client_error() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    mem = _mock_sync_client(failing)
    with pytest.raises(EverOSClientError) as exc_info:
        mem.health()
    assert exc_info.value.status_code is None
    assert "Could not reach EverOS" in str(exc_info.value)


def test_search_result_format_context_agent_tracks() -> None:
    res = SearchResult(
        query="deploy",
        agent_skills=({"name": "uv-release", "description": "Build and verify wheel"},),
        agent_cases=(
            {"task_intent": "Fix lock", "key_insight": "Use everos cascade rebuild"},
        ),
        total_count=2,
    )
    ctx = res.format_context()
    assert "Reusable agent skills:" in ctx
    assert "uv-release: Build and verify wheel" in ctx
    assert "Past agent cases:" in ctx
    assert "Fix lock — Use everos cascade rebuild" in ctx


async def test_async_client_against_real_fastapi_asgi() -> None:
    """Prove wire compatibility directly against EverOS's real FastAPI app."""
    application = make_application()
    application.memory.search.return_value = SearchResponse(
        request_id="asgi-search-1",
        data=SearchData(),
    )
    application.memory.get.return_value = GetResponse(
        request_id="asgi-get-1",
        data=GetData(
            profiles=[
                GetProfileItem(
                    id="alice_profile",
                    user_id="alice",
                    profile_data={"os": "macOS"},
                )
            ],
            total_count=1,
            count=1,
        ),
    )
    app = create_app(application=application)
    transport = httpx.ASGITransport(app=app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as raw,
        AsyncEverOS(
            base_url="http://testserver", user_id="alice", http_client=raw
        ) as mem,
    ):
        snap = await mem.health()
        assert snap.status == "ok"

        added = await mem.add("Remember I use macOS.", session_id="asgi-1")
        assert added.session_id == "asgi-1"
        assert added.message_count == 1

        flushed = await mem.flush("asgi-1")
        assert isinstance(flushed, FlushResult)

        hits = await mem.search("macOS")
        assert isinstance(hits, SearchResult)
        assert hits.query == "macOS"
        assert hits.request_id == "asgi-search-1"

        prof = await mem.profile()
        assert prof == {"os": "macOS"}

        deleted = await mem.delete(session_id="asgi-1")
        assert "data" in deleted


async def test_async_client_add_with_flush_and_transport_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/memory/add":
            return httpx.Response(
                200,
                json={
                    "request_id": "a-1",
                    "data": {"message_count": 1, "status": "accumulated"},
                },
            )
        if request.url.path == "/api/v2/memory/flush":
            return httpx.Response(
                200, json={"request_id": "a-2", "data": {"status": "extracted"}}
            )
        raise httpx.ConnectError("offline", request=request)

    async with _mock_async_client(handler, user_id="alice") as mem:
        res = await mem.add("Async note", session_id="s-a", flush=True)
        assert res.flush_status == "extracted"

        with pytest.raises(EverOSClientError) as exc_info:
            await mem.health()
        assert exc_info.value.status_code is None
