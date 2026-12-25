"""Contract tests for :class:`EverOS` and :class:`AsyncEverOS` HTTP SDKs.

Covers lazy top-level re-exports from ``everos``, request serialization against
``/api/v2/memory/*`` and ``/health``, OpenAI Pydantic/multimodal normalization,
URL credential redaction, error handling, context formatting, and end-to-end
ASGI wire compatibility with :func:`create_app`.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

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
from everos.memory.get import GetData, GetProfileItem, GetResponse
from everos.memory.search import SearchData, SearchResponse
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


def test_top_level_lazy_exports_dir_and_unknown_attr() -> None:
    assert "EverOS" in dir(everos)
    assert "AsyncEverOS" in dir(everos)
    assert "wrap_openai" in dir(everos)
    assert everos.EverOS is EverOS
    assert everos.AsyncEverOS is AsyncEverOS
    with pytest.raises(AttributeError):
        _ = everos.does_not_exist  # type: ignore[attr-defined]


def test_env_base_url_validation_redaction_and_custom_http_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_BASE_URL", "http://10.0.0.5:9000/")
    monkeypatch.setenv("EVEROS_API_KEY", "secret-token")
    with EverOS() as client:
        assert client.base_url == "http://10.0.0.5:9000"
        assert client._client.headers["authorization"] == "Bearer secret-token"

    with pytest.raises(ValueError, match="valid http"):
        EverOS("localhost:8000")
    with pytest.raises(ValueError, match="query parameters"):
        EverOS("http://127.0.0.1:8000?token=abc")

    # Custom httpx.Client without base_url honors EverOS base_url and api_key.
    seen_headers: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "version": "1.8.0",
                "pid": 1,
                "capabilities": {
                    "embed": True,
                    "rerank": False,
                    "multimodal_llm": False,
                    "parser": False,
                },
                "disabled_features": [],
            },
        )

    bare_http = httpx.Client(transport=httpx.MockTransport(handler))
    with EverOS(
        "https://everos.internal:8000",
        api_key="tok-123",
        http_client=bare_http,
    ) as mem:
        snap = mem.health()
        assert snap.status == "ok"
    bare_http.close()
    assert seen_headers == [("https://everos.internal:8000/health", "Bearer tok-123")]


def test_url_credentials_are_redacted_in_errors() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "failed connecting to https://alice:s3cr3tpass@everos.internal:8000/health",
            request=request,
        )

    transport = httpx.MockTransport(failing)
    raw = httpx.Client(transport=transport)
    mem = EverOS(
        "https://alice:s3cr3tpass@everos.internal:8000",
        api_key="sk-secret-api-token-99",
        http_client=raw,
    )
    assert "s3cr3tpass" not in mem.safe_base_url
    with pytest.raises(EverOSClientError) as exc_info:
        mem.health()
    assert "s3cr3tpass" not in str(exc_info.value)
    assert "s3cr3tpass" not in str(exc_info.value.detail)
    raw.close()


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
                                "profile_data": {
                                    "summary": "Rust and Python developer.",
                                    "explicit_info": [
                                        {
                                            "category": "Tooling",
                                            "description": "Uses uv everywhere",
                                            "evidence": None,
                                        }
                                    ],
                                    "implicit_traits": [
                                        {
                                            "trait": "Concise",
                                            "description": "Prefers terse answers",
                                        }
                                    ],
                                    "profile_timestamp_ms": 1780304400000,
                                },
                            }
                        ],
                        "agent_cases": [],
                        "agent_skills": [],
                        "unprocessed_messages": [],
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
        assert added.flush_request_id == "req-2"

        hits = mem.search("Rust", include_profile=True, filters={"session_id": "s-1"})
        assert isinstance(hits, SearchResult)
        assert not hits.is_empty
        assert hits.total_count == 2
        ctx = hits.format_context()
        assert "User profile:" in ctx
        assert "Rust and Python developer." in ctx
        assert "[Tooling] Uses uv everywhere" in ctx
        assert "Concise: Prefers terse answers" in ctx
        assert "profile_timestamp_ms" not in ctx
        assert "[2026-12-24] Prefers concise Rust examples." in ctx

    assert [c[1] for c in calls] == [
        "/api/v2/memory/add",
        "/api/v2/memory/flush",
        "/api/v2/memory/search",
    ]
    assert calls[2][2]["filters"] == {"session_id": "s-1"}
    add_msg = calls[0][2]["messages"][0]
    assert add_msg["sender_id"] == "alice"
    assert add_msg["role"] == "user"
    assert isinstance(add_msg["timestamp"], int) and add_msg["timestamp"] > 0


def test_add_handles_developer_role_multimodal_pydantic_and_assistant_shorthand() -> (
    None
):
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        if request.url.path == "/api/v2/memory/flush":
            return httpx.Response(
                202,
                json={
                    "request_id": "req-qf",
                    "data": {"status": "queued", "message_count": 0, "pending": 2},
                },
            )
        return httpx.Response(
            202,
            json={
                "request_id": "req-q",
                "data": {"status": "queued", "message_count": 3, "pending": 1},
            },
        )

    mem = _mock_sync_client(handler, user_id="alice", agent_id="coder")

    # String shorthand with role="assistant" attributes sender_id to agent_id.
    mem.add("Noted!", role="assistant", session_id="s-asst")
    assert captured[0]["messages"][0]["sender_id"] == "coder"
    assert captured[0]["messages"][0]["role"] == "assistant"

    # Real OpenAI Pydantic ChatCompletionMessage + developer role + multimodal parts.
    pydantic_assistant = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_py",
                type="function",
                function=Function(name="df", arguments='{"path":"/"}'),
            )
        ],
    )
    res = mem.add(
        [
            {"role": "system", "content": "ignored"},
            {"role": "developer", "content": "also ignored"},
            {"role": "user", "content": []},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this", "cache_control": {}},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/a.png"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,AAAA"},
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "BBBB", "format": "wav"},
                    },
                ],
            },
            pydantic_assistant,
            {"role": "tool", "tool_call_id": "call_py", "content": "42% used"},
        ],
        async_mode=True,
        flush=True,
    )
    assert res.status == "queued"
    assert res.pending == 2
    assert res.flush_request_id == "req-qf"
    assert res.session_id.startswith("sdk-")
    msgs = captured[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[0]["content"] == [
        {"type": "text", "text": "Inspect this"},
        {"type": "image", "uri": "https://example.com/a.png"},
        {"type": "image", "base64": "AAAA", "ext": "jpeg"},
        {"type": "audio", "base64": "BBBB", "ext": "wav"},
    ]
    assert msgs[1]["sender_id"] == "coder"
    assert msgs[1]["content"] == ""
    assert msgs[1]["tool_calls"][0]["id"] == "call_py"
    assert msgs[2]["tool_call_id"] == "call_py"

    with pytest.raises(ValueError, match="must not be empty"):
        mem.add("   ")
    with pytest.raises(ValueError, match="string shorthand"):
        mem.add("ok", role="tool")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported message role"):
        mem.add([{"role": "moderator", "content": "hi"}])
    with pytest.raises(ValueError, match="tool_call_id"):
        mem.add([{"role": "tool", "content": "orphan"}])
    with pytest.raises(ValueError, match="positive Unix epoch"):
        mem.add([{"role": "user", "content": "hi", "timestamp": 0}])
    with pytest.raises(ValueError, match="at least one non-empty item"):
        mem.add([{"role": "developer", "content": "only dev"}])


def test_add_flush_failure_preserves_session_id_on_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/memory/add":
            return httpx.Response(
                200,
                json={
                    "request_id": "r-add",
                    "data": {"message_count": 1, "status": "accumulated"},
                },
            )
        return httpx.Response(
            503,
            json={"error": {"code": "EXTERNAL_SERVICE_UNAVAILABLE", "message": "busy"}},
        )

    mem = _mock_sync_client(handler, user_id="alice")
    with pytest.raises(EverOSClientError) as exc_info:
        mem.add("hello", flush=True)
    assert exc_info.value.session_id is not None
    assert exc_info.value.session_id.startswith("sdk-")
    assert exc_info.value.session_id in str(exc_info.value)


def test_profile_get_agent_owner_delete_health_redirects_and_errors() -> None:
    get_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v2/memory/get":
            body = json.loads(request.content.decode())
            get_bodies.append(body)
            if body["memory_type"] == "profile" and body.get("user_id") == "alice":
                return httpx.Response(
                    200,
                    json={
                        "request_id": "req-p",
                        "data": {"profiles": [{"profile_data": {"editor": "neovim"}}]},
                    },
                )
            return httpx.Response(
                200, json={"request_id": "req-e", "data": {"profiles": []}}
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
                    "capabilities": {
                        "embed": True,
                        "rerank": False,
                        "multimodal_llm": False,
                        "parser": False,
                    },
                    "disabled_features": [],
                    "cascade": {"healthy": True},
                    "resume": {"status": "complete"},
                },
            )
        if path == "/redirect":
            return httpx.Response(302, json={"location": "/login"})
        return httpx.Response(
            422,
            json={"error": {"code": "VALIDATION_ERROR", "message": "bad payload"}},
        )

    mem = _mock_sync_client(handler, user_id="alice", agent_id="coder")
    assert mem.profile() == {"editor": "neovim"}
    assert mem.profile(user_id="bob") is None

    # Agent memory_type selects default agent_id instead of default user_id.
    mem.get(memory_type="agent_skill")
    assert get_bodies[-1]["agent_id"] == "coder"
    assert "user_id" not in get_bodies[-1]

    # Agent-only client defaults memory_type to "agent_case".
    agent_mem = _mock_sync_client(handler, agent_id="coder")
    agent_mem.get()
    assert get_bodies[-1]["memory_type"] == "agent_case"
    assert get_bodies[-1]["agent_id"] == "coder"

    deleted = mem.delete(session_id="s-1")
    assert deleted["data"]["count"] == 3

    snap = mem.health()
    assert isinstance(snap, HealthSnapshot)
    assert snap.status == "ok"
    assert snap.version == "1.8.0"
    assert snap.capabilities["embed"] is True
    assert snap.resume == {"status": "complete"}

    with pytest.raises(EverOSClientError) as redir_exc:
        mem._request("GET", "/redirect")
    assert redir_exc.value.status_code == 302

    with pytest.raises(ValueError, match="not both"):
        mem.search("q", user_id="a", agent_id="b")
    with pytest.raises(ValueError, match="at least one"):
        mem.delete()

    with pytest.raises(EverOSClientError) as exc_info:
        mem._request("POST", "/api/v2/memory/unknown")
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert "bad payload" in str(exc_info.value)


def test_transport_and_timeout_errors_raise_client_error() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    mem = _mock_sync_client(failing)
    with pytest.raises(EverOSClientError) as exc_info:
        mem.health()
    assert exc_info.value.status_code is None
    assert exc_info.value.code == "TRANSPORT_ERROR"
    assert "Could not reach EverOS" in str(exc_info.value)

    def timed_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    slow_mem = _mock_sync_client(timed_out)
    with pytest.raises(EverOSClientError) as timeout_exc:
        slow_mem.health()
    assert timeout_exc.value.status_code is None
    assert timeout_exc.value.code == "TIMEOUT"
    assert "timed out" in str(timeout_exc.value)


def test_search_result_format_context_edge_cases_and_agent_tracks() -> None:
    res = SearchResult(
        query="deploy",
        profiles=(
            {"stale": True, "profile_data": {"summary": "Stale deleted secret"}},
            {
                "profile_data": {
                    "summary": "",
                    "explicit_info": [],
                    "implicit_traits": [],
                    "profile_timestamp_ms": 123456,
                }
            },
        ),
        episodes=(
            {
                "timestamp": "2026-12-20T00:00:00Z",
                "summary": "",
                "subject": "Short",
                "episode": "Full detail one",
            },
            {"timestamp": "2026-12-21T00:00:00Z", "summary": "Detail two"},
        ),
        agent_skills=(
            {"name": "uv-release", "description": "Build and verify wheel"},
            {"name": "bare-skill", "description": ""},
        ),
        agent_cases=(
            {"task_intent": "Fix lock", "key_insight": "Use everos cascade rebuild"},
        ),
        total_count=5,
    )
    assert res.format_context(max_items=0) == ""

    ctx_all = res.format_context(max_items=-1)
    assert "Stale deleted secret" not in ctx_all
    assert "profile_timestamp_ms" not in ctx_all
    assert "Full detail one" in ctx_all
    assert "Detail two" in ctx_all
    assert "- uv-release: Build and verify wheel" in ctx_all
    assert (
        "- bare-skill\n" in ctx_all
        or ctx_all.endswith("- bare-skill")
        or "- bare-skill\n\n" in ctx_all
    )
    assert "- bare-skill:" not in ctx_all
    assert "Fix lock — Use everos cascade rebuild" in ctx_all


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
        assert res.flush_request_id == "a-2"

        with pytest.raises(EverOSClientError) as exc_info:
            await mem.health()
        assert exc_info.value.status_code is None


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_queued_add_preserves_task_on_failed_flush(asynchronous: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/add"):
            return httpx.Response(
                202,
                json={
                    "request_id": "job-1",
                    "data": {"status": "queued", "message_count": 1, "pending": 1},
                },
            )
        return httpx.Response(
            429, json={"error": {"code": "QUEUE_SATURATED", "message": "full"}}
        )

    options = {
        "base_url": "http://testserver",
        "transport": httpx.MockTransport(handler),
    }
    with pytest.raises(EverOSClientError) as error:
        if asynchronous:
            async with httpx.AsyncClient(**options) as raw:
                await AsyncEverOS(http_client=raw).add(
                    "hello", flush=True, async_mode=True
                )
        else:
            with httpx.Client(**options) as raw:
                EverOS(http_client=raw).add("hello", flush=True, async_mode=True)
    assert error.value.status_code == 429
    assert error.value.code == "QUEUE_SATURATED"
    assert error.value.session_id and error.value.session_id in str(error.value)
    assert "queued" in str(error.value).lower()
    assert "job-1" in str(error.value)
    assert "saved" not in str(error.value).lower()
    assert error.value.add_result is not None
    assert error.value.add_result.status == "queued"
    assert error.value.add_result.request_id == "job-1"
