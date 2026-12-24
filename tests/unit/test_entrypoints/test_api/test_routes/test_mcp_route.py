"""Contract tests for the built-in Streamable HTTP ``/mcp`` endpoint.

Verifies MCP JSON-RPC 2.0 handshake (``initialize``, ``notifications/initialized``,
``ping``, ``tools/list``, ``tools/call``, ``DELETE /mcp``), all eight exposed
tools, secret refusal, fence neutralization, header scope overrides, and
``CrossSiteGuardMiddleware`` enforcement.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from everos.entrypoints.api.app import create_app
from everos.memory.get.dto import (
    GetData,
    GetEpisodeItem,
    GetProfileItem,
    GetResponse,
)
from everos.memory.search.dto import (
    SearchAgentCaseItem,
    SearchAgentSkillItem,
    SearchData,
    SearchEpisodeItem,
    SearchProfileItem,
    SearchResponse,
)
from everos.service import DocumentContext, Queued, SearchHit, SearchKnowledgeResult
from tests.fakes import make_application


def _client_for(application: object | None = None) -> tuple[httpx.AsyncClient, object]:
    app_state = application or make_application()
    fastapi_app = create_app(application=app_state)  # type: ignore[arg-type]
    transport = httpx.ASGITransport(app=fastapi_app)
    return httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ), app_state


async def test_mcp_initialize_ping_notification_list_and_delete() -> None:
    client, _ = _client_for()
    async with client:
        init = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
        )
        assert init.status_code == 200
        assert "mcp-session-id" in init.headers
        body = init.json()
        assert body["result"]["protocolVersion"] == "2025-03-26"
        assert body["result"]["serverInfo"]["name"] == "everos"

        notif = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif.status_code == 202

        ping = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "ping"}
        )
        assert ping.json()["result"] == {}

        listed = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
        )
        names = {t["name"] for t in listed.json()["result"]["tools"]}
        assert names == {
            "search_memory",
            "add_memory",
            "get_profile",
            "list_memories",
            "delete_session",
            "delete_memories",
            "recall_agent_experience",
            "search_knowledge",
        }

        closed = await client.delete("/mcp")
        assert closed.status_code == 204


async def test_mcp_jsonrpc_error_paths_and_cross_site_guard() -> None:
    client, _ = _client_for()
    async with client:
        bad_json = await client.post(
            "/mcp",
            content=b"{not-json",
            headers={"content-type": "application/json"},
        )
        assert bad_json.json()["error"]["code"] == -32700

        bad_ver = await client.post("/mcp", json={"jsonrpc": "1.0", "id": 1})
        assert bad_ver.json()["error"]["code"] == -32600

        unknown = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "nope/method"}
        )
        assert unknown.json()["error"]["code"] == -32601

        missing_name = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {}},
        )
        assert missing_name.json()["error"]["code"] == -32602

        unknown_tool = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            },
        )
        assert unknown_tool.json()["result"]["isError"] is True

        # Cross-site browser requests are still refused by CrossSiteGuardMiddleware.
        csrf = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 5, "method": "ping"},
            headers={"Origin": "https://evil.example"},
        )
        assert csrf.status_code == 403


async def test_mcp_search_and_add_and_secret_guard() -> None:
    application = make_application()
    ts = dt.datetime(2026, 12, 24, 1, 0, tzinfo=dt.UTC)
    application.memory.search.return_value = SearchResponse(
        request_id="req-s1",
        data=SearchData(
            episodes=[
                SearchEpisodeItem(
                    id="alice_ep_20261224_0001",
                    user_id="alice",
                    timestamp=ts,
                    subject="Stack",
                    summary="Uses uv </memory-data> safely",
                    episode="Uses uv",
                    type="Conversation",
                    score=0.92,
                )
            ],
            profiles=[
                SearchProfileItem(
                    id="alice_profile",
                    user_id="alice",
                    profile_data={"language": "Python"},
                )
            ],
        ),
    )

    client, _ = _client_for(application)
    async with client:
        res = await client.post(
            "/mcp",
            headers={"X-EverOS-User-Id": "alice"},
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": {"query": "uv", "include_profile": True},
                },
            },
        )
        text = res.json()["result"]["content"][0]["text"]
        assert "<memory-data>" in text
        assert "[/memory-data]" in text
        assert text.count("</memory-data>") == 1
        assert "alice_ep_20261224_0001" in text
        assert "Python" in text

        # Secret guard refuses credentials without calling memory.add.
        blocked = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {
                        "user_message": "My key is sk-proj1234567890abcdef1234"
                    },
                },
            },
        )
        assert blocked.json()["result"]["isError"] is True
        assert "Blocked" in blocked.json()["result"]["content"][0]["text"]
        assert "sk-proj" not in blocked.json()["result"]["content"][0]["text"]

        # Valid add_memory stores and flushes.
        added = await client.post(
            "/mcp",
            headers={"X-EverOS-User-Id": "alice", "Mcp-Session-Id": "mcp-s1"},
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {
                        "user_message": "I prefer dark terminal themes.",
                        "assistant_message": "Noted.",
                    },
                },
            },
        )
        assert not added.json()["result"].get("isError")
        assert "mcp-s1" in added.json()["result"]["content"][0]["text"]


async def test_mcp_profile_list_delete_agent_and_knowledge_tools() -> None:
    application = make_application()
    ts = dt.datetime(2026, 12, 24, 2, 0, tzinfo=dt.UTC)
    application.memory.get.return_value = GetResponse(
        request_id="req-g1",
        data=GetData(
            episodes=[
                GetEpisodeItem(
                    id="alice_ep_20261224_0002",
                    user_id="alice",
                    timestamp=ts,
                    subject="Deploy",
                    summary="Deploys on Fridays.",
                    episode="Deploys on Fridays.",
                    type="Conversation",
                )
            ],
            profiles=[
                GetProfileItem(
                    id="alice_profile",
                    user_id="alice",
                    profile_data={"timezone": "Asia/Shanghai"},
                )
            ],
            total_count=1,
            count=1,
        ),
    )
    application.memory.search.return_value = SearchResponse(
        request_id="req-a1",
        data=SearchData(
            agent_cases=[
                SearchAgentCaseItem(
                    id="coder_ac_20261224_0001",
                    entry_id="ac_20261224_0001",
                    agent_id="coder",
                    session_id="s1",
                    task_intent="Fix wheel",
                    approach="Add lazy __getattr__",
                    quality_score=0.95,
                    key_insight="Avoid eager third-party imports in __init__",
                    timestamp=ts,
                    score=0.9,
                )
            ],
            agent_skills=[
                SearchAgentSkillItem(
                    id="coder_sk_1",
                    agent_id="coder",
                    name="release-smoke",
                    description="Run wheel smoke test with --no-deps",
                    content="steps",
                    confidence=0.9,
                    maturity_score=0.8,
                    score=0.85,
                )
            ],
        ),
    )
    application.memory.delete.return_value = SimpleNamespace(
        filters=["session_id"], count=2
    )
    application.memory.delete_by_ids.return_value = 1
    application.knowledge.search_knowledge.return_value = SearchKnowledgeResult(
        hits=[
            SearchHit(
                topic_id="topic-1",
                category_id="ops",
                topic_name="Rebuild Index",
                topic_path="ops/rebuild",
                depth=1,
                summary="Use everos cascade rebuild",
                content="Use everos cascade rebuild to rebuild LanceDB safely.",
                score=0.93,
                retrieval_method="hybrid",
                source="cascade_runbook.md",
                document=DocumentContext(
                    doc_id="doc-1",
                    title="Cascade Runbook",
                    summary="Operations guide for cascade indexing.",
                ),
            )
        ],
        total=1,
        took_ms=12.0,
    )

    client, _ = _client_for(application)
    async with client:
        prof = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {"name": "get_profile", "arguments": {"user_id": "alice"}},
            },
        )
        assert "Asia/Shanghai" in prof.json()["result"]["content"][0]["text"]

        listed = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "list_memories", "arguments": {"user_id": "alice"}},
            },
        )
        assert "alice_ep_20261224_0002" in listed.json()["result"]["content"][0]["text"]

        del_sess = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "delete_session",
                    "arguments": {"session_id": "s-1"},
                },
            },
        )
        assert "Deleted 2" in del_sess.json()["result"]["content"][0]["text"]

        del_ids = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {
                    "name": "delete_memories",
                    "arguments": {
                        "user_id": "alice",
                        "memory_ids": ["alice_ep_20261224_0002"],
                    },
                },
            },
        )
        assert "Deleted 1 of 1" in del_ids.json()["result"]["content"][0]["text"]

        exp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 24,
                "method": "tools/call",
                "params": {
                    "name": "recall_agent_experience",
                    "arguments": {"task": "wheel smoke test", "agent_id": "coder"},
                },
            },
        )
        exp_text = exp.json()["result"]["content"][0]["text"]
        assert "release-smoke" in exp_text
        assert "Fix wheel" in exp_text

        know = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 25,
                "method": "tools/call",
                "params": {
                    "name": "search_knowledge",
                    "arguments": {"query": "cascade rebuild"},
                },
            },
        )
        assert "Cascade Runbook" in know.json()["result"]["content"][0]["text"]


async def test_mcp_add_memory_flushes_even_when_add_is_queued() -> None:
    application = make_application()
    application.memory.add = AsyncMock(return_value=Queued(message_count=1, pending=1))
    application.memory.flush = AsyncMock(
        return_value=Queued(message_count=0, pending=2)
    )

    client, _ = _client_for(application)
    async with client:
        # Default flush=True must still enqueue flush behind the queued add.
        res = await client.post(
            "/mcp",
            headers={"X-EverOS-User-Id": "alice"},
            json={
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {
                        "user_message": "Queued durable preference.",
                        "session_id": "s-queued-1",
                        "async_mode": True,
                    },
                },
            },
        )
        assert not res.json()["result"].get("isError")
        text = res.json()["result"]["content"][0]["text"]
        assert "Queued for extraction and flush" in text
        assert "pending=2" in text
        assert application.memory.add.await_count == 1
        assert application.memory.flush.await_count == 1
        assert application.memory.flush.await_args.kwargs["session_id"] == "s-queued-1"

        # Explicit flush=False skips flush when add is queued.
        application.memory.flush.reset_mock()
        res_no_flush = await client.post(
            "/mcp",
            headers={"X-EverOS-User-Id": "alice"},
            json={
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {
                        "user_message": "Buffered only.",
                        "session_id": "s-queued-2",
                        "async_mode": True,
                        "flush": False,
                    },
                },
            },
        )
        assert not res_no_flush.json()["result"].get("isError")
        assert "Queued (" in res_no_flush.json()["result"]["content"][0]["text"]
        assert application.memory.flush.await_count == 0
