# SPDX-License-Identifier: Apache-2.0

"""Unit tests for EverOSRelayWorker registration, recall intercept, fail-open, and ATOF capture."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from nemo_relay_plugin import PluginContext, PluginRuntime

from everos_nemo_relay import EverOSClient, EverOSMemoryBridge, EverOSRelayWorker
from everos_nemo_relay.config import DEFAULT_CONFIG


def _make_worker_with_mock_everos(
    handler: Any,
    config: dict[str, Any] | None = None,
) -> tuple[MagicMock, EverOSMemoryBridge]:
    bridges: list[EverOSMemoryBridge] = []

    def factory(settings: Any) -> EverOSMemoryBridge:
        client = EverOSClient(settings, transport=httpx.MockTransport(handler))
        bridge = EverOSMemoryBridge(settings, client=client)
        bridges.append(bridge)
        return bridge

    runtime = MagicMock(spec=PluginRuntime)
    ctx = MagicMock(spec=PluginContext)
    ctx.runtime = runtime
    worker = EverOSRelayWorker(bridge_factory=factory)
    worker.register(ctx, config if config is not None else DEFAULT_CONFIG)
    return ctx, bridges[0]


def _get_cb(ctx: MagicMock, method: str) -> Any:
    calls = getattr(ctx, method).call_args_list
    assert len(calls) == 1
    return calls[0].args[1]


async def test_worker_recall_injects_memory_and_emits_pending_mark() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v2/memory/search"
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "data": {
                    "episodes": [{"subject": "Vehicle", "summary": "Cabin temp 22C."}],
                },
            },
        )

    ctx, bridge = _make_worker_with_mock_everos(handler)
    try:
        intercept = _get_cb(ctx, "register_llm_request_intercept")
        req = {
            "content": {"model": "gpt-4.1-mini"},
            "headers": {"x-dynamo-session-id": "sess-42", "x-everos-user-id": "alice"},
        }
        annotated = {
            "model": "gpt-4.1-mini",
            "messages": [{"role": "user", "content": "What cabin temp do I like?"}],
        }
        outcome = await intercept("chat", req, annotated)
        assert outcome.annotated_request is not None
        user_msg = outcome.annotated_request["messages"][0]["content"]
        assert "<everos-memory>" in user_msg
        assert "Cabin temp 22C." in user_msg
        assert user_msg.endswith("What cabin temp do I like?")
        assert outcome.pending_marks[0].name == "evermind.everos.recall_injected"
        assert outcome.optimization_contributions[0].kind == "memory_injection"
    finally:
        await bridge.aclose()


async def test_worker_recall_fails_open_when_everos_unreachable() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    ctx, bridge = _make_worker_with_mock_everos(failing_handler)
    try:
        intercept = _get_cb(ctx, "register_llm_request_intercept")
        req = {"content": {"model": "gpt-4.1-mini"}, "headers": {}}
        annotated = {"messages": [{"role": "user", "content": "Remind me of my build command"}]}
        outcome = await intercept("chat", req, annotated)
        assert outcome.annotated_request == annotated
        assert outcome.pending_marks[0].name == "evermind.everos.recall_skipped"
        assert "everos_error" in str(outcome.pending_marks[0].data["reason"])
    finally:
        await bridge.aclose()


async def test_first_turn_mode_recalls_only_once_per_session() -> None:
    search_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal search_calls
        search_calls += 1
        return httpx.Response(
            200,
            json={"request_id": "r", "data": {"episodes": [{"summary": "Prefers pytest"}]}},
        )

    ctx, bridge = _make_worker_with_mock_everos(
        handler,
        config={"recall": {"inject_mode": "first_turn"}},
    )
    try:
        intercept = _get_cb(ctx, "register_llm_request_intercept")
        req = {"content": {}, "headers": {"x-dynamo-session-id": "sess-once"}}
        ann1 = {"messages": [{"role": "user", "content": "First turn question"}]}
        ann2 = {"messages": [{"role": "user", "content": "Second turn question"}]}

        out1 = await intercept("chat", req, ann1)
        out2 = await intercept("chat", req, ann2)
        assert search_calls == 1
        assert "<everos-memory>" in out1.annotated_request["messages"][0]["content"]
        assert "<everos-memory>" not in out2.annotated_request["messages"][0]["content"]
        assert out2.pending_marks[0].data["reason"] == "already_recalled"
    finally:
        await bridge.aclose()


async def test_atof_subscriber_captures_clean_turns_and_flushes_on_agent_end() -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"request_id": "ok", "data": {"status": "ok"}})

    ctx, bridge = _make_worker_with_mock_everos(handler)
    try:
        subscriber = _get_cb(ctx, "register_subscriber")

        # 1. Agent scope starts with session_id & user_id
        await subscriber(
            {
                "kind": "scope",
                "scope_category": "start",
                "category": "agent",
                "name": "coding_session",
                "uuid": "agent-1",
                "parent_uuid": None,
                "metadata": {"session_id": "sess-99", "user_id": "alice"},
                "data": None,
                "category_profile": None,
            }
        )
        # 2. LLM start carries previously injected <everos-memory> block -> must be stripped!
        await subscriber(
            {
                "kind": "scope",
                "scope_category": "start",
                "category": "llm",
                "name": "chat",
                "uuid": "llm-1",
                "parent_uuid": "agent-1",
                "metadata": None,
                "data": {
                    "content": {
                        "messages": [
                            {
                                "role": "user",
                                "content": "<everos-memory>\nold\n</everos-memory>\n\nSet temp to 22C",
                            }
                        ]
                    }
                },
                "category_profile": {
                    "annotated_request": {
                        "messages": [
                            {
                                "role": "user",
                                "content": "<everos-memory>\nold\n</everos-memory>\n\nSet temp to 22C",
                            }
                        ]
                    }
                },
            }
        )
        # 3. LLM end carries assistant answer
        await subscriber(
            {
                "kind": "scope",
                "scope_category": "end",
                "category": "llm",
                "name": "chat",
                "uuid": "llm-1",
                "parent_uuid": "agent-1",
                "metadata": {"otel.status_code": "OK"},
                "data": {
                    "choices": [{"message": {"role": "assistant", "content": "Done, set to 22C."}}]
                },
                "category_profile": {},
            }
        )
        # 4. Agent scope ends -> triggers flush!
        await subscriber(
            {
                "kind": "scope",
                "scope_category": "end",
                "category": "agent",
                "name": "coding_session",
                "uuid": "agent-1",
                "parent_uuid": None,
                "metadata": {"session_id": "sess-99", "user_id": "alice"},
                "data": None,
                "category_profile": None,
            }
        )
    finally:
        await bridge.aclose()

    assert [path for path, _ in recorded] == [
        "/api/v2/memory/add",
        "/api/v2/memory/flush",
    ]
    add_payload = recorded[0][1]
    assert add_payload["session_id"] == "sess-99"
    assert len(add_payload["messages"]) == 2
    assert add_payload["messages"][0]["sender_id"] == "alice"
    assert add_payload["messages"][0]["content"] == "Set temp to 22C"
    assert "<everos-memory>" not in add_payload["messages"][0]["content"]
    assert add_payload["messages"][1]["role"] == "assistant"
    assert add_payload["messages"][1]["content"] == "Done, set to 22C."
    assert recorded[1][1]["session_id"] == "sess-99"


async def _capture_llm_call(subscriber: Any, uuid: str, user: str, assistant: str) -> None:
    common = {
        "kind": "scope",
        "category": "llm",
        "name": "chat",
        "uuid": uuid,
        "metadata": {"session_id": "sess-1", "user_id": "alice"},
    }
    request = {"content": {"messages": [{"role": "user", "content": user}]}}
    response = {"choices": [{"message": {"role": "assistant", "content": assistant}}]}
    await subscriber({**common, "scope_category": "start", "data": request})
    await subscriber({**common, "scope_category": "end", "data": response})


@pytest.mark.parametrize(
    ("status", "sent_again"),
    [(None, True), (503, True), (408, True), (409, True), (429, True), (400, False), (422, False)],
)
async def test_user_message_of_a_failed_add_goes_out_with_the_next_call(
    status: int | None, sent_again: bool
) -> None:
    adds: list[list[dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/v2/memory/add":
            return httpx.Response(200, json={"data": {}})
        adds.append(json.loads(request.content)["messages"])
        if len(adds) > 1:
            return httpx.Response(200, json={"data": {}})
        if status is None:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(status, json={"error": {"code": "FAILED", "message": "no"}})

    ctx, bridge = _make_worker_with_mock_everos(handler)
    try:
        subscriber = _get_cb(ctx, "register_subscriber")
        for step in ("Reading the file.", "Running the tests.", "Fixed."):
            await _capture_llm_call(subscriber, step, "Fix the failing test", step)
    finally:
        await bridge.aclose()

    question = adds[0][0]
    assert question["content"] == "Fix the failing test"
    assert [m for m in adds[1] if m["role"] == "user"] == ([question] if sent_again else [])
    assert [m["role"] for m in adds[2]] == ["assistant"]


async def test_gateway_session_header_overrides_default_gateway_scope_session() -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"request_id": "ok", "data": {"status": "ok"}})

    ctx, bridge = _make_worker_with_mock_everos(handler)
    try:
        subscriber = _get_cb(ctx, "register_subscriber")
        await subscriber(
            {
                "kind": "scope",
                "scope_category": "start",
                "category": "llm",
                "name": "chat",
                "uuid": "llm-hdr-1",
                "parent_uuid": None,
                "metadata": {"session_id": "gateway-gateway"},
                "data": {
                    "headers": {"x-session-id": "custom-http-session-7"},
                    "content": {"messages": [{"role": "user", "content": "Remember my editor is Neovim"}]},
                },
                "category_profile": None,
            }
        )
        await subscriber(
            {
                "kind": "scope",
                "scope_category": "end",
                "category": "llm",
                "name": "chat",
                "uuid": "llm-hdr-1",
                "parent_uuid": None,
                "metadata": {"session_id": "gateway-gateway"},
                "data": {"choices": [{"message": {"role": "assistant", "content": "Noted."}}]},
                "category_profile": {},
            }
        )
    finally:
        await bridge.aclose()

    assert recorded[0][0] == "/api/v2/memory/add"
    assert recorded[0][1]["session_id"] == "custom-http-session-7"


async def test_worker_entrypoint_invokes_serve_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    import everos_nemo_relay.worker as worker_mod

    served: list[Any] = []

    async def fake_serve(plugin: Any) -> None:
        served.append(plugin)

    monkeypatch.setattr(worker_mod, "serve_plugin", fake_serve)
    await worker_mod.main()
    assert len(served) == 1
    assert isinstance(served[0], EverOSRelayWorker)
