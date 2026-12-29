# SPDX-License-Identifier: Apache-2.0

"""Real end-to-end integration test against the installed NVIDIA NeMo Relay 1.0+ Rust runtime."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

nemo_relay = pytest.importorskip("nemo_relay")

from everos_nemo_relay.bridge import EverOSMemoryBridge
from everos_nemo_relay.client import EverOSClient
from everos_nemo_relay.config import resolve_settings
from everos_nemo_relay.sdk import attach_everos_memory


@pytest.mark.parametrize(
    ("provider", "codec_cls", "wire_request", "wire_response", "extract_user"),
    [
        (
            "openai_chat",
            nemo_relay.codecs.OpenAIChatCodec,
            {
                "model": "gpt-4.1-mini",
                "messages": [
                    {"role": "system", "content": "You are a helpful car assistant."},
                    {"role": "user", "content": "Set my preferred cabin temperature."},
                ],
            },
            {
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "Setting cabin to 22C."}}],
            },
            lambda content: content["messages"][-1]["content"],
        ),
        (
            "anthropic",
            nemo_relay.codecs.AnthropicMessagesCodec,
            {
                "model": "claude-sonnet-4-5",
                "system": "You are a helpful car assistant.",
                "messages": [
                    {"role": "user", "content": "Set my preferred cabin temperature."},
                ],
            },
            {"id": "msg-1", "content": [{"type": "text", "text": "Setting cabin to 22C."}]},
            lambda content: content["messages"][-1]["content"],
        ),
    ],
)
async def test_live_nemo_relay_managed_llm_recall_and_capture(
    provider: str,
    codec_cls: Any,
    wire_request: dict[str, Any],
    wire_response: dict[str, Any],
    extract_user: Any,
) -> None:
    everos_calls: list[tuple[str, dict[str, Any]]] = []

    def everos_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        everos_calls.append((request.url.path, body))
        if request.url.path == "/api/v2/memory/search":
            return httpx.Response(
                200,
                json={
                    "request_id": f"search-{provider}",
                    "data": {
                        "profiles": [
                            {
                                "id": "alice",
                                "user_id": "alice",
                                "profile_data": {
                                    "summary": "Driver Alice prefers 22 degrees Celsius."
                                },
                            }
                        ],
                        "episodes": [
                            {
                                "timestamp": "2026-12-20T08:00:00Z",
                                "subject": "Cabin preference",
                                "summary": "Always set cabin climate to 22C.",
                            }
                        ],
                    },
                },
            )
        return httpx.Response(200, json={"request_id": f"ok-{provider}", "data": {"status": "ok"}})

    settings = resolve_settings({"user_id": "alice", "app_id": "cockpit", "project_id": "demo"})
    bridge = EverOSMemoryBridge(
        settings,
        client=EverOSClient(settings, transport=httpx.MockTransport(everos_handler)),
    )
    handle = attach_everos_memory(bridge=bridge)
    seen_provider_request: list[dict[str, Any]] = []

    try:
        with nemo_relay.scope.scope(
            f"drive_session_{provider}",
            nemo_relay.ScopeType.Agent,
            metadata={"session_id": f"sess-{provider}", "user_id": "alice"},
        ) as scope_handle:
            async def fake_provider(req: Any) -> dict[str, Any]:
                seen_provider_request.append(req.content)
                return wire_response

            result = await nemo_relay.llm.execute(
                f"llm_{provider}",
                nemo_relay.LLMRequest(content=wire_request, headers={}),
                fake_provider,
                handle=scope_handle,
                codec=codec_cls(),
            )
            assert result == wire_response
    finally:
        await handle.aclose()

    # 1. Verify Relay's lossless Rust codec injected EverOS memory into the outbound provider call
    assert len(seen_provider_request) == 1
    injected_user_prompt = extract_user(seen_provider_request[0])
    assert "<everos-memory>" in injected_user_prompt
    assert "22 degrees Celsius" in injected_user_prompt
    assert injected_user_prompt.endswith("Set my preferred cabin temperature.")
    # Verify static system prompt was preserved untouched for prompt caching
    if provider == "openai_chat":
        assert seen_provider_request[0]["messages"][0]["content"] == "You are a helpful car assistant."
    else:
        assert seen_provider_request[0]["system"] == "You are a helpful car assistant."

    # 2. Verify EverOS saw search -> add (stripped of <everos-memory>!) -> flush on scope end
    paths = [p for p, _ in everos_calls]
    assert paths == [
        "/api/v2/memory/search",
        "/api/v2/memory/add",
        "/api/v2/memory/flush",
    ]
    add_body = everos_calls[1][1]
    assert add_body["session_id"] == f"sess-{provider}"
    assert add_body["messages"][0]["content"] == "Set my preferred cabin temperature."
    assert "<everos-memory>" not in add_body["messages"][0]["content"]
    assert add_body["messages"][1]["content"] == "Setting cabin to 22C."
    assert everos_calls[2][1]["session_id"] == f"sess-{provider}"
