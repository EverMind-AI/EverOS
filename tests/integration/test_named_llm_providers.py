"""The documented provider connection reaches chat requests through bootstrap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from everalgo.llm import LLMMessage, StrictOutputModel

from everos.config import Settings
from everos.service import build_providers


class _Reply(StrictOutputModel):
    text: str


@pytest.fixture
def documented_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Settings:
    guide = Path(__file__).resolve().parents[2] / "docs" / "configuration.md"
    section = guide.read_text(encoding="utf-8").split("## Named chat providers\n", 1)[1]
    example = section.split("```toml\n", 1)[1].split("```", 1)[0]
    (tmp_path / "everos.toml").write_text(
        example
        + """
[providers.local.endpoints.chat]
api_type = "openai"
base_url = "http://local.test/v1"
auth = "none"
[llm.boundary]
provider_ref = "local"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("EVEROS_PROVIDERS__ACME__API_KEY", "test-acme-key")
    return Settings(_everos_root=tmp_path)


async def test_documented_route_and_anonymous_task_on_the_wire(
    documented_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []
    replies = iter(
        [
            ("invalid", "stop"),
            ("{", "length"),
            ('{"text":"ok"}', "stop"),
            ('{"text":"ok"}', "stop"),
        ]
    )

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        content, finish = next(replies)
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish,
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            },
        )

    sdk = openai.AsyncOpenAI
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http_client:

        def offline_sdk(**kwargs: Any) -> openai.AsyncOpenAI:
            return sdk(http_client=http_client, **kwargs)

        monkeypatch.setattr(openai, "AsyncOpenAI", offline_sdk)
        clients = build_providers(documented_settings).llms
        assert clients.episode is clients.profile
        for client in (clients.search, clients.boundary):
            assert (
                await client.achat(
                    [LLMMessage(role="user", content="hi")], response_format=_Reply
                )
                == '{"text":"ok"}'
            )

    assert len(requests) == 4
    for request in requests[:3]:
        assert str(request.url) == "https://gateway.example/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-acme-key"
        assert request.headers["X-Tenant"] == "example"
        assert json.loads(request.content)["model"] == "chat-search"
    anonymous = requests[-1]
    assert str(anonymous.url) == "http://local.test/v1/chat/completions"
    assert (
        "Authorization" not in anonymous.headers and "X-Tenant" not in anonymous.headers
    )
    assert json.loads(anonymous.content)["model"] == "chat-default"
