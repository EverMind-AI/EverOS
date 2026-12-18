"""Named LiteLLM routes use the existing application provider contracts."""

from __future__ import annotations

import json
import os
import socket
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import openai
import pytest
from everalgo.llm import LLMMessage, StrictOutputModel
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion

from everos.component.llm import (
    LLMCallError,
    TokenUsage,
    build_llm_provider,
    llm_client_config,
    resolve_llm_task,
)
from everos.config import LLMTask, Settings
from everos.core.errors import LLMNotConfiguredError
from everos.service import build_providers


def test_chat_route_requires_extra_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)
    (tmp_path / "everos.toml").write_text(
        """
[providers.partner]
api_key = "partner-secret"

[providers.partner.endpoints.messages]
api_type = "litellm"
capabilities = ["chat"]
base_url = "https://partner.example"

[llm.search]
provider_ref = "partner"
model = "anthropic/claude-test"
""",
        encoding="utf-8",
    )
    settings = Settings(_everos_root=tmp_path, llm={"api_key": "native-secret"})

    with pytest.raises(LLMNotConfiguredError, match=r"everos\[litellm\]") as caught:
        build_providers(settings)
    assert "partner-secret" not in str(caught.value)


def test_litellm_endpoint_cannot_use_an_ambient_vendor_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://ambient-route.example")
    with pytest.raises(ValueError, match="base_url"):
        Settings(
            providers={"partner": {"endpoints": {"native": {"api_type": "litellm"}}}}
        )


def test_native_route_starts_with_unused_litellm_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "False")
    settings = Settings(
        providers={
            "parked": {
                "endpoints": {
                    "chat": {
                        "api_type": "litellm",
                        "base_url": "https://parked.example",
                    }
                }
            }
        },
        llm={"api_key": "native-test-secret"},
    )
    assert build_providers(settings).llms.search is not None
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "False"


class _Answer(StrictOutputModel):
    answer: str


def _chat_settings() -> Settings:
    return Settings(
        providers={
            "partner": {
                "api_key": "partner-secret",
                "headers": {"x-tenant": "partner-header"},
                "endpoints": {
                    "messages": {
                        "api_type": "litellm",
                        "capabilities": ["chat"],
                        "base_url": "https://partner.example",
                    }
                },
            }
        },
        llm={
            "base_url": "https://native.example/v1",
            "api_key": "native-secret",
            "search": {
                "provider_ref": "partner",
                "model": "anthropic/claude-test",
                "sdk_max_retries": 0,
            },
        },
    )


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = ModuleType("litellm")
    monkeypatch.setattr(
        module, "provider_list", ["anthropic", "cohere", "openai"], raising=False
    )
    monkeypatch.setattr(
        module, "openai_compatible_providers", ["openai"], raising=False
    )
    monkeypatch.setitem(sys.modules, "litellm", module)
    for name in (
        "LITELLM_LOCAL_MODEL_COST_MAP",
        "LITELLM_OFFLINE_MODE",
        "LITELLM_SUPPRESS_STARTUP_OUTPUT",
    ):
        monkeypatch.setenv(name, "False")
    return module


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"model": "unknown/claude-test"}, "recognized provider prefix"),
        ({"base_url": "https://user:secret@chat.example"}, "without URL credentials"),
        ({"model": "openai/gpt-test"}, 'api_type = "openai"'),
    ],
)
def test_invalid_litellm_connection_fails_assembly(
    sdk: ModuleType, options: dict[str, str], reason: str
) -> None:
    settings = _chat_settings()
    for key, value in options.items():
        setattr(settings.llm.search, key, value)
    with pytest.raises(LLMNotConfiguredError, match=reason) as caught:
        build_providers(settings)
    assert "secret@" not in str(caught.value)


def test_litellm_routes_reject_the_sdk_global_proxy_override(
    sdk: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_LITELLM_PROXY", "true")
    with pytest.raises(LLMNotConfiguredError, match="global proxy"):
        build_providers(_chat_settings())


@pytest.mark.parametrize(
    "extras",
    [
        {"model": "openai/gpt-test"},
        {"api_base": "https://wrong.example"},
        {"extra_body": {"model": "openai/gpt-test"}},
    ],
)
async def test_chat_extras_cannot_redirect_named_litellm_credentials(
    sdk: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    extras: dict[str, Any],
) -> None:
    async def completion(**kwargs: Any) -> ChatCompletion:
        pytest.fail(
            "A request that overrides the resolved provider must not reach the SDK"
        )

    monkeypatch.setattr(sdk, "acompletion", completion, raising=False)
    client = build_providers(_chat_settings()).llms.search
    with pytest.raises(LLMCallError, match="configured connection"):
        await client.achat(
            [LLMMessage(role="user", content="Reply as JSON")],
            response_format=_Answer,
            **extras,
        )


async def test_named_embedding_route_keeps_batch_order_and_dimensions(
    sdk: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict[str, Any]] = []

    async def embedding(**request: Any) -> CreateEmbeddingResponse:
        requests.append(request)
        return CreateEmbeddingResponse.model_validate(
            {
                "object": "list",
                "model": "embed-test",
                "data": [
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": [float(text), 2.0, 3.0],
                    }
                    for index, text in reversed(list(enumerate(request["input"])))
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
        )

    monkeypatch.setattr(sdk, "aembedding", embedding, raising=False)
    settings = Settings(
        providers={
            "vectors": {
                "api_key": "emb-secret",
                "endpoints": {
                    "vectors": {
                        "api_type": "litellm",
                        "capabilities": ["embedding"],
                        "base_url": "https://vectors.example/embed",
                    }
                },
            }
        },
        llm={"api_key": "native-secret"},
        embedding={
            "provider_ref": "vectors",
            "model": "cohere/embed-test",
            "dim": 2,
            "dimensions": 3,
            "batch_size": 2,
        },
    )
    client = build_providers(settings).embedding
    assert client is not None
    assert await client.embed_batch(["1", "2", "3"]) == [
        [1.0, 2.0],
        [2.0, 2.0],
        [3.0, 2.0],
    ]
    assert await client.embed_query("4") == [4.0, 2.0]
    assert [request["input"] for request in requests] == [["1", "2"], ["3"], ["4"]]
    assert all(request["model"] == "cohere/embed-test" for request in requests)
    assert all(request["api_key"] == "emb-secret" for request in requests)
    assert all(
        request["dimensions"] == 3
        and request["api_base"] == "https://vectors.example/embed"
        for request in requests
    )


class _Observer:
    def __init__(self) -> None:
        self.events: list[tuple[str, TokenUsage | None, str | None, int]] = []

    def on_completion(
        self,
        *,
        model: str,
        usage: TokenUsage | None,
        finish_reason: str | None,
        attempt: int,
    ) -> None:
        self.events.append((model, usage, finish_reason, attempt))


def _response(text: str, reason: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chat-test",
            "object": "chat.completion",
            "created": 0,
            "model": "claude-served",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
        }
    )


async def test_chat_records_each_completion_and_retries_only_transient_failures(
    sdk: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> ChatCompletion:
        requests.append(kwargs)
        if len(requests) == 1:
            raise openai.APITimeoutError(
                request=httpx.Request("POST", "https://model.example")
            )
        if len(requests) == 2:
            return _response('{"answer":"partial"}', "length")
        return _response('{"answer":"done",}', "stop")

    monkeypatch.setattr(sdk, "acompletion", completion, raising=False)
    settings = _chat_settings()
    settings.llm.search.sdk_max_retries = 1
    observer = _Observer()
    client = build_llm_provider(
        llm_client_config(resolve_llm_task(settings, LLMTask.SEARCH)), observer=observer
    )
    result = await client.achat(
        [LLMMessage(role="user", content="Run")], response_format=_Answer
    )

    assert _Answer.model_validate_json(result).answer == "done"
    assert observer.events == [
        ("claude-served", TokenUsage(12, 3), "length", 1),
        ("claude-served", TokenUsage(12, 3), "stop", 2),
    ]
    assert len(requests) == 3
    assert all(r == requests[0] for r in requests)
    assert requests[0]["response_format"]["type"] == "json_schema"
    assert requests[0]["extra_headers"] == {"x-tenant": "partner-header"}
    assert requests[0]["api_key"] == "partner-secret"
    assert requests[0]["num_retries"] == requests[0]["max_retries"] == 0
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


@pytest.mark.skipif(
    find_spec("litellm") is None, reason="install the litellm extra to exercise the SDK"
)
async def test_litellm_sdk_sends_native_requests_and_reports_usage_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://ambient-route.example")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ambient-auth-test-token")
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org-test")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project-test")

    def unexpected_network(*args: object, **kwargs: object) -> None:
        pytest.fail("All optional-SDK requests must be handled by the HTTP stub")

    monkeypatch.setattr(socket.socket, "connect", unexpected_network)
    monkeypatch.setattr(httpx.Client, "send", unexpected_network)
    requests: list[httpx.Request] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        requests.append(request)
        if request.url.host == "chat.example":
            assert request.url.path == "/v1/messages"
            assert request.headers["x-api-key"] == "anthropic-test-secret"
            assert "authorization" not in request.headers
            assert "openai-organization" not in request.headers
            assert "openai-project" not in request.headers
            assert json.loads(request.content)["model"] == "claude-sonnet-4-6"
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": '{"answer":"done"}'}],
                    "usage": {
                        "input_tokens": 7,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 5,
                    },
                },
            )
        assert request.url.host == "embed.example"
        assert request.url.path.endswith("/embed")
        assert request.headers["authorization"] == "Bearer cohere-test-secret"
        assert "openai-organization" not in request.headers
        assert "openai-project" not in request.headers
        payload = json.loads(request.content)
        assert payload["texts"] == ["example"]
        assert payload["input_type"] == "search_document"
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "embed_test",
                "texts": ["example"],
                "embeddings": [[1.0, 2.0, 3.0]],
                "meta": {"billed_units": {"input_tokens": 4}},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    settings = Settings(
        providers={
            "claude": {
                "api_key": "anthropic-test-secret",
                "endpoints": {
                    "chat": {"api_type": "litellm", "base_url": "https://chat.example"}
                },
            },
            "cohere": {
                "api_key": "cohere-test-secret",
                "endpoints": {
                    "vectors": {
                        "api_type": "litellm",
                        "base_url": "https://embed.example/v1/embed",
                    }
                },
            },
        },
        llm={
            "api_key": "native-test-secret",
            "search": {
                "provider_ref": "claude",
                "model": "anthropic/claude-sonnet-4-6",
                "response_format_mode": "prompt_only",
                "sdk_max_retries": 0,
            },
        },
        embedding={
            "provider_ref": "cohere",
            "model": "cohere/embed-english-v3.0",
            "dim": 2,
            "max_retries": 0,
        },
    )
    observer = _Observer()
    chat = build_llm_provider(
        llm_client_config(resolve_llm_task(settings, LLMTask.SEARCH)),
        observer=observer,
    )
    embedding = build_providers(settings).embedding
    assert requests == []
    assert embedding is not None
    reply = await chat.achat(
        [LLMMessage(role="user", content="Reply as JSON")], response_format=_Answer
    )
    assert _Answer.model_validate_json(reply).answer == "done"
    assert observer.events == [("claude-sonnet-4-6", TokenUsage(12, 3), "stop", 1)]
    assert await embedding.embed_query("example") == [1.0, 2.0]
    assert await embedding.embed_batch(["example"]) == [[1.0, 2.0]]
    assert len(requests) == 3
