"""Native provider presets route a shared key through the existing clients."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from everos.config import Settings
from everos.service import (
    build_providers,
    describe_llm_tasks,
    resolve_embedding_settings,
)


def _write_example(root: Path, index: int) -> None:
    guide = Path(__file__).resolve().parents[2] / "docs" / "configuration.md"
    section = (
        guide.read_text(encoding="utf-8")
        .split("### Provider presets and capabilities\n", 1)[1]
        .split("\n### ", 1)[0]
    )
    example = section.split("```toml\n")[index].split("```", 1)[0]
    (root / "everos.toml").write_text(example, encoding="utf-8")


async def test_deepinfra_preset_shares_only_its_own_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_example(tmp_path, 1)
    monkeypatch.setenv("EVEROS_PROVIDERS__HOSTED__API_KEY", "hosted-key")
    requests: list[httpx.Request] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "object": "list",
                    "model": "Qwen/Qwen3-Embedding-4B",
                    "data": [
                        {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}
                    ],
                },
            )
        return httpx.Response(200, request=request, json={"scores": [0.8]})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    clients = build_providers(
        Settings(
            _everos_root=tmp_path, llm={"api_key": "chat-key"}, embedding={"dim": 2}
        )
    )
    assert clients.embedding is not None and clients.rerank is not None
    await clients.embedding.embed_query("query")
    assert await clients.rerank.rerank("query", ["first"]) == [(0, 0.8)]
    assert [str(request.url) for request in requests] == [
        "https://api.deepinfra.com/v1/openai/embeddings",
        "https://api.deepinfra.com/v1/inference/Qwen/Qwen3-Reranker-4B",
    ]
    for request in requests:
        assert request.headers["Authorization"] == "Bearer hosted-key"


async def test_dashscope_preset_uses_native_rerank_and_compatible_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_PROVIDERS__HOSTED__PRESET", "dashscope")
    settings = Settings(
        providers={"hosted": {"api_key": "hosted-key"}},
        llm={"provider_ref": "hosted"},
        embedding={"provider_ref": "hosted"},
        rerank={"provider_ref": "hosted", "model": "gte-rerank-v2"},
    )
    compat = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert {task.settings.base_url for task in describe_llm_tasks(settings)} == {compat}
    assert resolve_embedding_settings(settings).base_url == compat

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        assert str(request.url) == (
            "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
        )
        assert request.headers["Authorization"] == "Bearer hosted-key"
        return httpx.Response(
            200,
            request=request,
            json={"output": {"results": [{"index": 0, "relevance_score": 0.8}]}},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    rerank = build_providers(settings).rerank
    assert rerank is not None
    assert await rerank.rerank("query", ["first"]) == [(0, 0.8)]


@pytest.mark.parametrize(
    ("headers", "title"),
    [({}, "EverOS"), ({"x-title": "Custom"}, "Custom")],
)
async def test_trustedrouter_preset_sends_its_own_key_and_title(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], title: str
) -> None:
    settings = Settings(
        providers={
            "hosted": {
                "preset": "trustedrouter",
                "api_key": "hosted-key",
                "headers": headers,
            },
            "other": {"preset": "openrouter", "api_key": "other-key"},
        },
        llm={"provider_ref": "hosted", "search": {"provider_ref": "other"}},
        embedding={
            "provider_ref": "hosted",
            "model": "qwen/qwen3-embedding-4b",
            "dim": 2,
        },
    )
    tasks = {task.task: task for task in describe_llm_tasks(settings)}
    assert tasks["episode"].settings.base_url == "https://api.trustedrouter.com/v1"
    assert tasks["search"].settings.base_url == "https://openrouter.ai/api/v1"
    assert settings.providers["other"].headers == {}

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        assert str(request.url) == "https://api.trustedrouter.com/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer hosted-key"
        assert request.headers.get_list("X-Title") == [title]
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": "qwen/qwen3-embedding-4b",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    embedding = build_providers(settings).embedding
    assert embedding is not None
    assert len(await embedding.embed_query("query")) == 2


def test_documented_gateway_uses_only_compatible_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_example(tmp_path, 2)
    monkeypatch.setenv("EVEROS_PROVIDERS__GATEWAY__API_KEY", "shared-key")
    monkeypatch.setenv(
        "EVEROS_PROVIDERS__GATEWAY__ENDPOINTS__TEXT__CAPABILITIES", '["chat"]'
    )
    settings = Settings(_everos_root=tmp_path)
    assert {task.host for task in describe_llm_tasks(settings)} == {"chat.example"}
    assert resolve_embedding_settings(settings).base_url == "https://vectors.example/v1"
