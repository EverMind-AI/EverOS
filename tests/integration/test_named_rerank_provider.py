"""Named rerank connections reach the existing wire adapters through bootstrap."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path

import httpx
import pytest

from everos.config import Settings
from everos.service import build_providers


@pytest.fixture
def documented_settings(
    override_key: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Settings:
    guide = Path(__file__).resolve().parents[2] / "docs" / "configuration.md"
    section = guide.read_text(encoding="utf-8").split(
        "#### Shared rerank connection\n", 1
    )[1]
    example = section.split("```toml\n", 1)[1].split("```", 1)[0]
    (tmp_path / "everos.toml").write_text(
        example + '\n[llm]\napi_key = "chat-only"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("EVEROS_PROVIDERS__GATEWAY__API_KEY", "rerank-only")
    if override_key is not None:
        monkeypatch.setenv("EVEROS_RERANK__API_KEY", override_key)
    return Settings(_everos_root=tmp_path)


@pytest.mark.parametrize("override_key", [None, "   ", "inline-rerank-key"])
async def test_documented_deepinfra_connection_on_the_wire(
    override_key: str | None,
    documented_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, request=request, json={"scores": [0.2, 0.8]})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    provider = build_providers(documented_settings).rerank
    assert provider is not None
    assert await provider.rerank("query", ["first", "second"]) == [(1, 0.8), (0, 0.2)]
    (request,) = requests
    assert str(request.url) == "https://rank.test/inference/Qwen/Qwen3-Reranker-4B"
    assert (
        request.headers["Authorization"]
        == f"Bearer {(override_key or '').strip() or 'rerank-only'}"
    )
    assert request.headers["X-Tenant"] == "ranking"
    payload = json.loads(request.content)
    assert payload["queries"][0].endswith("<Query>: query\n")
    assert len(payload["documents"]) == 2


async def test_named_vllm_can_send_anonymous_requests_with_provider_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        _everos_root=tmp_path,
        llm={"api_key": "chat-only"},
        providers={
            "gateway": {
                "api_key": "provider-key",
                "headers": {"X-Tenant": "ranking"},
                "endpoints": {
                    "rank": {
                        "api_type": "vllm_rerank",
                        "base_url": "https://rank.test/v1?tenant=example",
                        "auth": "none",
                    }
                },
            }
        },
        rerank={"provider": "vllm", "provider_ref": "gateway", "api_key": "inline-key"},
    )

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        assert str(request.url) == "https://rank.test/v1/rerank?tenant=example"
        assert "Authorization" not in request.headers
        assert request.headers["X-Tenant"] == "ranking"
        assert json.loads(request.content) == {
            "model": "Qwen/Qwen3-Reranker-4B",
            "query": "query",
            "documents": ["first"],
        }
        return httpx.Response(
            200,
            request=request,
            json={"results": [{"index": 0, "relevance_score": 0.8}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    provider = build_providers(settings).rerank
    assert provider is not None
    assert await provider.rerank("query", ["first"]) == [(0, 0.8)]


@pytest.mark.parametrize("status", [200, 401])
async def test_named_dashscope_preserves_wire_format_and_redacts_provider_secrets(
    status: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from everos.core.errors import RerankServiceError

    settings = Settings(
        _everos_root=tmp_path,
        llm={"api_key": "chat-only"},
        providers={
            "gateway": {
                "api_key": "provider-key",
                "headers": {"X-Tenant": "tenant-secret"},
                "endpoints": {
                    "rank": {
                        "api_type": "dashscope_rerank",
                        "base_url": "https://dashscope.test",
                    }
                },
            }
        },
        rerank={
            "provider": "dashscope",
            "provider_ref": "gateway",
            "model": "gte-rerank-v2",
            "base_url": "https://override.test",
        },
    )

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        assert str(request.url) == (
            "https://override.test/api/v1/services/rerank/text-rerank/text-rerank"
        )
        assert request.headers["Authorization"] == "Bearer provider-key"
        assert request.headers["X-Tenant"] == "tenant-secret"
        assert json.loads(request.content) == {
            "model": "gte-rerank-v2",
            "input": {"query": "query", "documents": ["first"]},
            "parameters": {"return_documents": False, "top_n": 1},
        }
        body = (
            {"output": {"results": [{"index": 0, "relevance_score": 0.8}]}}
            if status == 200
            else {"message": "rejected provider-key and tenant-secret"}
        )
        return httpx.Response(status, request=request, json=body)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    provider = build_providers(settings).rerank
    assert provider is not None
    if status == 200:
        assert await provider.rerank("query", ["first"]) == [(0, 0.8)]
    else:
        with pytest.raises(RerankServiceError) as error:
            await provider.rerank("query", ["first"])
        assert error.value.upstream is not None
        assert error.value.upstream.status == 401
        assert "rejected" in error.value.upstream.message
        for detail in (str(error.value), error.value.upstream.message):
            assert "provider-key" not in detail
            assert "tenant-secret" not in detail


@pytest.mark.parametrize(
    ("rerank", "providers", "reason"),
    [
        ({"provider_ref": "unknown"}, {}, "unknown provider"),
        ({"endpoint": "rank"}, {}, "needs a provider_ref"),
        (
            {"provider_ref": "lab", "endpoint": "chat"},
            {"lab": {"endpoints": {"chat": {"base_url": "https://chat.test"}}}},
            r"requires deepinfra_rerank.*uses openai",
        ),
        (
            {"provider_ref": "lab"},
            {"lab": {"base_url": "https://chat.test"}},
            "needs one deepinfra_rerank",
        ),
        (
            {"provider_ref": "lab"},
            {
                "lab": {
                    "endpoints": {
                        "east": {
                            "api_type": "deepinfra_rerank",
                            "base_url": "https://east.test",
                        },
                        "west": {
                            "api_type": "deepinfra_rerank",
                            "base_url": "https://west.test",
                        },
                    }
                }
            },
            r"found 2.*east, west",
        ),
        (
            {"provider_ref": "lab", "endpoint": "missing"},
            {"lab": {"endpoints": {}}},
            "unknown endpoint",
        ),
        (
            {"provider_ref": "lab"},
            {
                "lab": {
                    "endpoints": {
                        "rank": {
                            "api_type": "deepinfra_rerank",
                            "base_url": "https://rank.test",
                        },
                    }
                }
            },
            "requires api_key",
        ),
    ],
)
def test_invalid_named_rerank_does_not_silently_disable_capability(
    tmp_path: Path,
    rerank: Mapping[str, object],
    providers: Mapping[str, object],
    reason: str,
) -> None:
    settings = Settings(
        _everos_root=tmp_path,
        llm={"api_key": "chat-only"},
        rerank=rerank,
        providers=providers,
    )
    with pytest.raises(ValueError, match=reason):
        build_providers(settings)


async def test_scenario_batches_share_a_budget_across_all_four_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        llm={"api_key": "chat"},
        rerank={
            "provider": "vllm",
            "base_url": "https://rank.test",
            "model": "episodes",
            "max_concurrent": 2,
            "batch_size": 1,
            "agent_case": {"model": "cases", "max_concurrent": 1},
            "agent_skill": {"model": "skills", "timeout_seconds": 5},
            "knowledge_topic": {"model": "topics", "base_url": "https://topic.test"},
        },
    )
    providers = build_providers(settings)
    calls = []
    active = peak = cases = case_peak = 0
    ready = asyncio.Event()

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        nonlocal active, peak, cases, case_peak
        model = json.loads(request.content)["model"]
        calls.append((model, request.url.host))
        active += 1
        cases += int(model == "cases")
        peak = max(peak, active)
        case_peak = max(case_peak, cases)
        if active == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=5)
        active -= 1
        cases -= int(model == "cases")
        return httpx.Response(
            200,
            request=request,
            json={"results": [{"index": 0, "relevance_score": 0.8}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    routes = ("agent_case", "episode", "agent_skill", "knowledge_topic")
    await asyncio.gather(
        *(providers.rerank_for(kind).rerank("query", ["a", "b"]) for kind in routes)
    )
    assert (peak, case_peak) == (2, 1)
    assert sorted(calls) == sorted(
        [
            ("cases", "rank.test"),
            ("episodes", "rank.test"),
            ("skills", "rank.test"),
            ("topics", "topic.test"),
        ]
        * 2
    )
