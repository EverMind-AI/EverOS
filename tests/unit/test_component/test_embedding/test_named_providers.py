"""Named embedding routes use explicit connection settings and isolated transport."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from everos.component.embedding import build_embedding_provider
from everos.config import Settings


def _resolve(settings: Settings):
    from everos.component.embedding import resolve_embedding_settings

    return resolve_embedding_settings(settings)


_PROVIDER = {
    "api_key": "named-key",
    "headers": {"X-Tenant": "private-tenant"},
    "endpoints": {
        "vectors": {"base_url": "https://vectors.test/v1", "api_type": "openai"},
        "rank": {"base_url": "https://rank.test", "api_type": "vllm_rerank"},
    },
}


def test_named_embedding_replaces_only_shipped_connection(tmp_path: Path) -> None:
    (tmp_path / "everos.toml").write_text('[embedding]\nprovider_ref = "lab"\n')
    resolved = _resolve(Settings(_everos_root=tmp_path, providers={"lab": _PROVIDER}))
    assert resolved.base_url == "https://vectors.test/v1"
    assert resolved.api_key.get_secret_value() == "named-key"
    assert resolved.sources["base_url"] == "providers.lab.endpoints.vectors"
    assert "private-tenant" not in repr(resolved)
    assert resolved.model == "Qwen/Qwen3-Embedding-4B"


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_inline_fields_override_named_independently(blank: str | None) -> None:
    resolved = _resolve(
        Settings(
            providers={"lab": _PROVIDER},
            embedding={
                "provider_ref": "lab",
                "base_url": "https://inline.test/v1",
                "api_key": blank,
            },
        )
    )
    assert resolved.base_url == "https://inline.test/v1"
    assert resolved.api_key.get_secret_value() == "named-key"
    assert resolved.sources["base_url"] == "embedding"


@pytest.mark.parametrize(
    "embedding,providers,match",
    [
        ({"endpoint": "vectors"}, {}, "provider_ref"),
        ({"provider_ref": "missing"}, {}, "unknown provider"),
        (
            {"provider_ref": "lab", "endpoint": "missing"},
            {"lab": _PROVIDER},
            "unknown endpoint",
        ),
        (
            {"provider_ref": "lab", "endpoint": "rank"},
            {"lab": _PROVIDER},
            "requires openai",
        ),
        ({"provider_ref": "lab"}, {"lab": {"endpoints": {}}}, "one openai endpoint"),
        (
            {"provider_ref": "lab"},
            {
                "lab": {
                    "endpoints": {
                        "first": {"base_url": "https://first.test"},
                        "second": {"base_url": "https://second.test"},
                    }
                }
            },
            "first, second",
        ),
        ({"provider_ref": "lab"}, {"lab": {"base_url": "https://lab.test"}}, "api_key"),
    ],
)
def test_named_embedding_errors_are_eager(embedding, providers, match) -> None:
    with pytest.raises(ValueError, match=match):
        _resolve(Settings(embedding=embedding, providers=providers))


def test_embedding_rejects_scenarios() -> None:
    with pytest.raises(ValueError):
        Settings(embedding={"search": {"model": "other"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", ["bearer", "none"])
async def test_named_transport_isolated_and_batches(
    monkeypatch: pytest.MonkeyPatch, auth: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key")
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "X-Ambient: ambient-secret\nAuthorization: Bearer ambient-key",
    )
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        data = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": [float(text), 2.0, 3.0],
                    }
                    for i, text in enumerate(data["input"])
                ],
                "model": "vectors",
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    provider_settings = {
        **_PROVIDER,
        "endpoints": {
            "vectors": {
                "base_url": "https://vectors.test/v1",
                "auth": auth,
            }
        },
    }
    if auth == "none":
        provider_settings.pop("api_key")
    resolved = _resolve(
        Settings(
            providers={"lab": provider_settings},
            embedding={
                "provider_ref": "lab",
                "model": "vectors",
                "dim": 2,
                "dimensions": 3,
                "batch_size": 2,
                "max_retries": 0,
            },
        )
    )
    provider = build_embedding_provider(resolved)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        await provider._client.close()
        provider._client = provider._client.with_options(http_client=client)
        assert await provider.embed_batch(["1", "2", "3"]) == [
            [1.0, 2.0],
            [2.0, 2.0],
            [3.0, 2.0],
        ]
    assert len(requests) == 2
    for request in requests:
        assert str(request.url) == "https://vectors.test/v1/embeddings"
        assert request.headers["X-Tenant"] == "private-tenant"
        assert request.headers.get("Authorization") == (
            "Bearer named-key" if auth == "bearer" else None
        )
        assert "X-Ambient" not in request.headers
        assert "OpenAI-Organization" not in request.headers
        assert "OpenAI-Project" not in request.headers
        assert json.loads(request.content)["dimensions"] == 3


@pytest.mark.parametrize(
    "url", ["relative/path/private-key", "ftp://private-key@host", "https:private-key"]
)
def test_named_inline_url_is_validated_without_echoing_secrets(url: str) -> None:
    with pytest.raises(ValueError) as error:
        _resolve(
            Settings(
                providers={"lab": _PROVIDER},
                embedding={
                    "provider_ref": "lab",
                    "base_url": url,
                },
            )
        )
    assert "embedding" in str(error.value)
    assert "private-key" not in str(error.value)


@pytest.mark.asyncio
async def test_named_failure_hides_upstream_secret_and_preserves_error_class() -> None:
    from everos.core.errors import EmbeddingInputError

    provider = build_embedding_provider(
        _resolve(
            Settings(
                providers={"lab": _PROVIDER},
                embedding={"provider_ref": "lab", "max_retries": 0},
            )
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                401, json={"error": {"message": "named-key private-tenant"}}
            )
        )
    ) as client:
        await provider._client.close()
        provider._client = provider._client.with_options(http_client=client)
        with pytest.raises(EmbeddingInputError) as error:
            await provider.embed("hello")
    assert "401" in str(error.value)
    assert "named-key" not in str(error.value)
    assert "private-tenant" not in str(error.value)
    assert error.value.__suppress_context__


@pytest.mark.asyncio
async def test_named_query_does_not_wait_for_a_write_and_sdk_retries() -> None:
    import asyncio

    entered = asyncio.Event()
    release = asyncio.Event()
    query_attempts = 0

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal query_attempts
        data = json.loads(request.content)
        if data["input"] == ["write"]:
            entered.set()
            await release.wait()
        else:
            query_attempts += 1
            if query_attempts == 1:
                return httpx.Response(
                    503,
                    headers={"retry-after-ms": "1"},
                    json={"error": {"message": "busy"}},
                )
        return httpx.Response(
            200,
            json={"data": [{"embedding": [1.0, 2.0], "index": 0}], "model": "vectors"},
        )

    provider = build_embedding_provider(
        _resolve(
            Settings(
                providers={"lab": _PROVIDER},
                embedding={
                    "provider_ref": "lab",
                    "dim": 2,
                    "max_concurrent": 1,
                    "query_max_concurrent": 1,
                    "max_retries": 1,
                },
            )
        )
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        await provider._client.close()
        provider._client = provider._client.with_options(http_client=client)
        write = asyncio.create_task(provider.embed("write"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            assert await asyncio.wait_for(provider.embed_query("query"), timeout=2) == [
                1.0,
                2.0,
            ]
            assert query_attempts == 2
        finally:
            release.set()
            await write


def test_named_embedding_env_and_inline_fields_respect_loader_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "everos.toml").write_text(
        '[embedding]\nprovider_ref = "lab"\nbase_url = "https://api.deepinfra.com/v1/openai"\n'
    )
    monkeypatch.setenv("EVEROS_EMBEDDING__API_KEY", "environment-key")
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__API_KEY", "provider-environment-key")
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__BASE_URL", "https://provider.test/v1")
    resolved = _resolve(Settings(_everos_root=tmp_path))
    assert resolved.base_url == "https://api.deepinfra.com/v1/openai"
    assert resolved.api_key.get_secret_value() == "environment-key"
    assert resolved.sources["api_key"] == "embedding"
    resolved = _resolve(
        Settings(_everos_root=tmp_path, embedding={"api_key": "init-key"})
    )
    assert resolved.api_key.get_secret_value() == "init-key"


def test_named_embedding_reference_from_environment_discards_shipped_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVEROS_EMBEDDING__PROVIDER_REF", "lab")
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__API_KEY", "provider-environment-key")
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__BASE_URL", "https://provider.test/v1")
    resolved = _resolve(Settings(_everos_root=tmp_path))
    assert resolved.base_url == "https://provider.test/v1"
    assert resolved.api_key.get_secret_value() == "provider-environment-key"
