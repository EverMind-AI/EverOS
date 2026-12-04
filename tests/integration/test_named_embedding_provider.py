"""The runtime, startup probe, and rebuilt index agree on the selected embedding."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from everos.config import Settings
from everos.service import build_application, build_providers


def _settings(root: Path, gateway: str) -> Settings:
    (root / "everos.toml").write_text(
        f"""
[llm]
api_key = "chat-only"
[embedding]
provider_ref = "gateway"
model = "embed-v1"
dim = 2
[providers.gateway]
api_key = "embedding-only"
base_url = "https://{gateway}/v1"
headers = {{ "X-Tenant" = "vectors" }}
""",
        encoding="utf-8",
    )
    return Settings(_everos_root=root)


async def test_runtime_probe_and_rebuild_share_the_named_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from everos import service

    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    requests: list[httpx.Request] = []

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "object": "list",
                "model": "embed-v1",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    first = _settings(tmp_path, "first.test")
    provider = build_providers(first).embedding
    assert provider is not None
    await provider.embed("document")
    await provider.embed_query("search")
    app = build_application(first)
    async with app.ops.index_session(exclusive=True):
        pass
    assert len(requests) == 3  # write, query, and the fresh index's dimension probe
    for request in requests:
        assert str(request.url) == "https://first.test/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer embedding-only"
        assert request.headers["X-Tenant"] == "vectors"
        assert json.loads(request.content)["model"] == "embed-v1"

    second = _settings(tmp_path, "second.test")
    resolved = service.resolve_embedding_settings(second)
    assert await service.embedding_endpoint_warning(second, tmp_path, resolved)
    app = build_application(second)
    async with app.ops.index_session(exclusive=True, verify=False, ensure=False):
        await app.ops.cascade_rebuild()
    assert await service.embedding_endpoint_warning(second, tmp_path, resolved) is None


async def test_incomplete_rebuild_leaves_embedding_unattested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from everos.core.errors import EmbeddingProvenanceError
    from everos.infra.cascade import CascadeAdmin
    from everos.infra.persistence import MemoryRoot
    from everos.infra.persistence.factories import build_derived_index

    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    settings = _settings(tmp_path, "first.test")
    app = build_application(settings)
    original = CascadeAdmin.queue_summary

    async def partial(admin: CascadeAdmin):
        return replace(await original(admin), failed_permanent=1)

    monkeypatch.setattr(CascadeAdmin, "queue_summary", partial)
    async with app.ops.index_session(exclusive=True, verify=False, ensure=False):
        with pytest.raises(EmbeddingProvenanceError, match="rebuild incomplete"):
            await app.ops.cascade_rebuild()
    index = build_derived_index(settings, MemoryRoot(tmp_path))
    try:
        await index.connect()
        assert await index.read_embedding_model() is None
        assert await index.read_embedding_endpoint() is None
    finally:
        await index.shutdown()
