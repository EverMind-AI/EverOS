"""A named rerank connection isolates its request from a borrowed client."""

from __future__ import annotations

import httpx
import pytest

from everos.component.rerank import (
    DashScopeRerankProvider,
    DeepInfraRerankProvider,
    VllmRerankProvider,
)


@pytest.mark.parametrize(
    ("adapter", "model", "body"),
    [
        (DeepInfraRerankProvider, "ranker", {"scores": [0.8]}),
        (
            VllmRerankProvider,
            "ranker",
            {"results": [{"index": 0, "relevance_score": 0.8}]},
        ),
        (
            DashScopeRerankProvider,
            "gte-rerank-v2",
            {"output": {"results": [{"index": 0, "relevance_score": 0.8}]}},
        ),
    ],
)
@pytest.mark.parametrize("api_key", ["", "chosen-key"], ids=["anonymous", "bearer"])
async def test_named_request_does_not_inherit_client_identity(
    adapter: type[
        DeepInfraRerankProvider | VllmRerankProvider | DashScopeRerankProvider
    ],
    model: str,
    body: dict[str, object],
    api_key: str,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == (
            f"Bearer {api_key}" if api_key else None
        )
        assert request.headers["X-Tenant"] == "chosen-tenant"
        assert "X-Unrelated" not in request.headers
        assert "Cookie" not in request.headers
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle),
        headers={"Authorization": "Bearer ambient", "X-Unrelated": "ambient-header"},
        auth=("ambient-user", "ambient-password"),
        cookies={"session": "ambient-session"},
    ) as client:
        provider = adapter(
            model=model,
            api_key=api_key,
            base_url="https://rank.test",
            headers={"X-Tenant": "chosen-tenant"},
            http_client=client,
        )
        assert await provider.rerank("q", ["doc"]) == [(0, 0.8)]
        assert not client.is_closed
