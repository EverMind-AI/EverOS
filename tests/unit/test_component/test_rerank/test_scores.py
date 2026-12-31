"""Rerank providers reject scores that cannot be ordered reliably."""

from __future__ import annotations

import httpx
import pytest

from everos.component.rerank import (
    DashScopeRerankProvider,
    DeepInfraRerankProvider,
    RerankServiceError,
    VllmRerankProvider,
)


@pytest.mark.parametrize(
    ("adapter", "body"),
    [
        (DeepInfraRerankProvider, {"scores": [["NaN"]]}),
        (VllmRerankProvider, {"results": [{"index": 0, "relevance_score": "inf"}]}),
        (
            DashScopeRerankProvider,
            {"output": {"results": [{"index": 0, "relevance_score": "-1e999"}]}},
        ),
        (DeepInfraRerankProvider, {"scores": [10**400]}),
    ],
)
async def test_reject_non_finite_score(
    adapter: type[
        DeepInfraRerankProvider | VllmRerankProvider | DashScopeRerankProvider
    ],
    body: dict[str, object],
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = adapter(
            model="gte-rerank-v2",
            api_key="test-key",
            base_url="https://rank.test",
            http_client=client,
        )
        with pytest.raises(RerankServiceError, match="finite"):
            await provider.rerank("query", ["document"])
