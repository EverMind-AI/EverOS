"""Remote validation bounds waiting and keeps results free of request data."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from everos.component.preflight import check_model_routes
from everos.config import Settings


async def test_deadline_releases_slots_and_preserves_other_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = 0

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        nonlocal cancelled
        if request.url.host == "rank.test":
            return httpx.Response(
                200,
                request=request,
                json={"results": [{"index": 0, "relevance_score": 0.9}]},
            )
        try:
            await asyncio.Event().wait()
        finally:
            cancelled += 1
        raise AssertionError("stalled request resumed unexpectedly")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    settings = Settings(
        llm={"api_key": "test-only", "base_url": "https://chat.test"},
        rerank={"provider": "vllm", "base_url": "https://rank.test"},
    )
    results = await check_model_routes(settings, remote=True, timeout_seconds=1.0)
    assert cancelled > 0, results
    assert ("timeout", "llm.language") in results
    assert any(
        status == "ok" and "rerank.episode" in labels for status, labels in results
    )
    assert "test-only" not in str(results)


async def test_equal_chat_routes_share_a_call_and_disabled_clients_stay_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(
            401, request=request, json={"error": {"message": "refused"}}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    settings = Settings(
        llm={
            "api_key": "test-only",
            "base_url": "https://chat.test/v1",
            "temperature": 0.0,
            "max_tokens": 64,
            "language": {"timeout_seconds": 60},
        },
    )
    results = await check_model_routes(settings, remote=True)
    assert calls == ["chat.test"]
    [(status, labels)] = results
    assert status == "failed"
    assert "llm.episode" in labels and "llm.decider" in labels
