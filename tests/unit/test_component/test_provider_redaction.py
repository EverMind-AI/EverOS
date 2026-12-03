"""Real SDK/HTTP errors cannot expose credentials; requests keep original values."""

from __future__ import annotations

import base64
import json
import traceback

import httpx
import pytest
from everalgo.llm import LLMMessage
from pydantic import BaseModel
from structlog.testing import capture_logs

from everos.component.embedding.openai_provider import OpenAIEmbeddingProvider
from everos.component.llm import LLMCallError, OpenAIProvider
from everos.component.rerank.dashscope_provider import DashScopeRerankProvider
from everos.component.rerank.deepinfra_provider import DeepInfraRerankProvider
from everos.component.rerank.vllm_provider import VllmRerankProvider
from everos.core.errors import (
    EmbeddingInputError,
    EmbeddingServiceError,
    RerankServiceError,
)

KEY = "sk-synthetic-provider-credential"
HEADER = "synthetic-header-credential"
PASSWORD = "synthetic-url-password"
QUERY = "synthetic-url-query"


class Reply(BaseModel):
    answer: int


@pytest.mark.parametrize("failure", ["validation", "refusal", "no_content", "http"])
# A configured credential is masked however short it is.
@pytest.mark.parametrize("secret", ["synthetic-extra-credential", "abcde"])
async def test_llm_extra_credentials_cannot_escape_reply_errors(
    failure: str, secret: str
) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        echoed = request.headers["X-Gateway"]
        if failure == "http":
            return httpx.Response(400, json={"error": {"message": echoed}})
        message = {"role": "assistant", "content": json.dumps({"answer": echoed})}
        if failure == "refusal":
            message["refusal"] = "refused"
        elif failure == "no_content":
            message["content"] = None
        return httpx.Response(
            200,
            json={
                "id": "test",
                "model": echoed,
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAIProvider(
            model="test",
            api_key=KEY,
            base_url="https://example.invalid/v1",
            max_retries=0,
            invalid_reply_retries=0,
            http_client=client,
            extra={
                "extra_headers": {"X-Gateway": secret},
                "extra_body": {"credential": secret},
            },
        )
        with capture_logs() as logs, pytest.raises(LLMCallError) as caught:
            await provider.achat(
                [LLMMessage(role="user", content="hello")], response_format=Reply
            )
    assert len(requests) == 1
    assert requests[0].headers["X-Gateway"] == secret
    assert json.loads(requests[0].content)["credential"] == secret
    assert secret not in "".join(traceback.format_exception(caught.value)) + repr(logs)
    assert caught.value.__cause__ is None
    expected_reason = {
        "validation": "invalid_reply",
        "refusal": "refusal",
        "no_content": "no_content",
        "http": "transport",
    }
    assert caught.value.reason == expected_reason[failure]


@pytest.mark.parametrize(
    "provider_type",
    [DeepInfraRerankProvider, VllmRerankProvider, DashScopeRerankProvider],
)
async def test_rerank_bad_score_hides_credentials_in_conversion_error(
    provider_type: type,
) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        secret = request.headers["Authorization"].removeprefix("Bearer ")
        body = {"results": [{"index": 0, "relevance_score": secret}]}
        if provider_type is DeepInfraRerankProvider:
            body = {"scores": [secret]}
        elif provider_type is DashScopeRerankProvider:
            body = {"output": body}
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = provider_type(
            model="gte-rerank-v2",
            api_key=KEY,
            base_url="https://example.invalid",
            max_retries=0,
            http_client=client,
        )
        expected = (
            ValueError
            if provider_type is DeepInfraRerankProvider
            else RerankServiceError
        )
        with pytest.raises(expected) as caught:
            await provider.rerank("query", ["document"])
    assert len(requests) == 1
    assert requests[0].headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__cause__ is None


@pytest.mark.parametrize(
    "provider_type,failure",
    [
        (provider, failure)
        for provider in (
            OpenAIProvider,
            OpenAIEmbeddingProvider,
            DeepInfraRerankProvider,
            VllmRerankProvider,
            DashScopeRerankProvider,
        )
        for failure in ("401", "500", "transport", "malformed")
        if not (provider is OpenAIEmbeddingProvider and failure == "malformed")
    ],
)
@pytest.mark.parametrize("credential", ["key", "header", "url", "url_auth"])
async def test_provider_errors_and_logs_hide_configured_credentials(
    provider_type: type,
    credential: str,
    failure: str,
) -> None:
    url = "https://example.invalid/v1"
    if credential in ("url", "url_auth"):
        url = f"https://username:{PASSWORD}@example.invalid/v1?token={QUERY}"
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if credential == "url":
            echoed = str(request.url)
        elif credential == "header":
            echoed = request.headers["X-Custom"]
        else:
            echoed = request.headers["Authorization"]
        if failure == "transport":
            raise httpx.ConnectError(
                f"upstream connection failed: {echoed}", request=request
            )
        if failure != "malformed":
            return httpx.Response(int(failure), json={"error": {"message": echoed}})
        if provider_type is OpenAIProvider:
            return httpx.Response(
                200, json={"id": "test", "model": echoed, "choices": []}
            )
        return httpx.Response(200, json={"error": echoed})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), headers={"X-Custom": HEADER}
    ) as client:
        kwargs = dict(
            model="gte-rerank-v2",
            api_key=KEY,
            base_url=url,
            max_retries=0,
            http_client=client,
        )
        if provider_type is OpenAIProvider:
            kwargs["invalid_reply_retries"] = 0
            kwargs["extra"] = {"extra_headers": {"X-Custom": HEADER}}
        provider = provider_type(**kwargs)
        with (
            capture_logs() as logs,
            pytest.raises(
                (
                    LLMCallError,
                    EmbeddingInputError,
                    EmbeddingServiceError,
                    RerankServiceError,
                )
            ) as caught,
        ):
            if provider_type is OpenAIProvider:
                await provider.achat(
                    [LLMMessage(role="user", content="hello")], response_format=Reply
                )
            elif provider_type is OpenAIEmbeddingProvider:
                await provider.embed("hello")
            else:
                await provider.rerank("hello", ["document"])
    assert len(requests) == 1
    request = requests[0]
    assert request.headers["X-Custom"] == HEADER
    basic_token = base64.b64encode(f"username:{PASSWORD}".encode()).decode()
    if credential in ("url", "url_auth"):
        assert request.url.password == PASSWORD
        assert QUERY in str(request.url)
        assert request.headers["Authorization"] == f"Basic {basic_token}"
    else:
        assert request.headers["Authorization"] == f"Bearer {KEY}"
    displayed = (
        "".join(traceback.format_exception(caught.value))
        + repr(logs)
        + repr(caught.value.upstream)
    )
    current = caught.value
    while current is not None:
        displayed += str(current)
        current = current.__cause__
    for secret in (KEY, HEADER, PASSWORD, QUERY, basic_token):
        assert secret not in displayed
    if failure == "401" and provider_type is OpenAIEmbeddingProvider:
        assert isinstance(caught.value, EmbeddingInputError)
    if failure == "500" and provider_type is OpenAIEmbeddingProvider:
        assert isinstance(caught.value, EmbeddingServiceError)
    if (
        provider_type in (DeepInfraRerankProvider, VllmRerankProvider)
        and failure in ("401", "500")
    ) or (provider_type is OpenAIProvider and failure == "malformed"):
        assert logs
    if logs:
        assert any(
            log["event"] in ("rerank_http_error", "llm_attempt_failed") for log in logs
        )


@pytest.mark.parametrize(
    "provider_type",
    [DeepInfraRerankProvider, VllmRerankProvider, DashScopeRerankProvider],
)
@pytest.mark.parametrize("status", [401, 429, 500])
async def test_rerank_masks_complete_body_before_truncating(
    provider_type: type, status: int
) -> None:
    secret = "synthetic-cut-boundary-credential"
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, text="x" * 190 + request.headers["X-Routing"])

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), headers={"X-Routing": secret}
    ) as client:
        provider = provider_type(
            model="gte-rerank-v2",
            api_key=KEY,
            base_url="https://example.invalid",
            max_retries=0,
            http_client=client,
        )
        with capture_logs() as logs, pytest.raises(RerankServiceError) as caught:
            await provider.rerank("query", ["document"])
    assert len(calls) == 1
    assert calls[0].headers["X-Routing"] == secret
    displayed = (
        repr(logs)
        + str(caught.value)
        + repr(caught.value)
        + repr(caught.value.upstream)
        + "".join(traceback.format_exception(caught.value))
    )
    assert "synthetic-" not in displayed
    assert "x" * 190 + "***" in displayed


async def test_call_extra_credentials_are_local_to_concurrent_requests() -> None:
    import asyncio
    from copy import deepcopy
    from urllib.parse import quote

    extras = [
        {
            "extra_headers": {"X-Routing": f"synthetic-call-{i}-header/+%"},
            "extra_query": {"token": f"synthetic-call-{i}-query/+%"},
            "extra_body": {"nested": {"password": f"synthetic-call-{i}-body/+%"}},
        }
        for i in range(2)
    ]
    before = deepcopy(extras)
    calls = []
    arrived = asyncio.Event()

    async def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 2:
            arrived.set()
        await asyncio.wait_for(arrived.wait(), timeout=5)
        values = [
            request.headers["X-Routing"],
            request.url.params["token"],
            json.loads(request.content)["nested"]["password"],
        ]
        echoed = " ".join(
            v + " " + quote(v, safe="") + " " + base64.b64encode(v.encode()).decode()
            for v in values
        )
        return httpx.Response(401, json={"error": {"message": echoed}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAIProvider(
            model="test",
            api_key=KEY,
            base_url="https://example.invalid",
            max_retries=0,
            http_client=client,
        )

        async def invoke(extra: dict) -> Exception:
            try:
                await provider.achat(
                    [LLMMessage(role="user", content="hello")],
                    response_format=Reply,
                    **extra,
                )
            except LLMCallError as exc:
                return exc
            raise AssertionError("upstream failure did not raise")

        errors = await asyncio.gather(*(invoke(extra) for extra in extras))
    assert len(calls) == 2
    assert extras == before
    for request, extra in zip(calls, before, strict=True):
        assert request.headers["X-Routing"] == extra["extra_headers"]["X-Routing"]
        assert request.url.params["token"] == extra["extra_query"]["token"]
        assert json.loads(request.content)["nested"] == extra["extra_body"]["nested"]
    for error in errors:
        assert "synthetic-call-" not in "".join(traceback.format_exception(error))
        assert error.upstream is not None
        assert "synthetic-call-" not in error.upstream.message
        assert error.__cause__ is None
