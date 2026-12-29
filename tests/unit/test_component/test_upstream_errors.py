"""Provider failures retain their class and expose bounded, masked upstream detail.

Only the HTTP transport is replaced; SDK status handling and provider retry loops
run normally. The echoed credential crosses the 500-character boundary so masking
after truncation cannot satisfy the assertions.
"""

from __future__ import annotations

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

_KEY = "synthetic-upstream-secret-credential"
_PROVIDERS = [
    (OpenAIProvider, "llm"),
    (OpenAIEmbeddingProvider, "embedding"),
    (DeepInfraRerankProvider, "rerank"),
    (VllmRerankProvider, "rerank"),
    (DashScopeRerankProvider, "rerank"),
]


class _Reply(BaseModel):
    answer: str


@pytest.mark.parametrize("provider_type,service", _PROVIDERS)
@pytest.mark.parametrize("failure", [401, 400, 503, "timeout", "connection"])
async def test_upstream_detail_is_masked_and_preserves_exception_class(
    provider_type: type, service: str, failure: int | str
) -> None:
    calls: list[httpx.Request] = []
    prefix = "upstream rejected: ".ljust(490, "x")

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        echoed = request.headers["Authorization"].removeprefix("Bearer ")
        body = prefix + echoed + "y" * 50
        if failure == "timeout":
            raise httpx.ReadTimeout(body, request=request)
        if failure == "connection":
            raise httpx.ConnectError(body, request=request)
        return httpx.Response(failure, text=body)

    expected = RerankServiceError
    if service == "llm":
        expected = LLMCallError
    elif service == "embedding":
        expected = (
            EmbeddingInputError if failure in (400, 401) else EmbeddingServiceError
        )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = provider_type(
            model="gte-rerank-v2",
            api_key=_KEY,
            base_url="https://upstream.invalid/v1",
            max_retries=0,
            http_client=client,
        )
        with capture_logs() as logs, pytest.raises(expected) as caught:
            if service == "llm":
                await provider.achat(
                    [LLMMessage(role="user", content="hello")],
                    response_format=_Reply,
                )
            elif service == "embedding":
                await provider.embed("hello")
            else:
                await provider.rerank("hello", ["document"])

    assert len(calls) == 1
    assert calls[0].headers["Authorization"] == f"Bearer {_KEY}"
    assert type(caught.value) is expected
    upstream = getattr(caught.value, "upstream", None)
    assert upstream is not None, "the upstream failure detail was lost"
    assert upstream.service == service
    assert upstream.status == (failure if isinstance(failure, int) else None)
    assert upstream.message
    assert len(upstream.message) <= 500
    assert "synthetic-" not in upstream.message + repr(logs)
    if isinstance(failure, int) or service == "rerank":
        assert upstream.message == prefix + "***" + "y" * 7
    if service == "llm":
        assert caught.value.reason == "transport"


@pytest.mark.parametrize(
    "provider_type",
    [DeepInfraRerankProvider, VllmRerankProvider, DashScopeRerankProvider],
)
@pytest.mark.parametrize("last_failure", [401, 429, 503, "connection"])
async def test_rerank_retry_preserves_last_failure(
    provider_type: type, last_failure: int | str
) -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, text=f"first error {_KEY}")
        if last_failure == "connection":
            raise httpx.ConnectError(f"last error {_KEY}", request=request)
        return httpx.Response(last_failure, text=f"last error {_KEY}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = provider_type(
            model="gte-rerank-v2",
            api_key=_KEY,
            base_url="https://upstream.invalid",
            max_retries=1,
            http_client=client,
        )
        with pytest.raises(RerankServiceError) as caught:
            await provider.rerank("hello", ["document"])
    assert len(calls) == 2
    upstream = caught.value.upstream
    assert upstream is not None
    assert upstream.service == "rerank"
    assert upstream.status == (last_failure if isinstance(last_failure, int) else None)
    assert upstream.message == "last error ***"


async def test_parser_translation_preserves_upstream_detail() -> None:
    from io import BytesIO

    from everalgo.types import RawFile
    from PIL import Image

    from everos.component.parser import aparse_file
    from everos.core.errors import LLMServiceError

    # A real image makes everalgo invoke its LLM contract through aparse_file.
    content = BytesIO()
    Image.new("RGB", (1, 1)).save(content, format="PNG")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"invalid key {_KEY}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAIProvider(
            model="test",
            api_key=_KEY,
            base_url="https://upstream.invalid/v1",
            max_retries=0,
            http_client=client,
        )
        with pytest.raises(LLMServiceError) as caught:
            await aparse_file(
                RawFile(content=content.getvalue(), extension="png"), llm=provider
            )
    assert type(caught.value) is LLMServiceError
    assert isinstance(caught.value.__cause__, LLMCallError)
    assert caught.value.upstream is caught.value.__cause__.upstream
    assert caught.value.upstream is not None
    assert caught.value.upstream.service == "llm"
    assert caught.value.upstream.status == 401
    assert caught.value.upstream.message == "invalid key ***"
