"""An input the embedder will never accept must not be retried.

Head-of-line blocking, measured: 8 rows carrying episodes longer than the embedding
model's context came back HTTP 400. Every provider error was wrapped as
``EmbeddingServiceError`` -- the retryable branch -- so the cascade worker retried each
one inline, slept its backoff while holding the worker slot, re-enqueued it across
scanner cycles, and the 220 healthy rows queued behind them waited. The retries could
not have helped: identical bytes to an identical endpoint return an identical 400.

The split pinned here is by status, not by exception type: 4xx is not uniformly
permanent (408 and 429 are transient) and 5xx is not uniformly transient in name only.
"""

from __future__ import annotations

import httpx
import openai
import pytest

from everos.component.embedding.openai_provider import (
    OpenAIEmbeddingProvider,
    _classify,
)
from everos.core.errors import (
    EmbeddingInputError,
    EmbeddingServiceError,
    ExternalServiceError,
    InvalidInputError,
)


class _StatusError(openai.OpenAIError):
    def __init__(self, status: int | None) -> None:
        self.status_code = status
        super().__init__(f"status {status}")


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 414, 422])
def test_input_rejections_are_permanent(status: int) -> None:
    """The provider is telling us about the payload; sending it again says the same."""
    err = _classify(_StatusError(status), message=f"status {status}")
    assert isinstance(err, EmbeddingInputError)
    assert not isinstance(err, ExternalServiceError)


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, None])
def test_service_failures_stay_retryable(status: int | None) -> None:
    """408 and 429 are 4xx and transient -- a bare `status >= 400` rule breaks both.

    ``None`` covers transport errors (connection reset, DNS), which carry no status and
    are the most retryable case of all.
    """
    err = _classify(_StatusError(status), message=f"status {status}")
    assert isinstance(err, EmbeddingServiceError)
    assert isinstance(err, ExternalServiceError)


def test_permanent_branch_is_not_under_external_service_error() -> None:
    """This is the property the cascade worker actually switches on.

    ``worker.py`` catches ``ExternalServiceError`` for the retry path and falls through
    to ``except Exception`` for permanent failure. Placing the new class anywhere under
    ``ExternalServiceError`` would restore the exact bug while looking fixed.
    """
    assert issubclass(EmbeddingInputError, InvalidInputError)
    assert not issubclass(EmbeddingInputError, ExternalServiceError)


def test_status_is_named_in_the_message() -> None:
    """`cascade fix` shows this string; without the code it cannot be triaged."""
    assert "413" in str(_classify(_StatusError(413), message="input rejected"))


# SiliconFlow signals its per-minute token budget with HTTP 400 and its own
# error code, not with 429 (issue #726). The body is what separates that from
# the same code used for a malformed request.
_TPM_LIMIT_BODY = (
    '{"code":20015,"message":"Request failed, the number of tokens in your '
    'batch exceeds the TPM limit (500000 TPM). Please try again later."}'
)
_BAD_PARAMETER_BODY = (
    '{"code":20015,"message":"Request failed, dimensions is not supported by '
    'this model"}'
)


def test_throttling_400_is_retryable() -> None:
    """A 400 that names a rate limit is throttling, and the batch succeeds later."""
    err = _classify(
        _StatusError(400),
        message=f"Error code: 400 - {_TPM_LIMIT_BODY}",
        upstream_message=_TPM_LIMIT_BODY,
    )
    assert isinstance(err, EmbeddingServiceError)
    assert isinstance(err, ExternalServiceError)
    assert err.upstream is not None
    assert err.upstream.status == 400


def test_throttling_400_is_detected_without_the_separate_body() -> None:
    """Callers that only pass the exception message still get the retry."""
    assert isinstance(
        _classify(_StatusError(400), message=_TPM_LIMIT_BODY), EmbeddingServiceError
    )


def test_same_code_for_a_bad_parameter_stays_permanent() -> None:
    """20015 also marks a malformed parameter; only the limit wording is retried."""
    err = _classify(
        _StatusError(400),
        message=f"Error code: 400 - {_BAD_PARAMETER_BODY}",
        upstream_message=_BAD_PARAMETER_BODY,
    )
    assert isinstance(err, EmbeddingInputError)


async def test_provider_keeps_a_throttling_400_on_the_retryable_branch() -> None:
    """The body reaches `_classify` through `_embed_chunk`, so pin the real path."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=_TPM_LIMIT_BODY)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAIEmbeddingProvider(
            model="BAAI/bge-m3",
            api_key="test-key",
            base_url="https://siliconflow.invalid/v1",
            max_retries=0,
            http_client=client,
        )
        with pytest.raises(EmbeddingServiceError) as caught:
            await provider.embed("hello")
    assert isinstance(caught.value, ExternalServiceError)


async def test_provider_keeps_a_bad_parameter_400_permanent() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=_BAD_PARAMETER_BODY)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenAIEmbeddingProvider(
            model="BAAI/bge-m3",
            api_key="test-key",
            base_url="https://siliconflow.invalid/v1",
            max_retries=0,
            http_client=client,
        )
        with pytest.raises(EmbeddingInputError):
            await provider.embed("hello")
