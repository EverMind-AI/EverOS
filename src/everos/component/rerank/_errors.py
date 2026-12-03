"""Shared error construction and retry pacing for HTTP rerank providers."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Iterable

import httpx

from everos.core.observability.logging import get_logger
from everos.core.utils.redact import mask_secrets

from .protocol import RerankServiceError

logger = get_logger(__name__)

_BACKOFF_BASE_SECONDS = 0.5
_BACKOFF_CAP_SECONDS = 8.0


async def backoff_sleep(attempt: int) -> None:
    """Wait before the next retry of a 429 / 5xx rerank request.

    Retrying with no delay is useless against a *per-minute* quota — the
    whole budget burns in milliseconds and the caller still fails. Hosted
    rerank routers enforce exactly that kind of quota, so the retry loop
    has to actually wait. Exponential with full jitter, capped, to avoid a
    thundering herd when a batch of concurrent searches trips the limit
    together.

    Args:
        attempt: Zero-based index of the attempt that just failed.
    """
    delay = min(_BACKOFF_BASE_SECONDS * (2**attempt), _BACKOFF_CAP_SECONDS)
    await asyncio.sleep(random.uniform(0, delay))


def upstream_http_error(
    provider: str, response: httpx.Response, secrets: Iterable[str]
) -> RerankServiceError:
    """Log the upstream response body and return a client-safe error.

    The body can carry provider-internal detail, so it is logged rather than
    surfaced in the returned message (which exposes only the status code).

    Args:
        provider: Human-readable provider label (e.g. ``"vLLM"``).
        response: The non-success HTTP response from the rerank backend.

    Returns:
        A :class:`RerankServiceError` naming the provider and status code.
    """
    logger.warning(
        "rerank_http_error",
        provider=provider,
        status=response.status_code,
        body=mask_secrets(response.text, secrets)[:200],
    )
    return RerankServiceError(
        f"{provider} rerank upstream error (HTTP {response.status_code})."
    )


def transport_error(
    provider: str, exc: Exception, secrets: Iterable[str]
) -> RerankServiceError:
    """Build the error for a transport-level failure (connect / timeout)."""
    return RerankServiceError(
        f"{provider} rerank transport failure: {mask_secrets(str(exc), secrets)}"
    )


def retries_exhausted_error(provider: str, max_retries: int) -> RerankServiceError:
    """Build the error for a retry loop that fell through without a result."""
    return RerankServiceError(f"{provider} rerank exhausted retries ({max_retries}).")
