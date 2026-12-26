"""OpenAI-compatible embedding provider.

Wraps :class:`openai.AsyncOpenAI` so any OpenAI-protocol endpoint
(DeepInfra, OpenAI, Together, Fireworks, …) works without per-provider
forks. When ``dimensions`` is set, the parameter is forwarded to the
API so MRL-capable models (OpenAI text-embedding-3-*, Qwen3-Embedding,
…) can do server-side truncation with proper re-normalization.
Client-side truncation to ``dim`` is always applied as a fallback for
backends that ignore or don't support the parameter.
An alternate transport can supply OpenAI-shaped embeddings and reuse these
batch, concurrency, error and usage paths.

Concurrency model:

- ``embed_batch`` splits the inputs into chunks of ``batch_size``.
- An :class:`asyncio.Semaphore` capped at ``max_concurrent`` bounds
  in-flight requests; remaining chunks queue and start as slots free.
- ``embed_query`` draws on a **separate** semaphore of its own
  (``query_max_concurrent``) so an interactive search never waits behind
  the cascade's background writes. Total in-flight requests against the
  endpoint are therefore ``max_concurrent + query_max_concurrent``; the
  split is explicit rather than a silently doubled bound.
- Retries / timeouts come from the openai SDK (``max_retries``,
  ``timeout`` constructor args).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import httpx
import openai

from everos.component.connection import isolated_openai_headers
from everos.core.errors import EmbeddingInputError, UpstreamErrorDetail
from everos.core.observability.tracing import memory_span, set_generation_usage
from everos.core.utils.redact import (
    collect_secrets,
    mask_secrets,
    masked_exception_message,
    safe_exception_cause,
)

from .protocol import EmbeddingServiceError

if TYPE_CHECKING:
    from openai.types import CreateEmbeddingResponse

# Statuses that describe the input, not the service. Retrying sends the identical
# bytes to the identical endpoint, so the answer is identical -- while the cascade
# worker holds its slot through every backoff and the rows behind it wait.
# 408 and 429 are excluded on purpose: both are 4xx and both are transient.
_PERMANENT_STATUSES = frozenset({400, 401, 403, 404, 413, 414, 422})

# Some gateways report throttling as 400 rather than 429. SiliconFlow answers
# ``{"code": 20015, "message": "... the number of tokens in your batch exceeds
# the TPM limit ..."}`` when a batch crosses the per-minute token budget, and
# returns the same code for a malformed parameter, so the body has to name the
# limit before the status is demoted to "the input is bad".
_THROTTLING_MARKERS = (
    "tpm limit",
    "rpm limit",
    "rate limit",
    "too many requests",
    "requests per minute",
    "tokens per minute",
)


def _is_throttled_400(status: int | None, detail: str) -> bool:
    """True for a 400 whose body says "slow down", not "this input is invalid"."""
    if status != 400:
        return False
    text = detail.lower()
    return any(marker in text for marker in _THROTTLING_MARKERS)


def _classify(
    exc: openai.OpenAIError, message: str, *, upstream_message: str | None = None
) -> Exception:
    """Map a provider error and its safe message to the retryable/permanent branch.

    Everything used to become :class:`EmbeddingServiceError`, i.e. retryable. That is
    right for a timeout, a 429 or a 5xx, and wrong for the failure actually seen in
    production: episodes longer than the model's context come back 400 forever.
    A 400 carrying a throttling message is the third case: the status names the
    input, the body names the rate limit, and the same batch succeeds once the
    budget window refills.
    """
    status = getattr(exc, "status_code", None)
    upstream = UpstreamErrorDetail(
        service="embedding",
        status=status,
        message=message if upstream_message is None else upstream_message,
    )
    if status in _PERMANENT_STATUSES and not _is_throttled_400(
        status, message if upstream_message is None else upstream_message
    ):
        return EmbeddingInputError(
            f"embedding request rejected ({status}): {message}", upstream=upstream
        )
    return EmbeddingServiceError(message, upstream=upstream)


class OpenAIEmbeddingProvider:
    """OpenAI-compatible embedding provider with batching + concurrency.

    Args:
        model: Embedding model id (e.g. ``"Qwen/Qwen3-Embedding-4B"``).
        api_key: Bearer credential as a plain ``str``.
        base_url: OpenAI-protocol endpoint
            (e.g. ``"https://api.deepinfra.com/v1/openai"``).
        dim: Target vector dimension. Vectors longer than this are
            truncated client-side (matches the LanceDB column shape).
        dimensions: Optional API-level ``dimensions`` parameter for
            MRL-capable models.  When set, forwarded to the embedding
            API for server-side truncation with re-normalization.
            When ``None``, the parameter is omitted from the request.
        timeout: Per-request timeout, seconds.
        max_retries: Retry budget exposed via the openai SDK.
        batch_size: How many inputs per ``/embeddings`` call.
        max_concurrent: Cap on in-flight chunked requests from write paths.
        http_client: Optional SDK HTTP client; its lifecycle belongs to the caller.
        query_max_concurrent: Separate cap for interactive query embeds, so
            a search is not queued behind the cascade (issue #473).
        embedding: Alternate transport for OpenAI-shaped embeddings.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        headers: Mapping[str, str] | None = None,
        auth: Literal["bearer", "none"] = "bearer",
        dim: int = 1024,
        dimensions: int | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        batch_size: int = 10,
        max_concurrent: int = 5,
        query_max_concurrent: int = 16,
        http_client: httpx.AsyncClient | None = None,
        embedding: Callable[..., Awaitable[CreateEmbeddingResponse]] | None = None,
    ) -> None:
        self._secrets = collect_secrets(
            {
                "api_key": api_key,
                "authorization": f"Bearer {api_key}",
                "base_url": base_url,
                "headers": {
                    **(dict(http_client.headers) if http_client is not None else {}),
                    **(headers or {}),
                },
            }
        )
        self._auth = auth
        client_options: dict[str, Any] = {}
        if headers is not None or auth == "none":
            client_options["default_headers"] = isolated_openai_headers(
                headers or {}, api_key=api_key, auth=auth
            )
        self.dim = dim
        self._dimensions = dimensions
        self._model = model
        self._batch_size = batch_size
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._query_semaphore = asyncio.Semaphore(query_max_concurrent)
        self._embedding = embedding
        self._client = (
            openai.AsyncOpenAI(
                api_key=api_key if auth == "bearer" else "unused",
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
                http_client=http_client,
                **client_options,
            )
            if embedding is None
            else None
        )

    async def embed(self, text: str) -> list[float]:
        """Embed a single string on the shared write budget."""
        vectors = await self._embed_chunk([text])
        return vectors[0]

    async def embed_query(self, text: str) -> list[float]:
        """Embed one interactive query on its own budget.

        See :meth:`EmbeddingProvider.embed_query` for why this is separate.
        """
        vectors = await self._embed_chunk([text], semaphore=self._query_semaphore)
        return vectors[0]

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Preserve input order using per-request indices when provided."""
        if not texts:
            return []
        chunks = [
            list(texts[i : i + self._batch_size])
            for i in range(0, len(texts), self._batch_size)
        ]
        results = await asyncio.gather(*(self._embed_chunk(chunk) for chunk in chunks))
        # gather preserves order across awaitables, and each chunk preserves
        # its internal order — so flattening yields the input order back.
        return [vec for chunk in results for vec in chunk]

    async def _embed_chunk(
        self, chunk: list[str], *, semaphore: asyncio.Semaphore | None = None
    ) -> list[list[float]]:
        """One ``/embeddings`` call, semaphore-guarded.

        ``semaphore`` selects the budget: the write path's by default, the
        query path's when :meth:`embed_query` passes its own.
        """
        # Wrap in an EMBEDDING-typed span so token usage lands on an embedding
        # observation (which Langfuse can price) rather than the enclosing
        # retriever span. nested_only: skip when there is no active trace (e.g.
        # cascade-time indexing) so we don't spawn one root trace per chunk.
        with memory_span(
            "everos.embedding", observation_type="embedding", nested_only=True
        ):
            async with semaphore or self._semaphore:
                try:
                    response = await self._send(chunk)
                except openai.OpenAIError as exc:
                    raise _classify(
                        exc,
                        masked_exception_message(exc, self._secrets),
                        upstream_message=mask_secrets(
                            exc.response.text
                            if isinstance(exc, openai.APIStatusError)
                            else str(exc),
                            self._secrets,
                        ),
                    ) from safe_exception_cause(exc, self._secrets)
            # Callers slice the batch back per input, so a short (or empty)
            # list would silently shift every later vector onto the wrong text.
            if len(response.data) != len(chunk):
                raise EmbeddingServiceError(
                    f"Embedding API returned {len(response.data)} vectors "
                    f"for {len(chunk)} inputs"
                )
            # Embeddings report only input (prompt) tokens.
            usage = getattr(response, "usage", None)
            set_generation_usage(
                model=self._model,
                input_tokens=usage.prompt_tokens if usage else None,
            )
            items = response.data
            indices = [getattr(item, "index", None) for item in items]
            if any(index is not None for index in indices):
                expected = set(range(len(chunk)))
                if (
                    any(type(index) is not int for index in indices)
                    or set(indices) != expected
                ):
                    raise EmbeddingServiceError(
                        "Embedding API returned invalid embedding indices"
                    )
                items = sorted(items, key=lambda item: item.index)
            # Client-side truncation — always applied as fallback.
            return [list(item.embedding[: self.dim]) for item in items]

    async def _send(self, chunk: list[str]) -> CreateEmbeddingResponse:
        if self._embedding is not None:
            return await self._embedding(
                model=self._model, input=chunk, dimensions=self._dimensions
            )
        assert self._client is not None
        request_options: dict[str, Any] = {}
        if self._auth == "none":
            from openai._types import Omit

            request_options["extra_headers"] = {"Authorization": Omit()}
        return await self._client.embeddings.create(
            model=self._model,
            input=chunk,
            dimensions=self._dimensions
            if self._dimensions is not None
            else openai.NOT_GIVEN,
            **request_options,
        )
