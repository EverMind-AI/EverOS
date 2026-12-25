"""DeepInfra inference-API rerank provider.

DeepInfra exposes reranker models (e.g. ``Qwen/Qwen3-Reranker-4B``) at::

    POST {base_url}/{model}
    Authorization: Bearer <api_key>
    Content-Type: application/json

The request shape is the inference-API convention used across DeepInfra
reranker / classifier models:

    {
        "queries":   ["<query>"],
        "documents": ["<doc 1>", "<doc 2>", ...]
    }

The response carries one ``scores`` array per query:

    {
        "scores":          [[0.12, 0.87, 0.43, ...]],
        "request_id":      "...",
        "inference_status": {...}
    }

We submit one query at a time (matches the :class:`RerankProvider`
contract) and unwrap the inner score list. Documents longer than the
model's input window are silently truncated server-side.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from typing import Any

import httpx

from everos.core.utils.redact import mask_secrets, safe_exception_cause

from ._connection import (
    append_rerank_path,
    post_rerank_request,
    prepare_rerank_headers,
)
from ._errors import (
    backoff_sleep,
    retries_exhausted_error,
    transport_error,
    upstream_http_error,
)
from .protocol import RerankResult, RerankServiceError

# Qwen3-Reranker chat template. The DeepInfra inference API treats the reranker
# as a yes/no generator, so the prompt scaffolding must be supplied client-side
# (verbatim mirror of the EverAlgo benchmark's reranker client). Without it the
# model scores raw text off-template and returns uncalibrated relevance.
_QWEN3_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
_QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_DEFAULT_RERANK_INSTRUCTION = (
    "Given a question and a passage, determine if the passage contains "
    "information relevant to answering the question."
)


def _format_qwen3_inputs(
    query: str, documents: list[str], instruction: str | None
) -> tuple[str, list[str]]:
    """Wrap query + documents in the Qwen3-Reranker chat template."""
    instr = instruction or _DEFAULT_RERANK_INSTRUCTION
    formatted_query = f"{_QWEN3_PREFIX}<Instruct>: {instr}\n<Query>: {query}\n"
    formatted_docs = [f"<Document>: {doc}{_QWEN3_SUFFIX}" for doc in documents]
    return formatted_query, formatted_docs


class DeepInfraRerankProvider:
    """Rerank provider for the DeepInfra inference API.

    Args:
        model: Reranker model id (e.g. ``"Qwen/Qwen3-Reranker-4B"``).
        api_key: Bearer credential as plain ``str``.
        base_url: Inference endpoint root
            (e.g. ``"https://api.deepinfra.com/v1/inference"``). The
            ``/{model}`` suffix is appended at request time.
        timeout: Per-request timeout, seconds.
        max_retries: Soft retry count on transport errors / 5xx.
        batch_size: Cap on documents per request (large doc lists are
            split, scores merged in input order).
        max_concurrent: Cap on in-flight requests across all batches.
        shared_limit: Application-wide batch budget shared by rerank routes.
        http_client: Optional borrowed HTTP client, left open after each request.
        headers: Custom headers for a named endpoint. Named requests use
            their selected credentials even when borrowing an HTTP client.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float = 30.0,
        max_retries: int = 3,
        batch_size: int = 10,
        max_concurrent: int = 5,
        shared_limit: asyncio.Semaphore | None = None,
        http_client: httpx.AsyncClient | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._headers, self._secrets = prepare_rerank_headers(
            api_key=api_key,
            base_url=base_url,
            provider_headers=headers,
            http_client=http_client,
        )
        self._model = model
        self._named = headers is not None
        self._url = append_rerank_path(base_url, f"/{model}", named=self._named)
        self._timeout = timeout
        self._http_client = http_client
        self._max_retries = max_retries
        self._batch_size = batch_size
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._shared_limit = shared_limit or nullcontext()

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        """Score every document against ``query``; return sorted desc."""
        if not documents:
            return []

        chunks: list[tuple[int, list[str]]] = [
            (offset, list(documents[offset : offset + self._batch_size]))
            for offset in range(0, len(documents), self._batch_size)
        ]
        chunk_scores = await asyncio.gather(
            *(self._score_chunk(query, docs, instruction) for _, docs in chunks)
        )
        scored: list[RerankResult] = []
        for (offset, _), scores in zip(chunks, chunk_scores, strict=True):
            scored.extend(
                RerankResult(index=offset + i, score=score)
                for i, score in enumerate(scores)
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored

    async def _score_chunk(
        self, query: str, documents: list[str], instruction: str | None
    ) -> list[float]:
        formatted_query, formatted_docs = _format_qwen3_inputs(
            query, documents, instruction
        )
        payload: dict[str, Any] = {
            "queries": [formatted_query],
            "documents": formatted_docs,
        }
        async with self._semaphore, self._shared_limit:
            response: httpx.Response | None = None
            for attempt in range(self._max_retries + 1):
                try:
                    async with AsyncExitStack() as stack:
                        client = self._http_client or await stack.enter_async_context(
                            httpx.AsyncClient(timeout=self._timeout)
                        )
                        response = await post_rerank_request(
                            client,
                            self._url,
                            payload=payload,
                            headers=self._headers,
                            named=self._named,
                        )
                except httpx.HTTPError as exc:
                    if attempt == self._max_retries:
                        raise transport_error(
                            "DeepInfra", exc, self._secrets
                        ) from safe_exception_cause(exc, self._secrets)
                    continue

                if response.status_code == 200:
                    return _extract_scores(
                        response.json(), len(documents), self._secrets
                    )

                # Retry on 5xx / 429 only; surface 4xx immediately.
                if response.status_code >= 500 or response.status_code == 429:
                    if attempt == self._max_retries:
                        raise upstream_http_error("DeepInfra", response, self._secrets)
                    await backoff_sleep(attempt)
                    continue
                raise upstream_http_error("DeepInfra", response, self._secrets)

            raise retries_exhausted_error(
                "DeepInfra", self._max_retries, response=response, secrets=self._secrets
            )


def _extract_scores(
    body: dict[str, Any], expected_len: int, secrets: Sequence[str] = ()
) -> list[float]:
    """Unwrap ``scores`` from the DeepInfra response body.

    Inference API returns ``scores`` as either:

    - ``[[s1, s2, ...]]`` — one score row per query (current single-query
      shape); take row 0.
    - ``[s1, s2, ...]`` — flat list (fallback for providers that drop
      the outer list when only one query is sent).
    """
    raw = body.get("scores")
    if not isinstance(raw, list):
        raise RerankServiceError(
            "DeepInfra rerank response missing scores: "
            f"{mask_secrets(repr(body), secrets)}"
        )
    row = raw[0] if raw and isinstance(raw[0], list) else raw
    if len(row) != expected_len:
        raise RerankServiceError(
            f"DeepInfra rerank returned {len(row)} scores, expected {expected_len}"
        )
    try:
        return [float(s) for s in row]
    except (TypeError, ValueError) as exc:
        message = mask_secrets(str(exc), secrets)
        if message != str(exc):
            raise type(exc)(message) from None
        raise
