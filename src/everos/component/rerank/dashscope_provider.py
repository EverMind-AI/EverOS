"""DashScope (Aliyun Bailian) ``gte-rerank-v2`` provider.

DashScope's ``gte-rerank-v2`` uses a native ``text-rerank`` endpoint; the
``compatible-mode`` base_url used for LLM / embedding does not apply here::

    POST {base_url}/api/v1/services/rerank/text-rerank/text-rerank
    Authorization: Bearer <api_key>
    Content-Type: application/json

Request body (note the nested ``input`` / ``parameters``)::

    {
        "model": "<model>",
        "input": {"query": "<query>", "documents": ["<doc 1>", ...]},
        "parameters": {"return_documents": false, "top_n": <n>}
    }

Response body (results nested under ``output``)::

    {
        "output": {
            "results": [
                {"index": 0, "relevance_score": 0.87},
                {"index": 1, "relevance_score": 0.43},
                ...
            ]
        },
        "usage": {...},
        "request_id": "..."
    }

We request ``top_n = len(documents)`` so DashScope scores every input and
the :class:`RerankProvider` contract (one result per document) holds; the
returned list is sorted score-descending defensively regardless of server
ordering. ``api_key`` is required — DashScope has no anonymous tier.

Only ``gte-rerank-v2`` is supported by this provider for now.
``qwen3-rerank`` uses a different endpoint / request shape and should be
added as a separate branch if EverOS decides to support it later.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from typing import Any

import httpx

from everos.core.errors import UpstreamErrorDetail
from everos.core.utils.redact import mask_secrets, safe_exception_cause

from ._connection import (
    append_rerank_path,
    post_rerank_request,
    prepare_rerank_headers,
)
from ._errors import backoff_sleep, transport_error
from .protocol import RerankError, RerankResult, offset_chunk


class DashScopeRerankProvider:
    """Rerank provider for Aliyun Bailian / DashScope ``gte-rerank-v2``.

    Args:
        model: Reranker model id. Currently only ``"gte-rerank-v2"`` is
            supported.
        api_key: DashScope bearer credential (``sk-...``). Required.
        base_url: DashScope API root *without* the service path
            (e.g. ``"https://dashscope.aliyuncs.com"``). The
            ``/api/v1/services/rerank/text-rerank/text-rerank`` suffix is
            appended at request time.
        timeout: Per-request timeout, seconds.
        max_retries: Soft retry count on transport errors / 5xx.
        batch_size: Cap on documents per request.
        max_concurrent: Cap on in-flight requests across all batches.
        shared_limit: Application-wide batch budget shared by rerank routes.
        http_client: Optional borrowed HTTP client, left open after each request.
        headers: Custom headers for a named endpoint. Named requests use
            their selected credentials even when borrowing an HTTP client.
    """

    _SERVICE_PATH = "/api/v1/services/rerank/text-rerank/text-rerank"
    _SUPPORTED_MODELS = frozenset({"gte-rerank-v2"})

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
        if model not in self._SUPPORTED_MODELS:
            raise ValueError(
                f"DashScope rerank currently supports gte-rerank-v2 only; got {model!r}"
            )
        self._headers, self._secrets = prepare_rerank_headers(
            api_key=api_key,
            base_url=base_url,
            provider_headers=headers,
            http_client=http_client,
        )
        self._model = model
        self._named = headers is not None
        self._url = append_rerank_path(base_url, self._SERVICE_PATH, named=self._named)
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
        """Score every document against ``query``; return sorted desc.

        ``instruction`` is accepted for protocol parity but not transmitted:
        DashScope applies the reranker template server-side, so there is no
        client-side prompt to fill.
        """
        if not documents:
            return []

        chunks: list[tuple[int, list[str]]] = [
            (offset, list(documents[offset : offset + self._batch_size]))
            for offset in range(0, len(documents), self._batch_size)
        ]
        chunk_results = await asyncio.gather(
            *(self._score_chunk(query, docs) for _, docs in chunks)
        )
        scored: list[RerankResult] = []
        for (offset, docs), partial in zip(chunks, chunk_results, strict=True):
            scored.extend(offset_chunk(partial, offset=offset, size=len(docs)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored

    async def _score_chunk(
        self, query: str, documents: list[str]
    ) -> list[RerankResult]:
        payload: dict[str, Any] = {
            "model": self._model,
            "input": {"query": query, "documents": documents},
            "parameters": {"return_documents": False, "top_n": len(documents)},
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
                            "DashScope", exc, self._secrets
                        ) from safe_exception_cause(exc, self._secrets)
                    continue

                if response.status_code == 200:
                    return _parse_dashscope_results(response.json(), self._secrets)

                body = mask_secrets(response.text, self._secrets)
                upstream = UpstreamErrorDetail("rerank", response.status_code, body)
                if response.status_code >= 500 or response.status_code == 429:
                    if attempt == self._max_retries:
                        raise RerankError(
                            f"DashScope rerank HTTP {response.status_code}: "
                            f"{body[:200]}",
                            upstream=upstream,
                        )
                    await backoff_sleep(attempt)
                    continue
                raise RerankError(
                    f"DashScope rerank HTTP {response.status_code}: {body[:200]}",
                    upstream=upstream,
                )

            raise RerankError(
                f"DashScope rerank exhausted retries ({self._max_retries})",
                upstream=UpstreamErrorDetail(
                    "rerank",
                    response.status_code if response is not None else None,
                    mask_secrets(response.text, self._secrets)
                    if response is not None
                    else "",
                ),
            )


def _parse_dashscope_results(
    body: dict[str, Any], secrets: Sequence[str] = ()
) -> list[RerankResult]:
    output = body.get("output")
    items = output.get("results") if isinstance(output, dict) else None
    if not isinstance(items, list):
        raise RerankError(
            "DashScope rerank response missing results: "
            f"{mask_secrets(repr(body), secrets)}"
        )
    parsed: list[RerankResult] = []
    for item in items:
        try:
            parsed.append(
                RerankResult(
                    index=int(item["index"]),
                    score=float(item["relevance_score"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RerankError(
                f"malformed rerank result entry: {mask_secrets(repr(item), secrets)}"
            ) from safe_exception_cause(exc, secrets, text=repr(item))
    return parsed
