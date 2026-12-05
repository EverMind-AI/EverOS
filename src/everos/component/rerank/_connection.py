"""Prepare rerank URLs, HTTP headers and credentials to mask on failure."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from everos.core.utils.redact import collect_secrets


def append_rerank_path(base_url: str, suffix: str, *, named: bool) -> str:
    """Append the wire-specific path before any query on a named gateway."""
    if not named:
        return base_url.rstrip("/") + suffix
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/") + quote(suffix, safe="/%")
    return urlunsplit(parts._replace(path=path, fragment=""))


def prepare_rerank_headers(
    *,
    api_key: str,
    base_url: str,
    provider_headers: Mapping[str, str] | None,
    http_client: httpx.AsyncClient | None,
    legacy_bearer: bool = True,
) -> tuple[httpx.Headers, list[str]]:
    headers = httpx.Headers(provider_headers)
    if "Authorization" in headers:
        raise ValueError("Authorization is reserved; configure auth and api_key")
    headers["Content-Type"] = "application/json"
    if api_key or (provider_headers is None and legacy_bearer):
        headers["Authorization"] = f"Bearer {api_key}"
    secrets = collect_secrets(
        {
            "api_key": api_key,
            "base_url": base_url,
            "authorization": headers.get("Authorization"),
            "headers": {
                **(dict(http_client.headers) if http_client is not None else {}),
                **(provider_headers or {}),
            },
        }
    )
    return headers, secrets


async def post_rerank_request(
    client: httpx.AsyncClient,
    url: str,
    *,
    payload: dict[str, Any],
    headers: httpx.Headers,
    named: bool,
) -> httpx.Response:
    """Keep a named route's identity separate from a borrowed client's defaults."""
    if not named:
        return await client.post(url, json=payload, headers=headers)

    # An explicit request avoids merging the client's headers and cookie jar.
    # A no-op auth flow also bypasses the client's default HTTP authentication.
    request = httpx.Request("POST", url, json=payload, headers=headers)
    return await client.send(request, auth=httpx.Auth(), follow_redirects=False)
