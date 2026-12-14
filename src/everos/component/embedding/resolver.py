"""Resolve the single embedding connection without constructing a client."""

from __future__ import annotations

import httpx
from pydantic import Field, SecretStr

from everos.component.connection import resolve_provider_connection
from everos.config import EmbeddingSettings, EndpointApiType, EndpointAuth, Settings


class ResolvedEmbeddingSettings(EmbeddingSettings):
    """Effective embedding configuration and secret-safe field provenance."""

    sources: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, SecretStr] | None = Field(default=None, repr=False)
    auth: EndpointAuth = "bearer"
    api_type: EndpointApiType = "openai"


def resolve_embedding_settings(settings: Settings) -> ResolvedEmbeddingSettings:
    """Resolve a named route eagerly; preserve optional legacy inline settings."""
    base = settings.embedding
    values = base.model_dump()
    sources = {name: "embedding" for name in values}
    if not base.provider_ref:
        if base.endpoint:
            raise ValueError("[embedding].endpoint needs a provider_ref")
        return ResolvedEmbeddingSettings(**values, sources=sources)

    origin = f"providers.{base.provider_ref}"
    provider = settings.providers.get(base.provider_ref)
    if provider is None:
        raise ValueError(f"[embedding]: unknown provider {base.provider_ref!r}")
    connection = resolve_provider_connection(
        provider,
        origin=origin,
        path="embedding",
        capability="embedding",
        selected=base.endpoint,
    )
    auth = connection.auth
    url, url_source = connection.base_url, connection.source
    for name, fallback, source in (
        ("api_key", provider.api_key, origin),
        ("base_url", url, url_source),
    ):
        value = values[name]
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if not raw or not raw.strip():
            values[name], sources[name] = fallback, source
    values["endpoint"] = connection.endpoint
    if values["base_url"] is not None or connection.api_type == "openai":
        try:
            parsed = httpx.URL(values["base_url"])
            if parsed.scheme not in {"http", "https"} or not parsed.is_absolute_url:
                raise ValueError
        except (httpx.InvalidURL, ValueError):
            raise ValueError(
                "[embedding].base_url requires an absolute HTTP or HTTPS URL"
            ) from None
    if not values["model"] or not values["model"].strip():
        raise ValueError("[embedding]: named route requires a model")
    key = values["api_key"]
    if auth == "bearer" and (not key or not key.get_secret_value().strip()):
        raise ValueError(f"[embedding]: bearer auth on [{origin}] requires api_key")
    return ResolvedEmbeddingSettings(
        **values,
        sources=sources,
        headers=provider.headers,
        auth=auth,
        api_type=connection.api_type,
    )
