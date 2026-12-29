"""Resolve the shared reranking route without constructing a client."""

from __future__ import annotations

import httpx
from pydantic import Field, SecretStr

from everos.component.connection import resolve_provider_connection
from everos.config import EndpointApiType, EndpointAuth, RerankSettings, Settings

_API_TYPES: dict[str, EndpointApiType] = {
    "deepinfra": "deepinfra_rerank",
    "vllm": "vllm_rerank",
    "dashscope": "dashscope_rerank",
}


class ResolvedRerankSettings(RerankSettings):
    """Effective rerank settings and safe connection source labels."""

    sources: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, SecretStr] | None = Field(default=None, repr=False)
    auth: EndpointAuth = "bearer"
    api_type: EndpointApiType


def resolve_rerank_settings(settings: Settings) -> ResolvedRerankSettings:
    """Select one compatible endpoint, then apply explicit inline overrides."""
    base = settings.rerank
    api_type = _API_TYPES[base.provider]
    values = base.model_dump()
    sources = {name: "rerank" for name in values}
    if base.provider_ref is None:
        if base.endpoint is not None:
            raise ValueError("[rerank].endpoint needs a provider_ref")
        return ResolvedRerankSettings(**values, sources=sources, api_type=api_type)

    origin = f"providers.{base.provider_ref}"
    provider = settings.providers.get(base.provider_ref)
    if provider is None:
        raise ValueError(f"[rerank]: unknown provider {base.provider_ref!r}")
    infer_format = "provider" not in base.model_fields_set
    candidates = {
        name: ep.api_type
        for name, ep in provider.resolved_endpoints.items()
        if ep.offers("rerank") and (not base.endpoint or name == base.endpoint)
    }
    selected = base.endpoint
    if len(candidates) == 1:
        (selected,) = candidates
        if infer_format:
            api_type = candidates[selected]
    elif infer_format and candidates and api_type not in candidates.values():
        # A pre-existing mixed registry could implicitly select DeepInfra.
        # Without that legacy match, require a choice across all rerank formats.
        raise ValueError(
            f"[rerank] needs one rerank endpoint on [{origin}], "
            f"found {len(candidates)} ({', '.join(candidates)}). Select an endpoint."
        )
    connection = resolve_provider_connection(
        provider,
        origin=origin,
        path="rerank",
        capability="rerank",
        selected=selected,
        api_type=api_type,
    )
    if infer_format:
        values["provider"] = api_type.removesuffix("_rerank")
        sources["provider"] = connection.source
    key, url = base.api_key, base.base_url
    if not key or not key.get_secret_value().strip():
        key, sources["api_key"] = provider.api_key, origin
    if not url or not url.strip():
        url, sources["base_url"] = connection.base_url, connection.source
    _validate_base_url(url)
    if not base.model or not base.model.strip():
        raise ValueError("[rerank]: named route requires a model")
    if connection.auth == "bearer" and key is None:
        raise ValueError(f"[rerank]: bearer auth on [{origin}] requires api_key")
    if base.endpoint is None:
        sources["endpoint"] = connection.source
    values.update(api_key=key, base_url=url, endpoint=connection.endpoint)
    return ResolvedRerankSettings(
        **values,
        sources=sources,
        headers=provider.headers,
        auth=connection.auth,
        api_type=api_type,
    )


def _validate_base_url(url: str) -> None:
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        raise ValueError(
            "[rerank].base_url requires an absolute HTTP or HTTPS URL"
        ) from None
    if parsed.scheme not in {"http", "https"} or not parsed.is_absolute_url:
        raise ValueError("[rerank].base_url requires an absolute HTTP or HTTPS URL")
    if parsed.userinfo:
        raise ValueError("[rerank].base_url must not contain embedded credentials")
