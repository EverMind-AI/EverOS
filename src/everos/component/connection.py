"""Shared named-provider endpoint selection and OpenAI header isolation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from everos.config import (
    EndpointApiType,
    EndpointAuth,
    ProviderCapability,
    ProviderSettings,
)

try:
    from openai import Omit
except ImportError:  # OpenAI 1.x exposed the sentinel only internally.
    from openai._types import Omit


@dataclass(frozen=True)
class ProviderConnection:
    """A selected endpoint with a safe configuration source label."""

    base_url: str | None
    source: str
    auth: EndpointAuth
    endpoint: str | None
    implicit_endpoint: str | None
    api_type: EndpointApiType


def resolve_provider_connection(
    provider: ProviderSettings,
    *,
    origin: str,
    path: str,
    capability: ProviderCapability,
    selected: str | None,
    error_type: type[Exception] = ValueError,
    api_type: EndpointApiType = "openai",
) -> ProviderConnection:
    """Choose a single endpoint that matches the role's wire protocol."""
    if provider.capabilities is not None and capability not in provider.capabilities:
        raise error_type(f"[{path}] requires {capability}, not offered by [{origin}]")
    endpoints = provider.resolved_endpoints
    compatible = (
        ("openai", "litellm")
        if api_type == "openai" and capability in {"chat", "embedding"}
        else (api_type,)
    )
    matches = [
        n
        for n, ep in endpoints.items()
        if ep.api_type in compatible and ep.offers(capability)
    ]
    implicit = matches[0] if len(matches) == 1 else None
    selected = selected or implicit
    if selected is None:
        if not matches and (
            provider.preset
            or any(ep.api_type in compatible for ep in endpoints.values())
        ):
            raise error_type(
                f"[{path}] requires {capability}, not offered by [{origin}]"
            )
        if provider.base_url is None or api_type != "openai":
            raise error_type(
                f"[{path}] needs one {api_type} endpoint on [{origin}], "
                f"found {len(matches)} ({', '.join(matches) or 'none'}). "
                "Select a compatible endpoint by name."
            )
        return ProviderConnection(
            provider.base_url, origin, "bearer", None, implicit, "openai"
        )
    endpoint = endpoints.get(selected)
    if endpoint is None:
        raise error_type(f"[{path}]: unknown endpoint {selected!r} on [{origin}]")
    source = f"{origin}.preset" if provider.preset else f"{origin}.endpoints.{selected}"
    if endpoint.api_type not in compatible:
        raise error_type(
            f"[{path}] requires {api_type}, but [{source}] uses {endpoint.api_type}"
        )
    if not endpoint.offers(capability):
        raise error_type(f"[{path}] requires {capability}, not offered by [{source}]")
    return ProviderConnection(
        endpoint.base_url, source, endpoint.auth, selected, implicit, endpoint.api_type
    )


def isolated_openai_headers(
    headers: Mapping[str, str], *, api_key: str, auth: EndpointAuth
) -> dict[str, str | Omit]:
    """Omit SDK ambient identity and headers, then install this provider's values."""
    if any(name.lower() == "authorization" for name in headers):
        raise ValueError("Authorization is reserved; configure auth and api_key")
    return {
        **{
            line.partition(":")[0].strip(): Omit()
            for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").splitlines()
            if ":" in line
        },
        "OpenAI-Organization": Omit(),
        "OpenAI-Project": Omit(),
        **headers,
        "Authorization": f"Bearer {api_key}" if auth == "bearer" else Omit(),
    }
