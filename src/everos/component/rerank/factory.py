"""Factory for building a rerank provider from :class:`RerankSettings`.

The ``provider`` field on :class:`RerankSettings` selects which concrete
implementation to build:

    - ``"deepinfra"``  → :class:`DeepInfraRerankProvider`
    - ``"vllm"``       → :class:`VllmRerankProvider`
    - ``"dashscope"``  → :class:`DashScopeRerankProvider`

Adding a new provider = one match arm here + one new file under
:mod:`everos.component.rerank`.
"""

from __future__ import annotations

import asyncio
from typing import TypedDict

from everos.config import RerankClientSettings, missing_config_error

from .dashscope_provider import DashScopeRerankProvider
from .deepinfra_provider import DeepInfraRerankProvider
from .protocol import RerankProvider
from .resolver import ResolvedRerankSettings
from .vllm_provider import VllmRerankProvider


class _ConnectionOptions(TypedDict, total=False):
    headers: dict[str, str]
    shared_limit: asyncio.Semaphore


def build_rerank_provider(
    settings: RerankClientSettings, *, shared_limit: asyncio.Semaphore | None = None
) -> RerankProvider:
    """Build a rerank provider from settings.

    Args:
        settings: Effective settings from :func:`~.resolver.resolve_rerank_settings`.
            Inline :class:`RerankSettings` can also be passed directly.
        shared_limit: Optional batch budget shared by all scenarios.

    Returns:
        A :class:`RerankProvider` ready to call ``rerank``.

    Raises:
        ValueError: If ``model`` or ``base_url`` is unset, or if
            ``provider`` does not match a known implementation.
            An inline DeepInfra or DashScope connection requires an API key.
            Named connections follow the selected endpoint's auth mode.
    """
    if (settings.provider_ref or settings.endpoint) and not isinstance(
        settings, ResolvedRerankSettings
    ):
        raise ValueError("Call resolve_rerank_settings before building a named route")
    if not settings.model:
        raise ValueError(missing_config_error("Rerank model", "rerank"))
    if not settings.base_url:
        raise ValueError(missing_config_error("Rerank base_url", "rerank"))
    api_key = settings.api_key.get_secret_value() if settings.api_key else ""

    connection: _ConnectionOptions = {}
    if shared_limit is not None:
        connection["shared_limit"] = shared_limit
    anonymous = False
    if isinstance(settings, ResolvedRerankSettings) and settings.headers is not None:
        connection["headers"] = {
            k: v.get_secret_value() for k, v in settings.headers.items()
        }
        anonymous = settings.auth == "none"
        if anonymous:
            api_key = ""

    adapter: type[
        DeepInfraRerankProvider | VllmRerankProvider | DashScopeRerankProvider
    ]
    match settings.provider:
        case "deepinfra":
            adapter = DeepInfraRerankProvider
            credential = "DeepInfra rerank api_key"
        case "vllm":
            adapter = VllmRerankProvider
            credential = None
        case "dashscope":
            adapter = DashScopeRerankProvider
            credential = "DashScope rerank api_key"
        case _:
            raise ValueError(f"unknown rerank provider: {settings.provider!r}")
    if credential and not api_key and not anonymous:
        raise ValueError(missing_config_error(credential, "rerank"))
    return adapter(
        model=settings.model,
        api_key=api_key,
        base_url=settings.base_url,
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries,
        batch_size=settings.batch_size,
        max_concurrent=settings.max_concurrent,
        **connection,
    )
