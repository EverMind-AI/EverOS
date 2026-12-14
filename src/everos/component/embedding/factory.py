"""Factory for building an embedding provider from :class:`EmbeddingSettings`."""

from __future__ import annotations

from typing import Any

from everos.component.litellm_transport import LiteLLMTransport
from everos.config import EmbeddingSettings, missing_config_error

from .openai_provider import OpenAIEmbeddingProvider
from .protocol import EmbeddingProvider
from .resolver import ResolvedEmbeddingSettings


def build_embedding_provider(
    settings: EmbeddingSettings,
    *,
    dim: int | None = None,
) -> EmbeddingProvider:
    """Build an OpenAI-compatible embedding provider from settings.

    Args:
        settings: Effective embedding settings from
            :func:`~.resolver.resolve_embedding_settings`. An inline
            :class:`EmbeddingSettings` can also be passed directly.
        dim: Target vector dimension. ``None`` (the default) follows
            ``settings.dim``, which is what the index columns are built
            from. Pass a deliberately large value to defeat the
            client-side truncation in
            :class:`~.openai_provider.OpenAIEmbeddingProvider` and observe
            the model's real output length — the startup probe does
            exactly that, since the truncation makes a longer-than-``dim``
            vector impossible to see through ``embed``.

    Returns:
        An :class:`EmbeddingProvider` ready to call ``embed`` /
        ``embed_batch``.

    Raises:
        ValueError: If the model, base URL or required credentials are missing.
    """
    if not settings.model:
        raise ValueError(missing_config_error("Embedding model", "embedding"))
    named = (
        isinstance(settings, ResolvedEmbeddingSettings) and settings.headers is not None
    )
    anonymous = named and settings.auth == "none"
    if not anonymous and (
        not settings.api_key or not settings.api_key.get_secret_value()
    ):
        raise ValueError(missing_config_error("Embedding api_key", "embedding"))
    use_litellm = (
        isinstance(settings, ResolvedEmbeddingSettings)
        and settings.api_type == "litellm"
    )
    if not settings.base_url and not use_litellm:
        raise ValueError(missing_config_error("Embedding base_url", "embedding"))
    connection: dict[str, Any] = {}
    if named:
        connection = {
            "headers": {k: v.get_secret_value() for k, v in settings.headers.items()},
            "auth": settings.auth,
        }
    api_key = settings.api_key.get_secret_value() if settings.api_key else ""
    if use_litellm:
        transport = LiteLLMTransport(
            model=settings.model,
            api_key=api_key,
            base_url=settings.base_url,
            headers=connection["headers"],
            timeout=settings.timeout_seconds,
            max_retries=settings.max_retries,
        )
        connection["embedding"] = transport.embed
    return OpenAIEmbeddingProvider(
        model=settings.model,
        api_key=api_key,
        base_url=settings.base_url,
        dim=settings.dim if dim is None else dim,
        dimensions=settings.dimensions,
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries,
        batch_size=settings.batch_size,
        max_concurrent=settings.max_concurrent,
        query_max_concurrent=settings.query_max_concurrent,
        **connection,
    )
