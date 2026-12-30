"""Rerank provider adapters (one provider per file).

Public surface:

- :class:`RerankProvider` — Protocol every provider satisfies.
- :class:`RerankResult` / :class:`RerankServiceError` — value type + error.
- :class:`RerankError` — backward-compat alias for :class:`RerankServiceError`.
- :class:`DeepInfraRerankProvider` — DeepInfra inference-API rerank.
- :class:`VllmRerankProvider` — OpenAI-compat ``/v1/rerank`` (vLLM,
  self-hosted, other compatible servers).
- :class:`DashScopeRerankProvider` — DashScope (Aliyun Bailian)
  ``gte-rerank-v2`` native text-rerank endpoint.
- :func:`build_rerank_provider` — settings-driven factory that picks
  the concrete provider via ``settings.provider``.
- :func:`resolve_rerank_settings` — effective settings for inline or named routes.

There is no process-wide accessor: the application bootstrap builds the
provider and injects it, or ``None`` when rerank is not configured.

External usage::

    from everos.component.rerank import build_rerank_provider, resolve_rerank_settings

    provider = build_rerank_provider(resolve_rerank_settings(settings))
    scored = await provider.rerank("how to file a claim", documents)
"""

from everos.core.errors import RerankServiceError as RerankServiceError

from .dashscope_provider import DashScopeRerankProvider as DashScopeRerankProvider
from .deepinfra_provider import DeepInfraRerankProvider as DeepInfraRerankProvider
from .factory import build_rerank_provider as build_rerank_provider
from .protocol import RerankError as RerankError
from .protocol import RerankProvider as RerankProvider
from .protocol import RerankResult as RerankResult
from .resolver import RERANK_SCENARIOS as RERANK_SCENARIOS
from .resolver import resolve_rerank_settings as resolve_rerank_settings
from .vllm_provider import VllmRerankProvider as VllmRerankProvider

__all__ = [
    "RERANK_SCENARIOS",
    "DashScopeRerankProvider",
    "DeepInfraRerankProvider",
    "RerankError",
    "RerankProvider",
    "RerankResult",
    "RerankServiceError",
    "VllmRerankProvider",
    "build_rerank_provider",
    "resolve_rerank_settings",
]
