"""Build :class:`OpenAIProvider` instances from settings.

Every place the application calls an LLM is a task
(:class:`~everos.config.LLMTask`) whose client is ``[llm]`` with that task's
``[llm.<task>]`` section laid over it. :func:`resolve_llm_task` is the one
place that merge happens: each field is taken from the first section that sets
it -- the task's own section, then (decider only) the deprecated ``[decider]``
fields, then the task's own defaults (:data:`~everos.config.LLM_TASK_DEFAULTS`),
then ``[llm]`` -- and the section that supplied it is recorded, for the
startup log and ``everos config show``. ``extra`` is one value, never merged
key by key. :func:`llm_client_config` checks the result is usable, raising
:class:`LLMNotConfiguredError` when the key or base URL is missing, and
:func:`build_llm_task_providers` builds one provider per distinct
configuration. Multimodal parsing has its own section, read by
:func:`resolve_multimodal_config`.

With ``[observability] enabled`` each provider reports its completions to a
:class:`TracingObserver` (see :func:`observer_for`); otherwise to a
:class:`NullObserver`.
"""

from __future__ import annotations

__all__ = [
    "LLMClientConfig",
    "LLMNotConfiguredError",
    "LLMTaskResolution",
    "build_llm_provider",
    "build_llm_task_providers",
    "llm_client_config",
    "observer_for",
    "resolve_llm_task",
    "resolve_llm_tasks",
    "resolve_multimodal_config",
    "resolve_multimodal_tasks",
]

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Final
from urllib.parse import urlsplit

from pydantic import BaseModel, SecretStr

from everos.component.connection import resolve_provider_connection
from everos.component.litellm_transport import LiteLLMTransport
from everos.config import (
    LLM_TASK_DEFAULTS,
    DeciderSettings,
    EndpointApiType,
    EndpointAuth,
    LLMClientOverrides,
    LLMClientSettings,
    LLMTask,
    MultimodalSettings,
    ProviderCapability,
    Settings,
    missing_config_error,
)
from everos.core.errors import LLMNotConfiguredError

from ._tracing_observer import TracingObserver
from .observer import LLMCallObserver, NullObserver
from .openai_provider import OpenAIProvider, ResponseFormatMode

_DEFAULT_SOURCE: Final = "default"
_LEGACY_DECIDER_SOURCE: Final = "decider"

_DEDICATED_TASKS: Final = frozenset({LLMTask.DECIDER})
"""Tasks that always get a provider of their own, even when their resolved
configuration matches another task's.

The decider runs inside a search request with its own SDK retry count; a
provider fixes that count at construction, so sharing one would hand the
decider's retry budget to extraction or the reverse."""

_LEGACY_DECIDER_FIELDS: Final = tuple(
    name
    for name in LLMClientSettings.model_fields
    if name in DeciderSettings.model_fields
)
"""The LLM fields the deprecated ``[decider]`` section still carries."""


@dataclass(frozen=True)
class LLMClientConfig:
    """Everything needed to build one provider, credentials already unwrapped.

    Attributes:
        model: Model id every request names.
        api_key: Bearer credential as plain text.
        base_url: OpenAI-compatible endpoint.
        timeout: Per-request timeout in seconds.
        max_retries: SDK transport retries; ``None`` keeps the SDK default.
        extra: Request fields merged into every call.
        response_format_mode: How the reply format is requested.
        invalid_reply_retries: Extra attempts after an unusable reply.
        truncated_reply_retries: Extra attempts after a reply that reached the
            output cap.
        temperature: Sent when a call names none; ``None`` leaves it out.
        max_tokens: Sent when a call names none; ``None`` leaves it out.
        headers: Custom headers for a named provider. ``None`` keeps the
            legacy client's SDK headers.
        auth: Whether the endpoint accepts a bearer credential.
    """

    model: str
    api_key: str = field(repr=False)
    base_url: str = field(repr=False)
    timeout: float = 60.0
    max_retries: int | None = None
    extra: dict[str, Any] = field(default_factory=dict, repr=False)
    response_format_mode: ResponseFormatMode = "json_schema"
    invalid_reply_retries: int = 1
    truncated_reply_retries: int = 1
    temperature: float | None = None
    max_tokens: int | None = None
    headers: dict[str, str] | None = field(default=None, repr=False)
    auth: EndpointAuth = "bearer"
    api_type: ClassVar[EndpointApiType] = "openai"


@dataclass(frozen=True)
class _LiteLLMClientConfig(LLMClientConfig):
    """Use the same request settings with the optional SDK transport."""

    api_type: ClassVar[EndpointApiType] = "litellm"


@dataclass(frozen=True)
class LLMTaskResolution:
    """One task's effective LLM settings and the section each field came from.

    Attributes:
        task: The task resolved.
        settings: Every field's effective value.
        sources: Field name -> the section that supplied it: ``"llm.<task>"``,
            ``"decider"`` (deprecated section, decider only), ``"llm"`` or
            ``"default"``, or the named provider and endpoint paths.
        headers: The named provider's secret headers, or ``None`` for inline settings.
        auth: The selected endpoint's authentication mode.
    """

    task: LLMTask | str
    settings: LLMClientSettings
    sources: Mapping[str, str]
    headers: Mapping[str, SecretStr] | None = field(default=None, repr=False)
    auth: EndpointAuth = "bearer"
    api_type: EndpointApiType = "openai"

    @property
    def host(self) -> str | None:
        """The endpoint's host name; ``None`` when no base URL is set."""
        if not self.settings.base_url:
            return None
        return urlsplit(self.settings.base_url).hostname

    @property
    def deprecated_fields(self) -> tuple[str, ...]:
        """The fields taken from the deprecated ``[decider]`` section."""
        return tuple(
            name
            for name, source in self.sources.items()
            if source == _LEGACY_DECIDER_SOURCE
        )


def resolve_llm_task(settings: Settings, task: LLMTask) -> LLMTaskResolution:
    """Merge ``[llm]`` and ``task``'s sections into the task's effective settings.

    No credential check: a resolution of an unconfigured deployment is still
    worth showing. :func:`llm_client_config` checks.
    """
    layers = _layers(settings, task)
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for name in LLMClientSettings.model_fields:
        sources[name], values[name] = next(
            (source, layer[name]) for source, layer in layers if name in layer
        )
    headers, auth, api_type = _resolve_connection(
        settings, task, layers, values, sources
    )
    return LLMTaskResolution(
        task=task,
        settings=LLMClientSettings(**values),
        sources=MappingProxyType(sources),
        headers=headers,
        auth=auth,
        api_type=api_type,
    )


def _resolve_connection(
    settings: Settings,
    task: LLMTask,
    layers: list[tuple[str, Mapping[str, Any]]],
    values: dict[str, Any],
    sources: dict[str, str],
) -> tuple[Mapping[str, SecretStr] | None, EndpointAuth, EndpointApiType]:
    """Apply a named connection to the two inline fields and retain their sources."""
    base = settings.llm
    section = getattr(base, task.value)
    task_path = f"llm.{task}"
    ref = section.provider_ref or base.provider_ref
    same_provider = ref == base.provider_ref
    selected = section.endpoint or (base.endpoint if same_provider else None)
    path = task_path if section.provider_ref or section.endpoint else "llm"
    if not ref:
        if selected:
            raise LLMNotConfiguredError(f"[{path}].endpoint needs a provider_ref")
        return None, "bearer", "openai"

    provider = settings.providers.get(ref)
    if provider is None:
        raise LLMNotConfiguredError(f"[{path}]: unknown provider {ref!r}")
    origin = f"providers.{ref}"
    connection = resolve_provider_connection(
        provider,
        origin=origin,
        path=path,
        capability="chat",
        selected=selected,
        error_type=LLMNotConfiguredError,
    )
    selected = connection.endpoint
    implicit_endpoint = connection.implicit_endpoint
    url, url_source, auth = connection.base_url, connection.source, connection.auth

    same_endpoint = same_provider and selected == (base.endpoint or implicit_endpoint)
    for name, inherit, fallback in (
        ("api_key", same_provider, (origin, provider.api_key)),
        ("base_url", same_endpoint, (url_source, url)),
    ):
        sources[name], values[name] = _connection_field(
            name, layers, task_path, inherit, fallback
        )

    extra = values["extra"]
    if extra.get("extra_headers"):
        if sources["extra"] == task_path or (
            same_provider and sources["extra"] == "llm"
        ):
            raise LLMNotConfiguredError(
                f"Set connection headers in [{origin}].headers instead of "
                f"[{sources['extra']}].extra.extra_headers"
            )
        # Other request options can cross a provider boundary.
        values["extra"] = {k: v for k, v in extra.items() if k != "extra_headers"}
    return provider.headers, auth, connection.api_type


def _connection_field(
    name: str,
    layers: list[tuple[str, Mapping[str, Any]]],
    task_path: str,
    inherit: bool,
    fallback: tuple[str, Any],
) -> tuple[str, Any]:
    """Use the nearest nonblank inline value that belongs to this connection."""
    for source, layer in layers:
        if source == _DEFAULT_SOURCE or (not inherit and source != task_path):
            continue
        value = layer.get(name)
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if raw and raw.strip():
            return source, value
    return fallback


def resolve_llm_tasks(settings: Settings) -> dict[LLMTask, LLMTaskResolution]:
    """:func:`resolve_llm_task` for every task, in :class:`LLMTask` order."""
    return {task: resolve_llm_task(settings, task) for task in LLMTask}


def _layers(settings: Settings, task: LLMTask) -> list[tuple[str, Mapping[str, Any]]]:
    """``task``'s field sources, highest priority first; the last sets every field."""
    base = settings.llm
    names = LLMClientSettings.model_fields
    everything = {name: getattr(base, name) for name in names}
    layers: list[tuple[str, Mapping[str, Any]]] = [
        (f"llm.{task}", _values_set(getattr(base, task.value), names))
    ]
    if task is LLMTask.DECIDER:
        layers.append(
            (
                _LEGACY_DECIDER_SOURCE,
                _values_set(settings.decider, _LEGACY_DECIDER_FIELDS),
            )
        )
    layers += [
        (_DEFAULT_SOURCE, LLM_TASK_DEFAULTS.get(task, {})),
        ("llm", {k: v for k, v in everything.items() if k in base.model_fields_set}),
        (_DEFAULT_SOURCE, everything),
    ]
    return layers


def _values_set(section: BaseModel, names: Iterable[str]) -> dict[str, Any]:
    """The fields among ``names`` that ``section`` sets; ``None`` means unset."""
    values = {name: getattr(section, name) for name in names}
    return {name: value for name, value in values.items() if value is not None}


def llm_client_config(resolution: LLMTaskResolution) -> LLMClientConfig:
    """Turn a resolution into a buildable configuration.

    Raises:
        LLMNotConfiguredError: The resolved key or base URL is empty; the
            message names the task and the ``[llm]`` section.
    """
    cfg = resolution.settings
    api_key = cfg.api_key.get_secret_value() if cfg.api_key is not None else ""
    if (not api_key and resolution.auth == "bearer") or not cfg.base_url:
        if not isinstance(resolution.task, LLMTask):
            raise LLMNotConfiguredError(
                missing_config_error(
                    "Multimodal LLM api_key and base_url",
                    f"multimodal.{resolution.task}",
                )
            )
        source = resolution.sources.get("api_key", "llm")
        raise LLMNotConfiguredError(
            missing_config_error(
                f"LLM api_key and base_url (task {resolution.task})",
                source if source.startswith("providers.") else "llm",
            )
        )
    config_type = (
        _LiteLLMClientConfig if resolution.api_type == "litellm" else LLMClientConfig
    )
    return config_type(
        model=cfg.model,
        api_key=api_key,
        base_url=cfg.base_url,
        timeout=cfg.timeout_seconds,
        max_retries=cfg.sdk_max_retries,
        extra=dict(cfg.extra),
        response_format_mode=cfg.response_format_mode,
        invalid_reply_retries=cfg.invalid_reply_retries,
        truncated_reply_retries=cfg.truncated_reply_retries,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        headers=(
            {
                name: value.get_secret_value()
                for name, value in resolution.headers.items()
            }
            if resolution.headers is not None
            else None
        ),
        auth=resolution.auth,
    )


def build_llm_provider(
    config: LLMClientConfig, *, observer: LLMCallObserver | None = None
) -> OpenAIProvider:
    """Build the provider ``config`` describes.

    Args:
        config: Resolved client configuration.
        observer: Receives every completion; ``None`` discards them.

    Returns:
        A provider that satisfies :class:`everalgo.llm.LLMClient`.
    """
    transport = None
    if config.api_type == "litellm":
        try:
            transport = LiteLLMTransport(
                model=config.model,
                api_key=config.api_key,
                base_url=config.base_url,
                headers=config.headers or {},
                timeout=config.timeout,
                max_retries=(
                    config.max_retries if config.max_retries is not None else 2
                ),
            )
        except ValueError as exc:
            raise LLMNotConfiguredError(str(exc)) from None
    return OpenAIProvider(
        model=config.model,
        api_key=config.api_key,
        headers=config.headers,
        auth=config.auth,
        base_url=config.base_url,
        timeout=config.timeout,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_retries=config.max_retries,
        extra=config.extra,
        response_format_mode=config.response_format_mode,
        invalid_reply_retries=config.invalid_reply_retries,
        truncated_reply_retries=config.truncated_reply_retries,
        observer=observer,
        **({"completion": transport.complete} if transport is not None else {}),
    )


def build_llm_task_providers[Task: str](
    configs: Mapping[Task, LLMClientConfig],
    *,
    observer: LLMCallObserver | None = None,
) -> dict[Task, OpenAIProvider]:
    """One provider per task; tasks with equal configurations share one.

    Sharing keeps a single-model deployment on one connection pool, as before
    tasks existed. The decider always gets its own (see ``_DEDICATED_TASKS``).

    Args:
        configs: Each task's buildable configuration.
        observer: Receives every provider's completions.

    Returns:
        The provider for each task in ``configs``.
    """
    shared: list[tuple[LLMClientConfig, OpenAIProvider]] = []
    providers: dict[Task, OpenAIProvider] = {}
    for task, config in configs.items():
        if task in _DEDICATED_TASKS:
            providers[task] = build_llm_provider(config, observer=observer)
            continue
        provider = next((p for c, p in shared if c == config), None)
        if provider is None:
            provider = build_llm_provider(config, observer=observer)
            shared.append((config, provider))
        providers[task] = provider
    return providers


def resolve_multimodal_config(settings: Settings) -> LLMClientConfig:
    """Return the default visual client for callers expecting one parser config."""
    return llm_client_config(resolve_multimodal_tasks(settings)["vision"])


def resolve_multimodal_tasks(settings: Settings) -> dict[str, LLMTaskResolution]:
    """Resolve each parser destination, including the fallback for other documents."""
    routes = {}
    for capability, scenarios in (
        ("vision", ("", "add_image", "add_pdf", "knowledge_image", "knowledge_pdf")),
        ("audio", ("add", "knowledge")),
    ):
        root = settings.multimodal
        group = getattr(root, capability)
        for scenario in scenarios:
            task = f"{capability}.{scenario}" if scenario else capability
            sections: list[tuple[str, MultimodalSettings | LLMClientOverrides]] = [
                ("multimodal", root),
                (f"multimodal.{capability}", group),
            ]
            if scenario:
                sections.append((f"multimodal.{task}", getattr(group, scenario)))
            routes[task] = _multimodal_route(settings, task, capability, sections)
    return routes


def _multimodal_route(
    settings: Settings,
    task: str,
    capability: ProviderCapability,
    sections: list[tuple[str, MultimodalSettings | LLMClientOverrides]],
) -> LLMTaskResolution:
    names = LLMClientSettings.model_fields
    values = {name: getattr(settings.multimodal, name) for name in names}
    sources = dict.fromkeys(names, _DEFAULT_SOURCE)
    ref = endpoint = url_endpoint = None
    path = f"multimodal.{task}"
    for source, section in sections:
        if section.provider_ref and section.provider_ref != ref:
            ref = section.provider_ref
            endpoint = None
            values["api_key"] = values["base_url"] = None
            if values["extra"].get("extra_headers"):
                values["extra"] = {
                    k: v for k, v in values["extra"].items() if k != "extra_headers"
                }
        if section.endpoint:
            if not ref:
                raise LLMNotConfiguredError(f"[{source}].endpoint needs a provider_ref")
            endpoint = section.endpoint
        for name in names.keys() & section.model_fields_set:
            value = getattr(section, name)
            raw = value.get_secret_value() if isinstance(value, SecretStr) else value
            if value is None or (ref and isinstance(raw, str) and not raw.strip()):
                continue
            if name == "base_url":
                url_endpoint = endpoint
            values[name] = value
            sources[name] = source
    headers = None
    auth = "bearer"
    if ref:
        origin = f"providers.{ref}"
        provider = settings.providers.get(ref)
        if provider is None:
            raise LLMNotConfiguredError(f"[{path}]: unknown provider {ref!r}")
        connection = resolve_provider_connection(
            provider,
            origin=origin,
            path=path,
            capability=capability,
            selected=endpoint,
            error_type=LLMNotConfiguredError,
        )
        headers = provider.headers
        auth = connection.auth
        if not values["api_key"]:
            values["api_key"], sources["api_key"] = provider.api_key, origin
        if (
            not values["base_url"]
            or (url_endpoint or connection.implicit_endpoint) != connection.endpoint
        ):
            values["base_url"], sources["base_url"] = (
                connection.base_url,
                connection.source,
            )
        if values["extra"].get("extra_headers"):
            raise LLMNotConfiguredError(
                f"Set connection headers in [{origin}].headers instead of "
                f"[{path}].extra.extra_headers"
            )
    return LLMTaskResolution(
        task=task,
        settings=LLMClientSettings(**values),
        sources=MappingProxyType(sources),
        headers=headers,
        auth=auth,
    )


def observer_for(settings: Settings) -> LLMCallObserver:
    """The completion observer every LLM role reports to under ``settings``."""
    return TracingObserver() if settings.observability.enabled else NullObserver()
