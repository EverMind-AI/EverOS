"""Load the optional LiteLLM SDK only for explicitly selected routes."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Mapping
from importlib import import_module
from typing import TYPE_CHECKING, Any, TypeVar

import httpx
import openai
from openai.types import Embedding
from pydantic import ValidationError

from everos.core.utils.redact import is_secret_key

if TYPE_CHECKING:
    from openai.types import CreateEmbeddingResponse
    from openai.types.chat import ChatCompletion

_CHAT_FIELDS = frozenset(
    {
        "model",
        "messages",
        "response_format",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "stop",
        "n",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "reasoning_effort",
        "extra_body",
        "timeout",
    }
)
_Response = TypeVar("_Response")
_OPENAI_SDK_ROUTES = frozenset(
    {
        "openai",
        "custom_openai",
        "text-completion-openai",
        "aiohttp_openai",
        "azure",
        "openrouter",
        "mistral",
    }
)
_ROUTE_FIELDS = frozenset(
    {
        "api_base",
        "base_url",
        "model",
        "custom_llm_provider",
        "headers",
        "extra_headers",
        "fallbacks",
        "stream",
    }
)


class LiteLLMTransport:
    """Send OpenAI-shaped requests through a configured LiteLLM connection."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        headers: Mapping[str, str],
        timeout: float,
        max_retries: int,
    ) -> None:
        provider, separator, model_id = model.partition("/")
        if not separator or not provider or not model_id.strip():
            raise ValueError("A LiteLLM model needs a provider-prefixed model ID")
        if not api_key.strip():
            raise ValueError("A LiteLLM endpoint requires an explicit API key")
        _check_url(base_url)
        self._provider = provider
        self._max_retries = max_retries
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["LITELLM_OFFLINE_MODE"] = "True"
        os.environ["LITELLM_SUPPRESS_STARTUP_OUTPUT"] = "True"
        try:
            self._sdk = import_module("litellm")
        except ImportError:
            raise ValueError(
                "Install everos[litellm] to use a LiteLLM endpoint"
            ) from None
        if provider not in self._sdk.provider_list:
            raise ValueError("A LiteLLM model needs a recognized provider prefix")
        if (
            provider in _OPENAI_SDK_ROUTES
            or provider in self._sdk.openai_compatible_providers
        ):
            raise ValueError('Use api_type = "openai" for OpenAI-compatible endpoints')
        if self._global_proxy_enabled():
            raise ValueError("The LiteLLM global proxy conflicts with a named endpoint")
        self._sdk.suppress_debug_info = True
        self._options = {
            "api_key": api_key,
            "api_base": base_url,
            "extra_headers": dict(headers),
            "timeout": timeout,
            "num_retries": 0,
            "max_retries": 0,
            "drop_params": False,
            "turn_off_message_logging": True,
            "fallbacks": (),
            "caching": False,
        }

    async def complete(self, **request: Any) -> ChatCompletion:
        """Call the SDK using the connection selected during configuration."""
        if (
            request.keys() - _CHAT_FIELDS
            or not isinstance(model := request.get("model"), str)
            or not model.startswith(f"{self._provider}/")
            or not _safe_extra_body(request.get("extra_body"))
        ):
            raise openai.OpenAIError(
                "LiteLLM request options must preserve the configured connection"
            )
        return await self._send(self._sdk.acompletion, self._options | request)

    async def embed(
        self, *, model: str, input: list[str], dimensions: int | None
    ) -> CreateEmbeddingResponse:
        """Restore input order and reject incomplete or ambiguous responses."""
        options = dict(self._options)
        if dimensions is not None:
            options["dimensions"] = dimensions
        response = await self._send(
            self._sdk.aembedding, options | {"model": model, "input": input}
        )
        try:
            ordered = sorted(
                (
                    Embedding.model_validate(item, from_attributes=True)
                    for item in response.data
                ),
                key=lambda item: item.index,
            )
        except (ValidationError, AttributeError, TypeError):
            raise openai.OpenAIError("LiteLLM returned malformed embeddings") from None
        if [item.index for item in ordered] != list(range(len(input))):
            raise openai.OpenAIError("LiteLLM returned invalid embedding indices")
        response.data = ordered
        return response

    async def _send(
        self, invoke: Callable[..., Awaitable[_Response]], options: dict[str, Any]
    ) -> _Response:
        # The SDK's retry wrapper uses process-wide settings. Keep the budget
        # local to this route and leave higher-level reply retries untouched.
        attempt = 0
        while True:
            if self._global_proxy_enabled():
                raise openai.OpenAIError(
                    "The LiteLLM global proxy conflicts with a named endpoint"
                )
            try:
                return await invoke(**options)
            except openai.OpenAIError as exc:
                status = getattr(exc, "status_code", None)
                retryable = (
                    isinstance(exc, openai.APIConnectionError)
                    if status is None
                    else status in {408, 409, 429} or 500 <= status < 600
                )
                if attempt >= self._max_retries or not retryable:
                    raise
            await asyncio.sleep(0.5 * 2 ** min(attempt, 4))
            attempt += 1

    def _global_proxy_enabled(self) -> bool:
        enabled = os.environ.get("USE_LITELLM_PROXY", "").strip().lower()
        return enabled in {"true", "yes", "1", "on"} or bool(
            getattr(self._sdk, "use_litellm_proxy", False)
        )


def _safe_extra_body(body: object) -> bool:
    """Keep provider body parameters separate from SDK routing and credentials."""
    return body is None or (
        isinstance(body, Mapping)
        and all(key not in _ROUTE_FIELDS and not is_secret_key(key) for key in body)
    )


def _check_url(base_url: str) -> None:
    try:
        url = httpx.URL(base_url)
        if url.is_absolute_url and url.scheme in {"http", "https"} and not url.userinfo:
            return
    except (httpx.InvalidURL, ValueError):
        pass
    raise ValueError(
        "A LiteLLM base_url needs an absolute HTTP(S) URL without URL credentials"
    )
