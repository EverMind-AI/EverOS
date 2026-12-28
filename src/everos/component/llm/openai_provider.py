"""EverOS's implementation of the everalgo ``LLMClient`` contract.

:class:`OpenAIProvider` uses ``openai.AsyncOpenAI`` for OpenAI-compatible
endpoints. An optional transport can supply completions with the same reply
shape so SDK-backed routes share validation, retry budgets and observation.

``achat`` follows the recommended flow of ``llm-contract.md`` §7, one private
method per step:

1. ``_build_request`` -- build the request once; keep the same output cap,
   so no retry can raise ``max_tokens`` (§3.1). ``None`` falls back to the
   configured default and is otherwise left out. Messages go out via
   ``model_dump()``, multimodal parts included (§3.2).
2. ``_send`` -- adapt explicitly rejected options before retrying. The SDK
   handles transport retries via ``max_retries``.
   ``asyncio.CancelledError`` is never caught (§3.3).
3. ``_check_upstream`` -- a flagged refusal, ``content_filter`` or absent
   content raises (§3.4, §3.5); a ``length`` cut-off, no choice and ``abort``
   / ``error`` fail only this attempt.
4. ``_validate`` -- ``model_validate_json`` against the caller's
   ``response_format``; a mismatch fails only this attempt (§7.1). A reply
   that validates once its trailing commas are removed is returned repaired.
5. ``_request_valid_reply`` -- the identical request again after a failed
   attempt, within two budgets: ``truncated_reply_retries`` after a ``length``
   cut-off, ``invalid_reply_retries`` after any other. Each completion is
   reported to the observer.
"""

from __future__ import annotations

__all__ = ["OpenAIProvider", "ResponseFormatMode"]

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

import openai
from everalgo.llm import to_openai_response_format
from pydantic import BaseModel, ValidationError

from everos.component.connection import isolated_openai_headers
from everos.core.errors import UpstreamErrorDetail
from everos.core.observability.logging import get_logger
from everos.core.utils.redact import (
    collect_secrets,
    mask_secrets,
    masked_exception_message,
    safe_exception_cause,
)

from .errors import LLMCallError
from .observer import LLMCallObserver, NullObserver, TokenUsage

try:
    from openai import Omit
except ImportError:  # Early OpenAI 1.x used the sentinel before exporting it.
    from openai._types import Omit

if TYPE_CHECKING:
    import httpx
    from everalgo.llm import LLMMessage
    from openai.types.chat import ChatCompletion

logger = get_logger(__name__)

ResponseFormatMode = Literal["json_schema", "json_object", "prompt_only"]

# The identical request meets the same filter again.
_FILTERED_REASONS: Final = frozenset({"content_filter"})

# The generation reached the output cap. A sampled reply that ran away usually
# finishes when sent again; one long by nature reaches the cap again, which only
# a larger max_tokens fixes, and no retry raises it (§3.1).
_CAPPED_REASONS: Final = frozenset({"length"})

# vLLM-style gateways report these when the server gave up on a generation it
# could have finished, so the identical request may well succeed.
_ABORTED_REASONS: Final = frozenset({"abort", "error"})

type _ResendableReason = Literal["invalid_reply", "transport", "cut_short"]


class _AttemptFailedError(Exception):
    """This attempt's reply is unusable, but resending the request may help.

    Args:
        message: What went wrong, without request or reply content.
        reason: The :class:`LLMCallError` reason if no attempt succeeds.
        error_count: Validation errors found, when validation is what failed.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: _ResendableReason,
        error_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason: _ResendableReason = reason
        self.error_count = error_count


class OpenAIProvider:
    """``LLMClient`` over an OpenAI-compatible Chat Completions endpoint.

    Satisfies :class:`everalgo.llm.LLMClient` structurally (PEP 544) and passes
    every required and optional check of ``everalgo.testing.conformance``.

    Args:
        model: Model id every request names, unless a call's ``**extra``
            overrides ``model``.
        api_key: Bearer credential, already unwrapped from ``SecretStr``.
        headers: Named provider's HTTP headers, isolated from SDK environment
            headers. An empty mapping also selects this isolation; ``None``
            retains legacy SDK environment behavior. Authorization is reserved
            for ``auth``.
        auth: ``bearer`` uses ``api_key``; ``none`` omits Authorization even
            when the environment or request extras provide a credential.
        base_url: OpenAI-compatible endpoint; ``None`` means the SDK default.
        timeout: Per-request timeout in seconds.
        temperature: Sent when a call passes ``temperature=None``; ``None``
            here leaves it out of the request.
        max_tokens: Sent when a call passes ``max_tokens=None``; ``None`` here
            leaves it out of the request.
        max_retries: The SDK's own transport retry count; ``None`` keeps the
            SDK default. It multiplies with every retry layered above.
        extra: Request fields merged into every call; a call's ``**extra``
            wins on a key collision. Non-standard fields must sit under
            ``extra_body`` -- the SDK rejects unknown top-level names.
        response_format_mode: How the reply format is requested --
            ``json_schema`` sends the strict schema, ``json_object`` JSON mode,
            ``prompt_only`` nothing (the prompt alone asks for JSON).
        invalid_reply_retries: Extra attempts after an attempt whose reply
            fails validation, carries no choice, or was aborted upstream.
        truncated_reply_retries: Extra attempts after an attempt whose reply
            reached the output cap (``finish_reason`` ``length``), counted
            apart from ``invalid_reply_retries``.
        observer: Notified of every completion received, failed ones included.
        http_client: Passed to ``openai.AsyncOpenAI``; tests inject an
            ``httpx.AsyncClient`` over ``httpx.MockTransport`` here.
        completion: Alternate transport for OpenAI-shaped completion replies.

    Raises:
        ValueError: If ``invalid_reply_retries`` or ``truncated_reply_retries``
            is negative.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        headers: Mapping[str, str] | None = None,
        auth: Literal["bearer", "none"] = "bearer",
        base_url: str | None = None,
        timeout: float = 60.0,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_retries: int | None = None,
        extra: Mapping[str, Any] | None = None,
        response_format_mode: ResponseFormatMode = "json_schema",
        invalid_reply_retries: int = 1,
        truncated_reply_retries: int = 1,
        observer: LLMCallObserver | None = None,
        http_client: httpx.AsyncClient | None = None,
        completion: Callable[..., Awaitable[ChatCompletion]] | None = None,
    ) -> None:
        for name, retries in (
            ("invalid_reply_retries", invalid_reply_retries),
            ("truncated_reply_retries", truncated_reply_retries),
        ):
            if retries < 0:
                raise ValueError(f"{name} must be >= 0, got {retries}")
        if headers and any(name.lower() == "authorization" for name in headers):
            raise ValueError("Authorization is reserved; configure auth and api_key")
        self._auth = auth
        self._named_header_names = (
            {name.lower() for name in headers}
            | {"authorization", "openai-organization", "openai-project"}
            if headers is not None
            else None
        )
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._extra: dict[str, Any] = dict(extra or {})
        self._response_format_mode: ResponseFormatMode = response_format_mode
        self._invalid_reply_retries = invalid_reply_retries
        self._truncated_reply_retries = truncated_reply_retries
        self._observer: LLMCallObserver = observer or NullObserver()
        client_kwargs: dict[str, Any] = {
            # The SDK requires a nonempty credential even for anonymous servers.
            # This internal placeholder never reaches the wire: _send explicitly
            # omits Authorization for every anonymous request.
            "api_key": api_key if auth == "bearer" else "unused",
            "base_url": base_url,
            "timeout": timeout,
        }
        if headers is not None:
            client_kwargs["default_headers"] = isolated_openai_headers(
                headers, api_key=api_key, auth=auth
            )
        if max_retries is not None:
            client_kwargs["max_retries"] = max_retries
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        self._completion = completion
        self._client = (
            openai.AsyncOpenAI(**client_kwargs) if completion is None else None
        )
        self._secrets = collect_secrets(
            {
                "api_key": api_key,
                "authorization": f"Bearer {api_key}",
                "base_url": base_url,
                "extra": self._extra,
                "headers": {
                    **(dict(http_client.headers) if http_client is not None else {}),
                    **(headers or {}),
                },
            }
        )

    async def achat(
        self,
        messages: list[LLMMessage],
        *,
        response_format: type[BaseModel],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **extra: Any,
    ) -> str:
        """Send one chat request; see :meth:`everalgo.llm.LLMClient.achat`.

        Returns:
            The reply text, already validated against ``response_format``.

        Raises:
            LLMCallError: The upstream refused, cut the generation short or
                sent no content; the request failed in transport; or no
                attempt produced a reply that validates.
            TypeError: ``response_format_mode`` is ``json_schema`` and
                ``response_format`` is a ``RootModel``.
            ValueError: ``response_format_mode`` is ``json_schema`` and
                ``response_format`` lies outside the strict schema subset.
        """
        request = self._build_request(
            messages,
            response_format,
            temperature=temperature,
            max_tokens=max_tokens,
            extra=extra,
        )
        return await self._request_valid_reply(request, response_format)

    def _build_request(
        self,
        messages: list[LLMMessage],
        response_format: type[BaseModel],
        *,
        temperature: float | None,
        max_tokens: int | None,
        extra: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build the request: call values beat defaults, None omitted, extras last."""
        optional: dict[str, Any] = {
            "temperature": (
                temperature if temperature is not None else self._temperature
            ),
            "max_tokens": max_tokens if max_tokens is not None else self._max_tokens,
            "response_format": to_openai_response_format(
                response_format, self._response_format_mode
            ),
        }
        return {
            "model": self._model,
            "messages": [message.model_dump() for message in messages],
            **{key: value for key, value in optional.items() if value is not None},
            **self._extra,
            **extra,
        }

    async def _request_valid_reply(
        self, request: dict[str, Any], response_format: type[BaseModel]
    ) -> str:
        """Send ``request`` until a reply passes every check, within two budgets.

        A reply cut off at the output cap spends ``truncated_reply_retries``;
        every other failed attempt spends ``invalid_reply_retries``. Neither
        spends the other's, so a runaway generation cannot use up the resend an
        unparsable reply needs, nor the other way round.

        Raises:
            LLMCallError: As in :meth:`achat`.
        """
        # Call-specific extras may override defaults; keep their credentials local
        # so concurrent requests never change one another's masking set.
        secrets = (*self._secrets, *collect_secrets(request))
        retries_left = {
            "cut_short": self._truncated_reply_retries,
            "other": self._invalid_reply_retries,
        }
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self._attempt(request, response_format, attempt, secrets)
            except _AttemptFailedError as failure:
                budget = "cut_short" if failure.reason == "cut_short" else "other"
                self._log_failed_attempt(
                    failure, attempt, retries_left[budget], secrets
                )
                if not retries_left[budget]:
                    # Chained to the ValidationError, if that is what failed.
                    raise LLMCallError(
                        mask_secrets(
                            f"no usable reply in {attempt} attempts "
                            f"(model={self._model!r}, response_format_mode="
                            f"{self._response_format_mode!r}): {failure}",
                            secrets,
                        ),
                        reason=failure.reason,
                    ) from (
                        safe_exception_cause(failure.__cause__, secrets)
                        if isinstance(failure.__cause__, Exception)
                        else None
                    )
                retries_left[budget] -= 1

    async def _attempt(
        self,
        request: dict[str, Any],
        response_format: type[BaseModel],
        attempt: int,
        secrets: Sequence[str],
    ) -> str:
        """Run one attempt: send, report the completion, check it, validate it.

        Raises:
            _AttemptFailedError: This attempt's reply is unusable but resendable.
            LLMCallError: The failure is final for the whole call.
        """
        completion = await self._send(request, secrets)
        self._observe(completion, attempt, secrets)
        try:
            text = _check_upstream(completion)
        except LLMCallError as exc:
            message = mask_secrets(str(exc), secrets)
            if message != str(exc):
                raise LLMCallError(message, reason=exc.reason) from None
            raise
        return _validate(text, response_format)

    async def _send(
        self, request: dict[str, Any], secrets: Sequence[str]
    ) -> ChatCompletion:
        """Send via the configured transport, preserving the output cap.

        Raises:
            LLMCallError: ``reason="transport"`` when the SDK gives up.
        """
        client = self._client
        if client is not None and (
            self._named_header_names is not None or self._auth == "none"
        ):
            reserved = self._named_header_names or {"authorization"}
            headers = {
                name: value
                for name, value in (request.get("extra_headers") or {}).items()
                if name.lower() not in reserved
            }
            if self._auth == "none":
                # The SDK validates anonymous auth via a per-request omission.
                # Its dict may also carry another casing from the environment.
                for name in client.default_headers:
                    if name.lower() == "authorization":
                        headers[name] = Omit()
                headers["Authorization"] = Omit()
            request = {**request, "extra_headers": headers}
        try:
            if self._completion is not None:
                return await self._completion(**request)
            assert client is not None
            while True:
                try:
                    return await client.chat.completions.create(**request)
                except openai.BadRequestError as exc:
                    if not _adapt_rejected_option(request, exc):
                        raise
        except openai.OpenAIError as exc:
            raise LLMCallError(
                masked_exception_message(exc, secrets),
                reason="transport",
                upstream=UpstreamErrorDetail(
                    service="llm",
                    status=getattr(exc, "status_code", None),
                    message=mask_secrets(
                        exc.response.text
                        if isinstance(exc, openai.APIStatusError)
                        else str(exc),
                        secrets,
                    ),
                ),
            ) from safe_exception_cause(exc, secrets)

    def _observe(
        self, completion: ChatCompletion, attempt: int, secrets: Sequence[str]
    ) -> None:
        usage = getattr(completion, "usage", None)
        finish_reason = (
            completion.choices[0].finish_reason if completion.choices else None
        )
        self._observer.on_completion(
            model=mask_secrets(completion.model or self._model, secrets),
            usage=(
                TokenUsage(usage.prompt_tokens, usage.completion_tokens)
                if usage is not None
                else None
            ),
            finish_reason=mask_secrets(finish_reason, secrets)
            if finish_reason
            else None,
            attempt=attempt,
        )

    def _log_failed_attempt(
        self,
        failure: _AttemptFailedError,
        attempt: int,
        retries_left: int,
        secrets: Sequence[str],
    ) -> None:
        """Log a failed attempt; ``retries_left`` is its budget's, 0 = giving up."""
        logger.warning(
            "llm_attempt_failed",
            reason=failure.reason,
            detail=mask_secrets(str(failure), secrets),
            error_count=failure.error_count,
            attempt=attempt,
            retries_left=retries_left,
            model=mask_secrets(self._model, secrets),
            response_format_mode=self._response_format_mode,
        )


def _adapt_rejected_option(
    request: dict[str, Any], error: openai.BadRequestError
) -> bool:
    """Each correction removes its triggering key, bounding resends to two."""
    if (
        error.param == "max_tokens"
        and error.code == "unsupported_parameter"
        and "max_completion_tokens" in error.message
        and "max_tokens" in request
        and "max_completion_tokens" not in request
    ):
        request["max_completion_tokens"] = request.pop("max_tokens")
        return True
    if (
        error.param == "temperature"
        and error.code == "unsupported_value"
        and "Only the default (1) value is supported" in error.message
        and "temperature" in request
    ):
        del request["temperature"]
        return True
    return False


def _check_upstream(completion: ChatCompletion) -> str:
    """Return the reply text unless the upstream reported it unusable.

    Raises:
        _AttemptFailedError: No choice, a generation that reached the output
            cap, or one aborted upstream.
        LLMCallError: A flagged refusal, a filtered generation, or no content.
    """
    # OpenRouter answers some upstream rejections with a 200 and no choices.
    if not completion.choices:
        raise _AttemptFailedError(
            f"upstream returned no choices (model={completion.model!r})",
            reason="transport",
        )
    choice = completion.choices[0]
    # Before the content: a refusal may be phrased as JSON the operator accepts.
    if getattr(choice.message, "refusal", None):
        raise LLMCallError(
            f"upstream refused (model={completion.model!r})", reason="refusal"
        )
    # Before the content too: a reply cut right after its closing brace parses.
    if choice.finish_reason in _FILTERED_REASONS:
        raise LLMCallError(
            f"generation cut short (model={completion.model!r}, "
            f"finish_reason={choice.finish_reason!r})",
            reason="cut_short",
        )
    if choice.finish_reason in _CAPPED_REASONS:
        raise _AttemptFailedError(
            f"generation cut short (model={completion.model!r}, "
            f"finish_reason={choice.finish_reason!r})",
            reason="cut_short",
        )
    if choice.finish_reason in _ABORTED_REASONS:
        raise _AttemptFailedError(
            f"generation aborted upstream (finish_reason={choice.finish_reason!r})",
            reason="transport",
        )
    if choice.message.content is None:
        raise LLMCallError(
            f"upstream returned no content (model={completion.model!r}, "
            f"finish_reason={choice.finish_reason!r})",
            reason="no_content",
        )
    return choice.message.content


def _validate(text: str, response_format: type[BaseModel]) -> str:
    """Check ``text`` against the caller's own model, as the operator will.

    Some OpenAI-compatible models (in JSON mode or prompt-only) end an object
    or array with a trailing comma, ``{"a": 1,}``, which strict JSON rejects
    and which resending the identical request tends to reproduce. Such a
    reply is validated once more with those commas removed.

    Others wrap the JSON in a markdown code fence (``\\u0060\\u0060\\u0060json
    ... \\u0060\\u0060\\u0060``) when no schema is enforced on the wire
    (``json_object`` / ``prompt_only``). Such a reply is validated once more
    with the fence stripped. Both repairs run before a resend.

    Returns:
        The text the operator should parse: ``text``, or its repair.

    Raises:
        _AttemptFailedError: Neither ``text`` nor a repair validates;
            chained to the ``ValidationError`` of ``text``.
    """
    try:
        response_format.model_validate_json(text)
    except ValidationError as exc:
        unfenced = _strip_markdown_fence(text)
        repaired = _strip_trailing_commas(unfenced)
        if repaired != text and _validates(repaired, response_format):
            return repaired
        raise _AttemptFailedError(
            f"reply failed validation against {response_format.__name__}",
            reason="invalid_reply",
            error_count=exc.error_count(),
        ) from exc
    return text


def _validates(text: str, response_format: type[BaseModel]) -> bool:
    try:
        response_format.model_validate_json(text)
    except ValidationError:
        return False
    return True


def _strip_trailing_commas(text: str) -> str:
    """Drop each comma that only whitespace separates from a ``}`` or ``]``.

    Commas inside string literals are kept, escaped quotes included.
    """
    out: list[str] = []
    comma: int | None = None  # index in ``out`` of the last comma seen
    in_string = escaped = False
    for ch in text:
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch.isspace():
            out.append(ch)
            continue
        if ch in "}]" and comma is not None:
            del out[comma]
        comma = len(out) if ch == "," else None
        out.append(ch)
        in_string = ch == '"'
    return "".join(out)


def _strip_markdown_fence(text: str) -> str:
    """Strip a leading and trailing markdown code fence from ``text``.

    When no schema is enforced on the wire (``json_object`` / ``prompt_only``),
    some OpenAI-compatible models wrap the JSON reply in a ```` ```json ... ``` ````
    fence. ``model_validate_json`` rejects the fence, so the fenced reply is
    repaired before validation by dropping a leading ```` ``` ```` (with an
    optional language tag such as ``json``) and a trailing ```` ``` ````.

    Only a single outer fence is stripped; fenced code that appears inside a
    string value is part of the reply's content and is left untouched, as it is
    only reachable after the surrounding JSON has been parsed. A reply that is
    not fenced is returned unchanged.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    # Drop the opening fence line (``` or ```json).
    first_newline = stripped.find("\n")
    if first_newline == -1:
        return text  # one line, no JSON to recover
    inner = stripped[first_newline + 1 :]
    if inner.endswith("```"):
        inner = inner[:-3]
    return inner.strip()
