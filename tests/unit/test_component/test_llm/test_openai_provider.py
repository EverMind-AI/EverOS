"""``OpenAIProvider.achat`` -- failure reasons, observer reports, request shape.

The conformance suite (``test_conformance.py``) pins the contract clauses;
this file pins EverOS's own choices on top: which ``LLMCallError.reason`` each
upstream outcome maps to, what the observer is told per attempt, how
defaults, ``None`` and ``extra`` shape the request body.
"""

from __future__ import annotations

import asyncio
import json
import traceback
from collections.abc import Callable
from typing import Any

import httpx
import openai
import pytest
from everalgo.llm import LLMMessage, StrictOutputModel
from pydantic import ValidationError

from everos.component.llm import LLMCallError, OpenAIProvider, TokenUsage

_VALID = '{"text": "ok"}'


class _Reply(StrictOutputModel):
    text: str


class _Upstream:
    """Scripted Chat Completions endpoint that records every request body."""

    def __init__(self, *responses: httpx.Response | Callable[[], Any]) -> None:
        self._responses = list(responses)
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        self.headers.append(request.headers)
        response = self._responses.pop(0)
        if callable(response):
            return await response()
        return response


def _completion(
    content: str | None = _VALID,
    *,
    finish_reason: str | None = "stop",
    refusal: str | None = None,
    usage: dict[str, int] | None = None,
    choices: bool = True,
) -> httpx.Response:
    message = {"role": "assistant", "content": content, "refusal": refusal}
    body: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "served-model",
        "choices": (
            [{"index": 0, "message": message, "finish_reason": finish_reason}]
            if choices
            else []
        ),
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


class _RecordingObserver:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def on_completion(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


def _provider(upstream: _Upstream, **overrides: Any) -> OpenAIProvider:
    kwargs: dict[str, Any] = {
        "model": "configured-model",
        "api_key": "k",
        "base_url": "http://test.local/v1",
        "max_retries": 0,
        "http_client": httpx.AsyncClient(
            transport=httpx.MockTransport(upstream.handle)
        ),
    }
    return OpenAIProvider(**(kwargs | overrides))


def _prompt() -> list[LLMMessage]:
    return [LLMMessage(role="user", content="reply as JSON")]


# ---------------------------------------------------------------------------
# LLMCallError.reason
# ---------------------------------------------------------------------------


async def test_refusal_raises_refusal() -> None:
    upstream = _Upstream(_completion(_VALID, refusal="no"))
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream).achat(_prompt(), response_format=_Reply)
    assert info.value.reason == "refusal"


async def test_a_filtered_reply_raises_cut_short_without_a_resend() -> None:
    upstream = _Upstream(_completion(_VALID, finish_reason="content_filter"))
    with pytest.raises(LLMCallError) as info:
        await _provider(
            upstream, invalid_reply_retries=3, truncated_reply_retries=3
        ).achat(_prompt(), response_format=_Reply)
    assert info.value.reason == "cut_short"
    assert len(upstream.bodies) == 1


async def test_a_reply_cut_off_at_the_cap_is_sent_again_unchanged() -> None:
    """The resend is the identical request: ``max_tokens`` is never raised."""
    upstream = _Upstream(_completion(_VALID, finish_reason="length"), _completion())
    text = await _provider(upstream, truncated_reply_retries=1).achat(
        _prompt(), response_format=_Reply, max_tokens=512
    )
    assert text == _VALID
    assert len(upstream.bodies) == 2
    assert upstream.bodies[0] == upstream.bodies[1]
    assert upstream.bodies[1]["max_tokens"] == 512


async def test_a_reply_cut_off_past_its_budget_raises_cut_short() -> None:
    upstream = _Upstream(
        _completion(_VALID, finish_reason="length"),
        _completion(_VALID, finish_reason="length"),
    )
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream, truncated_reply_retries=1).achat(
            _prompt(), response_format=_Reply
        )
    assert info.value.reason == "cut_short"
    assert len(upstream.bodies) == 2


async def test_no_truncated_reply_retries_fails_the_first_cut_off() -> None:
    upstream = _Upstream(_completion(_VALID, finish_reason="length"))
    with pytest.raises(LLMCallError) as info:
        await _provider(
            upstream, invalid_reply_retries=3, truncated_reply_retries=0
        ).achat(_prompt(), response_format=_Reply)
    assert info.value.reason == "cut_short"
    assert len(upstream.bodies) == 1


async def test_a_cut_off_and_an_invalid_reply_spend_separate_budgets() -> None:
    """One retry each: the cut-off does not use up the invalid reply's resend."""
    upstream = _Upstream(
        _completion("not json"),
        _completion(_VALID, finish_reason="length"),
        _completion(),
    )
    text = await _provider(
        upstream, invalid_reply_retries=1, truncated_reply_retries=1
    ).achat(_prompt(), response_format=_Reply)
    assert text == _VALID
    assert len(upstream.bodies) == 3


async def test_absent_content_raises_no_content() -> None:
    upstream = _Upstream(_completion(None))
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream).achat(_prompt(), response_format=_Reply)
    assert info.value.reason == "no_content"


async def test_exhausted_validation_raises_invalid_reply_chained() -> None:
    upstream = _Upstream(_completion("nope"), _completion("{}"))
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream, invalid_reply_retries=1).achat(
            _prompt(), response_format=_Reply
        )
    assert info.value.reason == "invalid_reply"
    assert isinstance(info.value.__cause__, ValidationError)
    assert len(upstream.bodies) == 2


async def test_sdk_failure_raises_transport() -> None:
    upstream = _Upstream(httpx.Response(400, json={"error": {"message": "bad"}}))
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream).achat(_prompt(), response_format=_Reply)
    assert info.value.reason == "transport"


@pytest.mark.parametrize(
    "unusable",
    [
        lambda: _completion(_VALID, finish_reason="abort"),
        lambda: _completion(_VALID, finish_reason="error"),
        lambda: _completion(choices=False),
    ],
    ids=["abort", "error", "no-choices"],
)
async def test_resendable_upstream_failures(
    unusable: Callable[[], httpx.Response],
) -> None:
    """``abort`` / ``error`` / no choices are resent, then raise ``transport``."""
    recovered = _Upstream(unusable(), _completion())
    assert await _provider(recovered).achat(_prompt(), response_format=_Reply) == _VALID

    exhausted = _Upstream(unusable(), unusable())
    with pytest.raises(LLMCallError) as info:
        await _provider(exhausted).achat(_prompt(), response_format=_Reply)
    assert info.value.reason == "transport"


@pytest.mark.parametrize(
    "retries", ["invalid_reply_retries", "truncated_reply_retries"]
)
def test_negative_retries_rejected(retries: str) -> None:
    with pytest.raises(ValueError, match=retries):
        OpenAIProvider(model="m", api_key="k", **{retries: -1})


# ---------------------------------------------------------------------------
# Trailing commas (#564)
# ---------------------------------------------------------------------------


class _Items(StrictOutputModel):
    text: str
    items: list[str]


@pytest.mark.parametrize(
    ("reply", "repaired"),
    [
        ('{"text": "ok", "items": [],}', '{"text": "ok", "items": []}'),
        (
            '{\n"text": "ok",\n"items": ["a", "b",\n],\n}',
            '{\n"text": "ok",\n"items": ["a", "b"\n]\n}',
        ),
        # A comma inside a string is the reply's content, not a trailing comma.
        ('{"text": "a, } b,]", "items": [],}', '{"text": "a, } b,]", "items": []}'),
        (
            '{"text": "say \\"x,\\"}", "items": ["y",]}',
            '{"text": "say \\"x,\\"}", "items": ["y"]}',
        ),
    ],
    ids=["object", "nested", "comma-in-string", "escaped-quote"],
)
async def test_trailing_commas_are_repaired_without_a_resend(
    reply: str, repaired: str
) -> None:
    upstream = _Upstream(_completion(reply))
    text = await _provider(upstream, invalid_reply_retries=0).achat(
        _prompt(), response_format=_Items
    )
    assert text == repaired
    assert len(upstream.bodies) == 1


async def test_repair_that_still_fails_validation_is_resent() -> None:
    """Removing trailing commas does not excuse a missing field."""
    upstream = _Upstream(_completion('{"items": ["a",],}'), _completion())
    text = await _provider(upstream, invalid_reply_retries=1).achat(
        _prompt(), response_format=_Reply
    )
    assert text == _VALID
    assert len(upstream.bodies) == 2


# ---------------------------------------------------------------------------
# Markdown code fence (#627)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "repaired"),
    [
        # ```json fence, single object.
        ('```json\n{"text": "ok", "items": []}\n```', '{"text": "ok", "items": []}'),
        # Bare ``` fence.
        ('```\n{"text": "ok", "items": []}\n```', '{"text": "ok", "items": []}'),
        # Fence with no trailing newline before the closing fence.
        ('```json\n{"text": "ok", "items": []}```', '{"text": "ok", "items": []}'),
        # Fence combined with a trailing comma inside: both repairs apply.
        ('```json\n{"text": "ok", "items": [],}\n```', '{"text": "ok", "items": []}'),
        # A fenced code block inside a string value is content, not an outer
        # fence: the reply already validates, so no repair runs.
        (
            '{"text": "```python\\nx = 1\\n```", "items": []}',
            '{"text": "```python\\nx = 1\\n```", "items": []}',
        ),
    ],
    ids=[
        "json-fence",
        "bare-fence",
        "no-trailing-newline",
        "fence-and-comma",
        "fence-in-string",
    ],
)
async def test_markdown_fence_is_stripped_without_a_resend(
    reply: str, repaired: str
) -> None:
    upstream = _Upstream(_completion(reply))
    text = await _provider(upstream, invalid_reply_retries=0).achat(
        _prompt(), response_format=_Items
    )
    assert text == repaired
    assert len(upstream.bodies) == 1


async def test_fence_repair_that_still_fails_validation_is_resent() -> None:
    """Stripping the fence does not excuse a missing field."""
    upstream = _Upstream(_completion('```json\n{"items": ["a"]}\n```'), _completion())
    text = await _provider(upstream, invalid_reply_retries=1).achat(
        _prompt(), response_format=_Reply
    )
    assert text == _VALID
    assert len(upstream.bodies) == 2


# ---------------------------------------------------------------------------
# Observer
# ---------------------------------------------------------------------------


async def test_observer_sees_successful_completion() -> None:
    observer = _RecordingObserver()
    upstream = _Upstream(
        _completion(
            usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        )
    )
    await _provider(upstream, observer=observer).achat(
        _prompt(), response_format=_Reply
    )
    assert observer.calls == [
        {
            "model": "served-model",
            "usage": TokenUsage(input_tokens=7, output_tokens=3),
            "finish_reason": "stop",
            "attempt": 1,
        }
    ]


async def test_observer_sees_every_attempt_of_a_retry() -> None:
    observer = _RecordingObserver()
    upstream = _Upstream(_completion("not json"), _completion())
    await _provider(upstream, observer=observer).achat(
        _prompt(), response_format=_Reply
    )
    assert [call["attempt"] for call in observer.calls] == [1, 2]
    assert observer.calls[0]["usage"] is None


async def test_observer_sees_a_refused_completion() -> None:
    observer = _RecordingObserver()
    upstream = _Upstream(_completion(_VALID, refusal="no"))
    with pytest.raises(LLMCallError):
        await _provider(upstream, observer=observer).achat(
            _prompt(), response_format=_Reply
        )
    assert [call["attempt"] for call in observer.calls] == [1]


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------


async def test_unset_temperature_is_not_sent() -> None:
    upstream = _Upstream(_completion())
    await _provider(upstream).achat(_prompt(), response_format=_Reply)
    assert "temperature" not in upstream.bodies[0]
    assert "max_tokens" not in upstream.bodies[0]


async def test_zero_temperature_is_sent() -> None:
    upstream = _Upstream(_completion())
    await _provider(upstream, temperature=0.7).achat(
        _prompt(), response_format=_Reply, temperature=0.0
    )
    assert upstream.bodies[0]["temperature"] == 0.0


async def test_call_extra_overrides_configured_extra() -> None:
    configured = {"extra_body": {"a": 1}, "top_p": 0.5}
    upstream = _Upstream(_completion())
    await _provider(upstream, extra=configured).achat(
        _prompt(), response_format=_Reply, extra_body={"a": 2}
    )
    body = upstream.bodies[0]
    assert body["a"] == 2  # the SDK merges extra_body into the JSON body
    assert body["top_p"] == 0.5


@pytest.mark.parametrize(
    ("mode", "expected_type"),
    [("json_schema", "json_schema"), ("json_object", "json_object")],
)
async def test_response_format_follows_mode(mode: str, expected_type: str) -> None:
    upstream = _Upstream(_completion())
    await _provider(upstream, response_format_mode=mode).achat(
        _prompt(), response_format=_Reply
    )
    assert upstream.bodies[0]["response_format"]["type"] == expected_type


async def test_prompt_only_sends_no_response_format() -> None:
    upstream = _Upstream(_completion())
    await _provider(upstream, response_format_mode="prompt_only").achat(
        _prompt(), response_format=_Reply
    )
    assert "response_format" not in upstream.bodies[0]


async def test_cancellation_propagates() -> None:
    in_flight = asyncio.Event()

    async def hang() -> httpx.Response:
        in_flight.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    upstream = _Upstream(hang)
    task = asyncio.create_task(
        _provider(upstream).achat(_prompt(), response_format=_Reply)
    )
    await in_flight.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_no_auth_omits_authorization_despite_ambient_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    upstream = _Upstream(_completion())
    await _provider(upstream, api_key="", auth="none").achat(
        _prompt(), response_format=_Reply
    )
    assert "authorization" not in upstream.headers[0]


async def test_legacy_auth_uses_configured_key_and_preserves_request_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    upstream = _Upstream(_completion())
    await _provider(
        upstream,
        api_key="configured-secret",
        extra={"extra_headers": {"X-Legacy": "legacy"}},
    ).achat(_prompt(), response_format=_Reply)
    assert upstream.headers[0]["authorization"] == "Bearer configured-secret"
    assert upstream.headers[0]["x-legacy"] == "legacy"


@pytest.mark.parametrize("auth", ["bearer", "none"])
async def test_provider_headers_are_sent(auth: str) -> None:
    upstream = _Upstream(_completion())
    await _provider(
        upstream, auth=auth, headers={"X-Provider": "provider-secret"}
    ).achat(_prompt(), response_format=_Reply)
    assert upstream.headers[0]["x-provider"] == "provider-secret"
    if auth == "bearer":
        assert upstream.headers[0]["authorization"] == "Bearer k"
    else:
        assert "authorization" not in upstream.headers[0]


async def test_no_auth_cannot_be_overridden_by_request_headers() -> None:
    upstream = _Upstream(_completion(), _completion())
    provider = _provider(
        upstream,
        auth="none",
        extra={"extra_headers": {"authorization": "configured-secret"}},
    )
    await provider.achat(_prompt(), response_format=_Reply)
    await provider.achat(
        _prompt(),
        response_format=_Reply,
        extra_headers={"AUTHORIZATION": "call-secret", "X-Request": "kept"},
    )
    assert all("authorization" not in headers for headers in upstream.headers)
    assert upstream.headers[1]["x-request"] == "kept"


@pytest.mark.parametrize("header", ["Authorization", "authorization", "AUTHORIZATION"])
def test_provider_headers_reject_reserved_authorization(header: str) -> None:
    with pytest.raises(ValueError, match="Authorization") as info:
        OpenAIProvider(model="m", api_key="k", headers={header: "secret-value"})
    assert "secret-value" not in str(info.value)


async def test_no_auth_omits_ambient_custom_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "authorization: ambient-secret\nX-Ambient: kept"
    )
    upstream = _Upstream(_completion())
    await _provider(upstream, auth="none").achat(_prompt(), response_format=_Reply)
    assert "authorization" not in upstream.headers[0]


@pytest.mark.parametrize("include_chain", [False, True], ids=["message", "traceback"])
async def test_echoed_credentials_are_redacted(include_chain: bool) -> None:
    upstream = _Upstream(
        httpx.Response(
            400, json={"error": {"message": "invalid configured-secret header-secret"}}
        )
    )
    with pytest.raises(LLMCallError) as info:
        await _provider(
            upstream,
            api_key="configured-secret",
            headers={"X-Provider": "header-secret"},
        ).achat(_prompt(), response_format=_Reply)
    text = (
        "".join(traceback.format_exception(info.value))
        if include_chain
        else str(info.value)
    )
    assert "configured-secret" not in text
    assert "header-secret" not in text
    assert "invalid" in text
    assert "400" in text
    assert info.value.reason == "transport"


async def test_ordinary_transport_error_keeps_diagnostic_detail_and_cause() -> None:
    upstream = _Upstream(
        httpx.Response(400, json={"error": {"message": "unsupported model"}})
    )
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream, api_key="configured-secret").achat(
            _prompt(), response_format=_Reply
        )
    assert "unsupported model" in str(info.value)
    assert "400" in str(info.value)
    assert info.value.reason == "transport"
    assert info.value.__cause__ is not None


@pytest.mark.parametrize("auth", ["bearer", "none"])
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {
            "X-Provider": "chosen",
            "OpenAI-Organization": "chosen-org",
            "OpenAI-Project": "chosen-project",
        },
    ],
)
async def test_named_provider_isolates_ambient_headers(
    monkeypatch: pytest.MonkeyPatch, auth: str, headers: dict[str, str]
) -> None:
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "authorization: Bearer ambient\nX-Ambient: ambient\nx-provider: ambient",
    )
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    upstream = _Upstream(_completion())
    await _provider(upstream, api_key="chosen-key", auth=auth, headers=headers).achat(
        _prompt(),
        response_format=_Reply,
        extra_headers={
            "AUTHORIZATION": "Bearer request",
            "X-PROVIDER": "request",
            "OPENAI-ORGANIZATION": "request-org",
            "OPENAI-PROJECT": "request-project",
        }
        if headers
        else {"AUTHORIZATION": "Bearer request"},
    )
    sent = upstream.headers[0]
    assert sent.get_list("authorization") == (
        ["Bearer chosen-key"] if auth == "bearer" else []
    )
    assert "x-ambient" not in sent
    if headers:
        assert sent.get_list("x-provider") == ["chosen"]
        assert sent.get_list("openai-organization") == ["chosen-org"]
        assert sent.get_list("openai-project") == ["chosen-project"]
    else:
        assert "x-provider" not in sent
        assert "openai-organization" not in sent
        assert "openai-project" not in sent


async def test_inline_provider_retains_ambient_sdk_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "Authorization: Bearer ambient\nX-Ambient: kept"
    )
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    upstream = _Upstream(_completion(), _completion())
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(upstream.handle)
    ) as http_client:
        sdk = openai.AsyncOpenAI(
            api_key="k", base_url="http://test.local/v1", http_client=http_client
        )
        await sdk.chat.completions.create(
            model="configured-model", messages=[{"role": "user", "content": "hi"}]
        )
        await _provider(upstream, http_client=http_client).achat(
            _prompt(), response_format=_Reply
        )
    native, inline = upstream.headers
    for name in ("authorization", "x-ambient", "openai-organization", "openai-project"):
        assert inline.get_list(name) == native.get_list(name)


async def test_named_providers_do_not_share_custom_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Ambient: ambient")
    upstream = _Upstream(_completion(), _completion())
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(upstream.handle)
    ) as client:
        first = _provider(
            upstream,
            api_key="first-key",
            headers={"X-Provider": "first"},
            http_client=client,
        )
        second = _provider(
            upstream,
            api_key="second-key",
            headers={},
            http_client=client,
        )
        await first.achat(_prompt(), response_format=_Reply)
        await second.achat(_prompt(), response_format=_Reply)
    assert upstream.headers[0].get_list("authorization") == ["Bearer first-key"]
    assert upstream.headers[0]["x-provider"] == "first"
    assert upstream.headers[1].get_list("authorization") == ["Bearer second-key"]
    assert "x-provider" not in upstream.headers[1]
    assert all("x-ambient" not in headers for headers in upstream.headers)


@pytest.mark.parametrize("max_tokens_code", ["unsupported_parameter", None])
@pytest.mark.parametrize(
    ("temperature_code", "message"),
    [
        ("unsupported_value", "Only the default (1) value is supported."),
        (
            "unsupported_parameter",
            "Unsupported parameter: 'temperature' is not supported with this model.",
        ),
        (
            None,
            "Unsupported parameter: 'temperature' is not supported with this model.",
        ),
        (None, "Only the default (1) value is supported."),
    ],
)
async def test_reasoning_model_rejects_both_generation_options(
    max_tokens_code: str | None, temperature_code: str | None, message: str
) -> None:
    upstream = _Upstream(
        httpx.Response(
            400,
            json={
                "error": {
                    "param": "max_tokens",
                    "code": max_tokens_code,
                    "message": "Use 'max_completion_tokens' instead.",
                }
            },
        ),
        httpx.Response(
            400,
            json={
                "error": {
                    "param": "temperature",
                    "code": temperature_code,
                    "message": message,
                }
            },
        ),
        _completion(),
    )
    await _provider(upstream, max_tokens=64).achat(
        _prompt(), response_format=_Reply, temperature=0.0
    )
    first, second, third = upstream.bodies
    assert first.pop("max_tokens") == 64
    assert second == {**first, "max_completion_tokens": 64}
    assert second.pop("temperature") == 0.0
    assert third == second


async def test_out_of_range_temperature_still_fails() -> None:
    upstream = _Upstream(
        httpx.Response(
            400,
            json={
                "error": {
                    "param": "temperature",
                    "code": "unsupported_value",
                    "message": "Expected a value between 0 and 2.",
                }
            },
        )
    )
    with pytest.raises(LLMCallError) as info:
        await _provider(upstream).achat(
            _prompt(), response_format=_Reply, temperature=3
        )
    assert info.value.reason == "transport"
    assert len(upstream.bodies) == 1
