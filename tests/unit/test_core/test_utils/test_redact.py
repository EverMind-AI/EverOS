"""Redaction preserves useful display data and never mutates live values."""

from __future__ import annotations

from copy import deepcopy
from urllib.parse import parse_qsl, urlsplit

import pytest
from pydantic import SecretStr

from everos.core.utils.redact import (
    collect_secrets,
    mask_secrets,
    redact_url,
    redact_value,
)


@pytest.mark.parametrize(
    "url",
    ["plain text", "/local/path?token=secret", "https://[invalid", "http:relative"],
)
def test_non_urls_are_unchanged(url: str) -> None:
    assert redact_url(url) == url


def test_url_preserves_location_and_repeated_public_parameters() -> None:
    url = "https://user:password@[::1]:8443/v1/models?%74oken=one&token=two&q=a%20b&q=c&Signature=three#fragment"
    parts = urlsplit(redact_url(url))
    assert (parts.scheme, parts.netloc, parts.path, parts.fragment) == (
        "https",
        "[::1]:8443",
        "/v1/models",
        "fragment",
    )
    assert parse_qsl(parts.query) == [
        ("token", "***"),
        ("token", "***"),
        ("q", "a b"),
        ("q", "c"),
        ("Signature", "***"),
    ]
    assert "q=a%20b&q=c" in parts.query


@pytest.mark.parametrize("prefix", [" ", "\n", "\t"])
def test_http_urls_are_recognized_by_parsing(prefix: str) -> None:
    value = prefix + "https://user:secret-password@host/path?token=secret-query"
    assert redact_value(value) == "https://host/path?token=***"


@pytest.mark.parametrize(
    "key",
    [
        "X-API-Key",
        "access_TOKEN",
        "Secret",
        "PASSWORD",
        "passwd",
        "Authorization",
        "Credentials",
        "Signature",
        "x-sig",
        "Cookie",
        "Session",
    ],
)
def test_secret_key_substrings_are_case_insensitive(key: str) -> None:
    assert redact_value({key: "sensitive"}) == {key: "***"}


def test_display_rules_preserve_non_secret_data_and_mask_string_leaves() -> None:
    value = {
        "max_tokens": 42,
        "hard_token_limit": 1024,
        "session_lock_timeout_seconds": 3.0,
        "max_pending_per_session": 8,
        "foreign_keys": True,
        "author": "Ada",
        "design": "simple",
        "signal": "ready",
        "accessToken": "sensitive",
        "pwd": "sensitive",
        "privateKey": "sensitive",
        "mysecretvalue": "sensitive",
        "note": "bEaReR sensitive",
        "label": "BASIC sensitive",
        "session": {"name": "public", "token": "sensitive"},
        "passwords": ["sensitive", {"label": "public"}],
        "secret_value": SecretStr(""),
    }
    before = deepcopy(value)
    shown = redact_value(value)
    assert shown == {
        **{k: value[k] for k in list(value)[:8]},
        "accessToken": "***",
        "pwd": "***",
        "privateKey": "***",
        "mysecretvalue": "***",
        "note": "***",
        "label": "***",
        "session": {"name": "public", "token": "***"},
        "passwords": ["***", {"label": "public"}],
        "secret_value": "***",
    }
    shown["session"]["name"] = "changed"
    shown["passwords"][1]["label"] = "changed"
    assert value == before


@pytest.mark.parametrize("key", ["headers", "extra_headers", "DEFAULT_HEADERS"])
def test_all_header_values_are_private(key: str) -> None:
    assert redact_value({key: {"X-Custom": "sensitive", "nested": ["private"]}}) == {
        key: {"X-Custom": "***", "nested": ["***"]}
    }


def test_nested_containers_and_secretstr_produce_an_independent_display_copy() -> None:
    value = {
        "items": [{"password": "secret", "label": "public"}],
        "pair": (
            SecretStr("private"),
            {"url": "https://u:p@host/path?token=secret&n=2"},
        ),
        "count": 4,
        "enabled": True,
    }
    original = deepcopy(value)
    shown = redact_value(value)
    assert shown == {
        "items": [{"password": "***", "label": "public"}],
        "pair": ("***", {"url": "https://host/path?token=***&n=2"}),
        "count": 4,
        "enabled": True,
    }
    shown["items"][0]["label"] = "changed"
    assert value == original


def test_mask_secrets_replaces_longest_first_and_masks_short_whole_tokens() -> None:
    assert (
        mask_secrets(
            "abcdefghi abcdef abcde abcdefghi",
            ["", "abcde", "abcdef", "abcdefghi", "abcdef"],
        )
        == "*** *** *** ***"
    )


def test_short_secrets_are_masked_only_as_whole_tokens() -> None:
    text = "X-Custom: 'abcde', xabcdey, abcde1, (abcde)"
    assert mask_secrets(text, ["abcde"]) == "X-Custom: '***', xabcdey, abcde1, (***)"


def test_collect_secrets_covers_headers_and_encoded_url_credentials() -> None:
    config = {
        "api_key": SecretStr("secret-key"),
        "extra_headers": {"X-Custom": "secret-header"},
        "base_url": "https://username:pass%2Fword@host/v1?%74oken=query%2Fsecret",
    }
    secrets = collect_secrets(config)
    assert (
        mask_secrets(
            "secret-key secret-header username pass/word pass%2Fword "
            "query/secret query%2Fsecret",
            secrets,
        )
        == "*** *** *** *** *** *** ***"
    )


def test_nested_extra_collects_raw_encoded_and_basic_auth_credentials() -> None:
    import base64
    from urllib.parse import quote

    data = {
        "api_key": "long-api-key/+%",
        "extra": {
            "extra_headers": {"X-Route": "header-secret/+%"},
            "extra_query": {"accessToken": "query-secret/+%"},
            "extra_body": {"nested": [{"pwd": "body-secret/+%"}]},
        },
        "base_url": "https://long-user:pass%2Fword@host/v1",
    }
    secrets = collect_secrets(data)
    basic = base64.b64encode(b"long-user:pass/word").decode()
    values = [
        "long-api-key/+%",
        "header-secret/+%",
        "query-secret/+%",
        "body-secret/+%",
        "long-user:pass%2Fword",
        "long-user:pass/word",
        basic,
    ]
    for value in values:
        assert mask_secrets(value, secrets) == "***"
        assert mask_secrets(quote(value, safe=""), secrets) == "***"
    assert data["extra"]["extra_body"]["nested"][0]["pwd"] == "body-secret/+%"
