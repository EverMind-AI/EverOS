"""Safe display copies and credential masking for diagnostic boundaries.

Never use these copies for configuration, requests or decisions. Header values
are private regardless of their names; URL paths and non-secret query values
remain useful for diagnosis.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, unquote_plus, urlsplit, urlunsplit

from pydantic import SecretStr, ValidationError

_SECRET_SEGMENTS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "auth",
        "authorization",
        "credential",
        "credentials",
        "signature",
        "sig",
        "cookie",
        "session",
        "bearer",
        "private",
    }
)
_SECRET_SUBSTRINGS = (
    "secret",
    "password",
    "credential",
    "apikey",
    "authorization",
    "cookie",
)
_HEADER_KEYS = frozenset({"headers", "extra_headers", "default_headers"})


def is_secret_key(key: object) -> bool:
    """Whether a configuration or query key looks credential-bearing."""
    name = str(key)
    # Split both lowerCamelCase and acronym boundaries such as APIKey.
    segmented = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    segmented = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", segmented)
    return bool(
        _SECRET_SEGMENTS.intersection(re.split(r"[^a-z0-9]+", segmented.lower()))
    ) or any(part in name.lower() for part in _SECRET_SUBSTRINGS)


def is_header_key(key: object) -> bool:
    """Whether a mapping contains headers whose values must all be private."""
    return str(key).lower() in _HEADER_KEYS


def redact_url(url: str) -> str:
    """Drop URL userinfo and mask secret query values; leave non-URLs alone."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if not parts.scheme or not parts.netloc:
        return url
    query = "&".join(
        f"{name}=***" if is_secret_key(unquote_plus(name)) else item
        for item in parts.query.split("&")
        for name in [item.partition("=")[0]]
    )
    netloc = parts.netloc.rsplit("@", 1)[-1]
    if netloc == parts.netloc and query == parts.query:
        return url
    return urlunsplit(parts._replace(netloc=netloc, query=query))


def redact_value(value: Any, key: object = None) -> Any:
    """Return a recursive display copy, masking secret keys and HTTP(S) URLs."""
    return _redact_value(value, key, headers=False)


def _redact_value(value: Any, key: object, *, headers: bool) -> Any:
    if isinstance(value, SecretStr):
        return "***"
    headers = headers or is_header_key(key)
    if isinstance(value, Mapping):
        return {k: _redact_value(v, k, headers=headers) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, key, headers=headers) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, key, headers=headers) for item in value)
    if isinstance(value, str):
        if (
            headers
            or is_secret_key(key)
            or value.lower().startswith(("bearer ", "basic "))
        ):
            return "***"
        try:
            scheme = urlsplit(value).scheme
        except ValueError:
            return value
        if scheme in ("http", "https"):
            return redact_url(value)
    return deepcopy(value)


_SHORT_SECRET = 6
"""Below this length a credential is masked only as a whole token."""


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """Mask raw and encoded credentials, longest first.

    Every collected value is a credential by where it was configured, so none
    is skipped for being short. A short one is masked only where it stands as
    a whole token, so masking ``abc1`` does not rewrite ``xabc12``.
    """
    values = {s for s in secrets if s}
    values |= {base64.b64encode(s.encode()).decode() for s in values}
    values |= {quote(s, safe="") for s in values}
    for secret in sorted(values, key=len, reverse=True):
        if len(secret) >= _SHORT_SECRET:
            text = text.replace(secret, "***")
        else:
            text = re.sub(
                rf"(?<![A-Za-z0-9]){re.escape(secret)}(?![A-Za-z0-9])", "***", text
            )
    return text


def collect_secrets(value: Any, key: object = None) -> list[str]:
    """Collect configured credentials for masking unstructured error text.

    Uses the display rules, also retaining encoded and decoded URL credentials
    because SDKs can render either spelling. The input remains untouched.
    """
    if isinstance(value, SecretStr):
        return [value.get_secret_value()]
    if isinstance(value, Mapping):
        private = is_secret_key(key) or is_header_key(key)
        return [
            secret
            for k, v in value.items()
            for secret in collect_secrets(v, "secret" if private else k)
        ]
    if isinstance(value, (list, tuple)):
        return [secret for item in value for secret in collect_secrets(item, key)]
    if not isinstance(value, str):
        return []
    secrets = [value] if is_secret_key(key) or is_header_key(key) else []
    if value.lower().startswith(("bearer ", "basic ")):
        secrets.extend([value, value.split(" ", 1)[1]])
    try:
        parts = urlsplit(value)
    except ValueError:
        return secrets
    if not parts.scheme or not parts.netloc:
        return secrets
    if "@" in parts.netloc:
        userinfo = parts.netloc.rsplit("@", 1)[0]
        secrets.extend([userinfo, parts.username or "", parts.password or ""])
        secrets.extend(unquote(item) for item in tuple(secrets))
        # HTTP clients turn URL userinfo into a reusable Basic auth credential.
        credentials = f"{unquote(parts.username or '')}:{unquote(parts.password or '')}"
        token = base64.b64encode(credentials.encode()).decode()
        secrets.extend([token, f"Basic {token}"])
    for name, item in parse_qsl(parts.query, keep_blank_values=True):
        if is_secret_key(name):
            secrets.append(item)
    # Keep the raw query spelling as well as the decoded value.
    for item in parts.query.split("&"):
        name, _, raw = item.partition("=")
        if is_secret_key(unquote_plus(name)):
            secrets.append(raw)
    return secrets


def safe_exception_cause(
    exc: Exception, secrets: Iterable[str], *, text: str = ""
) -> Exception | None:
    """Retain useful exception causes only when the displayed chain is safe."""
    secrets = tuple(secrets)
    if mask_secrets(text, secrets) != text:
        return None
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if any(
            mask_secrets(text, secrets) != text
            for text in (str(current), repr(current))
        ):
            return None
        if isinstance(current, ValidationError):
            # Pydantic truncates input_value in str/repr before we can mask it.
            # Inspect the full input to avoid keeping a partially exposed cause.
            inputs = repr(current.errors(include_url=False))
            if mask_secrets(inputs, secrets) != inputs:
                return None
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return exc


def masked_exception_message(exc: Exception, secrets: Iterable[str]) -> str:
    """Keep error type, HTTP status and request ID when suppressing an SDK cause."""
    details = [type(exc).__name__]
    for name in ("status_code", "request_id"):
        value = getattr(exc, name, None)
        if value is not None:
            details.append(f"{name}={value}")
    return mask_secrets(f"{', '.join(details)}: {exc}", secrets)
