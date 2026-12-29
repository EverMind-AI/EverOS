"""Configuration diagnostics hide credentials without changing stored values."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from everos.component.llm.factory import LLMClientConfig
from everos.config.settings import (
    DeciderSettings,
    LLMClientSettings,
    LLMSettings,
    LLMTaskSettings,
    ObservabilitySettings,
    Settings,
)

SECRET = "synthetic-credential-123456"


@pytest.mark.parametrize(
    "model", [LLMClientSettings, LLMTaskSettings, LLMSettings, DeciderSettings]
)
def test_settings_repr_hides_extra(model: type) -> None:
    value = model(api_key=SECRET, extra={"extra_headers": {"X-Custom": SECRET}})
    assert SECRET not in repr(value)
    assert value.api_key.get_secret_value() == SECRET
    assert value.extra["extra_headers"]["X-Custom"] == SECRET


def test_client_config_repr_hides_unwrapped_credentials() -> None:
    value = LLMClientConfig(
        model="model",
        api_key=SECRET,
        base_url="https://example.invalid",
        extra={"credential": SECRET},
    )
    assert SECRET not in repr(value)
    assert value.api_key == SECRET
    assert value.extra["credential"] == SECRET


def test_observability_repr_hides_headers() -> None:
    value = ObservabilitySettings(headers={"X-Custom": SECRET})
    assert SECRET not in repr(value)
    assert value.headers["X-Custom"] == SECRET


@pytest.mark.parametrize(
    "section,field",
    [
        ("llm", "api_key"),
        ("decider", "api_key"),
        ("embedding", "api_key"),
        ("rerank", "api_key"),
        ("milvus", "token"),
        ("observability", "langfuse_secret_key"),
    ],
)
def test_top_level_credential_validation_does_not_echo_input(
    section: str, field: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        Settings(**{section: {field: {"value": SECRET}}})
    assert field in str(caught.value)
    assert SECRET not in str(caught.value)
    assert SECRET not in repr(caught.value)


@pytest.mark.parametrize(
    "section,field",
    [
        ("api", "allowed_hosts"),
        ("api", "cors_origins"),
        ("multimodal", "uri_allow_hosts"),
        ("memory", "timezone"),
    ],
)
def test_rejected_urls_are_redacted(section: str, field: str) -> None:
    url = f"https://user:{SECRET}@example.invalid/path?%74oken={SECRET}"
    value = url if field == "timezone" else [url]
    with pytest.raises(ValidationError) as caught:
        Settings(**{section: {field: value}})
    assert field in str(caught.value)
    assert SECRET not in str(caught.value)
