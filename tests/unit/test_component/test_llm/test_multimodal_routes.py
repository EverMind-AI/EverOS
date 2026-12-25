"""Multimodal routes inherit request settings and isolate named connections."""

from __future__ import annotations

from pathlib import Path

import pytest

from everos.component.llm import (
    llm_client_config,
    resolve_multimodal_config,
    resolve_multimodal_tasks,
)
from everos.config import Settings
from everos.core.errors import LLMNotConfiguredError
from everos.service import build_providers


def test_named_multimodal_uses_provider_instead_of_packaged_url() -> None:
    settings = Settings(
        providers={
            "media": {
                "api_key": "media-key",
                "base_url": "https://media.test/v1",
                "headers": {"x-tenant": "media-tenant"},
            }
        },
        multimodal={"provider_ref": "media", "timeout_seconds": 91},
    )
    config = resolve_multimodal_config(settings)
    assert config.api_key == "media-key"
    assert config.base_url == "https://media.test/v1"
    assert config.headers == {"x-tenant": "media-tenant"}
    assert config.timeout == 91


def test_scenario_switches_provider_and_inherits_request_settings() -> None:
    settings = Settings(
        providers={
            "main": {"api_key": "root-key", "base_url": "https://main.test"},
            "audio": {
                "endpoints": {
                    "sound": {
                        "base_url": "http://audio.test",
                        "capabilities": ["audio"],
                        "auth": "none",
                    }
                }
            },
        },
        multimodal={
            "provider_ref": "main",
            "api_key": "override-key",
            "model": "general",
            "temperature": 0.25,
            "extra": {"seed": 2},
            "vision": {"max_tokens": 200, "knowledge_pdf": {"timeout_seconds": 93}},
            "audio": {"provider_ref": "audio", "model": "sound", "add": {"extra": {}}},
        },
    )
    routes = resolve_multimodal_tasks(settings)
    pdf = llm_client_config(routes["vision.knowledge_pdf"])
    assert (pdf.api_key, pdf.max_tokens, pdf.temperature, pdf.timeout) == (
        "override-key",
        200,
        0.25,
        93,
    )
    assert routes["vision.add_pdf"].settings.timeout_seconds == 60
    audio = llm_client_config(routes["audio.add"])
    assert (audio.api_key, audio.auth, audio.base_url, audio.model, audio.extra) == (
        "",
        "none",
        "http://audio.test",
        "sound",
        {},
    )
    assert routes["audio.knowledge"].settings.extra == {"seed": 2}
    assert routes["audio.add"].sources["base_url"] == "providers.audio.endpoints.sound"


def test_restating_implicit_endpoint_preserves_the_explicit_parent_url() -> None:
    settings = Settings(
        providers={
            "gateway": {
                "api_key": "gateway-key",
                "endpoints": {"read": {"base_url": "https://default.test"}},
            }
        },
        multimodal={
            "provider_ref": "gateway",
            "base_url": "https://override.test",
            "vision": {"knowledge_pdf": {"endpoint": "read"}},
        },
    )
    route = resolve_multimodal_tasks(settings)["vision.knowledge_pdf"]
    assert route.settings.base_url == "https://override.test"
    assert route.sources["base_url"] == "multimodal"


def test_switching_endpoint_keeps_key_but_replaces_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_MULTIMODAL__VISION__ADD_PDF__ENDPOINT", "reader")
    settings = Settings(
        providers={
            "gateway": {
                "endpoints": {
                    "shared": {"base_url": "https://shared.test"},
                    "reader": {
                        "base_url": "https://pdf.test",
                        "capabilities": ["vision"],
                    },
                }
            }
        },
        multimodal={
            "provider_ref": "gateway",
            "endpoint": "shared",
            "api_key": "override-key",
            "base_url": "https://override.test",
        },
    )
    routes = resolve_multimodal_tasks(settings)
    pdf = llm_client_config(routes["vision.add_pdf"])
    assert (pdf.api_key, pdf.base_url) == ("override-key", "https://pdf.test")
    assert routes["vision.knowledge_pdf"].settings.base_url == "https://override.test"


@pytest.mark.parametrize(
    ("provider", "reason"),
    [
        (
            {
                "api_key": "hidden",
                "base_url": "https://voice.test",
                "capabilities": ["vision"],
            },
            "requires audio",
        ),
        ({"base_url": "https://voice.test"}, "api_key"),
        (
            {
                "api_key": "hidden",
                "endpoints": {
                    "one": {"base_url": "https://one.test"},
                    "two": {"base_url": "https://two.test"},
                },
            },
            "found 2",
        ),
        (
            {
                "api_key": "hidden",
                "endpoints": {
                    "sdk": {"base_url": "https://sdk.test", "api_type": "litellm"}
                },
            },
            "openai",
        ),
    ],
)
def test_invalid_named_route_stops_assembly(provider: dict, reason: str) -> None:
    settings = Settings(
        llm={"api_key": "text"},
        providers={"voice": provider},
        multimodal={"audio": {"add": {"provider_ref": "voice"}}},
    )
    with pytest.raises(LLMNotConfiguredError, match=reason) as error:
        build_providers(settings)
    assert "multimodal.audio.add" in str(error.value)
    assert "hidden" not in str(error.value)


def test_documented_configuration_matches_inline_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    guide = (Path(__file__).resolve().parents[4] / "docs/configuration.md").read_text(
        encoding="utf-8"
    )
    example = (
        guide.split("### `[multimodal]`", 1)[1]
        .split("```toml", 1)[1]
        .split("```", 1)[0]
    )
    (tmp_path / "everos.toml").write_text(example, encoding="utf-8")
    monkeypatch.setenv("EVEROS_PROVIDERS__MEDIA__API_KEY", "media-key")
    named = resolve_multimodal_tasks(Settings(_everos_root=tmp_path))
    monkeypatch.delenv("EVEROS_PROVIDERS__MEDIA__API_KEY")
    inline = resolve_multimodal_tasks(
        Settings(
            _everos_root=tmp_path / "inline",
            multimodal={
                "api_key": "media-key",
                "base_url": "https://vision.example/v1",
                "model": "visual-reader",
                "vision": {
                    "knowledge_pdf": {"model": "long-reader", "timeout_seconds": 120}
                },
                "audio": {
                    "base_url": "https://audio.example/v1",
                    "model": "transcriber",
                    "add": {"max_tokens": 512},
                },
            },
        )
    )
    for task, route in named.items():
        assert route.settings == inline[task].settings
        assert route.auth == "bearer"
        assert route.headers == {}


def test_unknown_scenario_field_identifies_media_section_without_its_value() -> None:
    with pytest.raises(ValueError) as caught:
        Settings(multimodal={"vision": {"add_pdf": {"api_kye": "private-test"}}})
    message = str(caught.value)
    assert "multimodal.vision.add_pdf" in message
    assert "api_kye" in message
    assert "private-test" not in message
    assert "[llm.<task>]" not in message


def test_existing_flat_section_still_ignores_unrelated_fields() -> None:
    settings = Settings(multimodal={"old_setting": "unused", "api_key": "legacy"})
    assert resolve_multimodal_config(settings).api_key == "legacy"


@pytest.mark.parametrize(
    "path", [(), ("vision",), ("vision", "knowledge_pdf"), ("audio", "add")]
)
@pytest.mark.parametrize("nested", [False, True])
def test_multimodal_model_cannot_be_overridden_by_extra(
    path: tuple[str, ...], nested: bool
) -> None:
    extra = {"model": "hidden-model"}
    section = {"extra": {"extra_body": extra} if nested else extra}
    for key in reversed(path):
        section = {key: section}
    with pytest.raises(ValueError, match=r"scenario.*model") as error:
        Settings(multimodal=section)
    assert ".".join(("multimodal", *path, "extra")) in str(error.value)
    assert "hidden-model" not in str(error.value)
