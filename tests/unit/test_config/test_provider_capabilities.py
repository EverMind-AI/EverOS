"""Provider capabilities constrain route selection before any network request."""

from __future__ import annotations

from pathlib import Path

import pytest

from everos.component.embedding import resolve_embedding_settings
from everos.component.llm import LLMNotConfiguredError, resolve_llm_task
from everos.config import LLMTask, Settings


def test_single_url_capabilities_apply_even_with_inline_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "everos.toml").write_text(
        """
[providers.lab]
base_url = "https://lab.test/private"
capabilities = ["chat", "embedding"]

[llm.search]
provider_ref = "lab"
base_url = "https://override.test"

[embedding]
provider_ref = "lab"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__API_KEY", "lab-secret")
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__CAPABILITIES", '["embedding"]')
    settings = Settings(_everos_root=tmp_path)
    assert resolve_embedding_settings(settings).base_url == "https://lab.test/private"
    with pytest.raises(LLMNotConfiguredError, match=r"llm.search.*chat.*providers.lab"):
        resolve_llm_task(settings, LLMTask.SEARCH)


def test_capabilities_disambiguate_urls_and_constrain_explicit_choices() -> None:
    providers = {
        "gateway": {
            "api_key": "test-key",
            "endpoints": {
                "text": {
                    "base_url": "https://chat.test",
                    "capabilities": ["chat", "vision", "audio"],
                },
                "vectors": {
                    "base_url": "https://embed.test",
                    "capabilities": ["embedding"],
                },
            },
        }
    }
    settings = Settings(
        providers=providers,
        llm={"provider_ref": "gateway"},
        embedding={"provider_ref": "gateway"},
    )
    chat = resolve_llm_task(settings, LLMTask.SEARCH)
    assert chat.settings.base_url == "https://chat.test"
    assert resolve_embedding_settings(settings).base_url == "https://embed.test"
    invalid = Settings(
        providers=providers,
        embedding={"provider_ref": "gateway", "endpoint": "text"},
    )
    with pytest.raises(
        ValueError, match=r"embedding.*providers.gateway.endpoints.text"
    ):
        resolve_embedding_settings(invalid)


@pytest.mark.parametrize(
    "declaration",
    [
        {"base_url": "https://lab.test", "capabilities": ["rerank"]},
        {"base_url": "https://lab.test", "capabilities": ["unknown"]},
        {"base_url": "https://lab.test", "capabilities": []},
        {
            "endpoints": {
                "rank": {
                    "base_url": "https://lab.test",
                    "api_type": "vllm_rerank",
                    "capabilities": ["chat", "rerank"],
                },
            },
        },
        {
            "endpoints": {"text": {"base_url": "https://lab.test"}},
            "capabilities": ["rerank"],
        },
    ],
)
def test_invalid_capabilities_fail_without_exposing_secrets(
    declaration: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="capabilities") as exc:
        Settings(providers={"lab": {**declaration, "api_key": "private-key"}})
    assert "private-key" not in str(exc.value)


@pytest.mark.parametrize(
    "custom",
    [
        {"base_url": "https://private.test"},
        {"endpoints": {"primary": {"base_url": "https://private.test"}}},
        {"capabilities": ["embedding"]},
    ],
)
def test_preset_never_shadows_a_custom_route(custom: dict[str, object]) -> None:
    settings = Settings(
        providers={"deepinfra": {"base_url": "https://private.test", "api_key": "k"}},
        embedding={"provider_ref": "deepinfra"},
    )
    assert resolve_embedding_settings(settings).base_url == "https://private.test"
    with pytest.raises(ValueError, match="preset"):
        Settings(providers={"deepinfra": {"preset": "deepinfra", **custom}})
