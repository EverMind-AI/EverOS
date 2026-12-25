"""A named rerank route takes its wire format from the selected provider."""

from __future__ import annotations

from pathlib import Path

import pytest

from everos.component.rerank import resolve_rerank_settings
from everos.config import Settings


def test_named_rerank_infers_format_instead_of_shipped_default(tmp_path: Path) -> None:
    (tmp_path / "everos.toml").write_text(
        """
[providers.local.endpoints.rank]
api_type = "vllm_rerank"
base_url = "http://localhost:8000/v1"
auth = "none"

[rerank]
provider_ref = "local"
""",
        encoding="utf-8",
    )
    resolved = resolve_rerank_settings(Settings(_everos_root=tmp_path))
    assert resolved.provider == "vllm"
    assert resolved.api_type == "vllm_rerank"
    assert resolved.sources["provider"] == "providers.local.endpoints.rank"
    assert resolved.max_concurrent == 5


def test_explicit_format_conflict_names_both_protocols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_RERANK__PROVIDER", "deepinfra")
    settings = Settings(
        providers={
            "local": {
                "endpoints": {
                    "rank": {
                        "api_type": "vllm_rerank",
                        "base_url": "https://local.test/private",
                    }
                }
            }
        },
        rerank={"provider_ref": "local"},
    )
    with pytest.raises(
        ValueError, match=r"requires deepinfra_rerank.*uses vllm_rerank"
    ):
        resolve_rerank_settings(settings)


def test_multiple_rerank_formats_preserve_legacy_routes_and_reject_ambiguity() -> None:
    endpoints = {
        name: {"base_url": f"https://{name}.test", "api_type": f"{name}_rerank"}
        for name in ("vllm", "dashscope")
    }

    def route(**selection: str) -> str:
        settings = Settings(
            providers={"lab": {"api_key": "test-key", "endpoints": endpoints}},
            rerank={"provider_ref": "lab", **selection},
        )
        return resolve_rerank_settings(settings).provider

    with pytest.raises(ValueError, match=r"found 2.*vllm, dashscope"):
        route()
    assert route(endpoint="dashscope") == "dashscope"
    assert route(provider="vllm") == "vllm"
    endpoints["primary"] = {
        "api_type": "deepinfra_rerank",
        "base_url": "https://primary.test",
    }
    assert route() == "deepinfra"


def test_scenarios_inherit_call_settings_and_isolate_provider_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_RERANK__AGENT_CASE__TIMEOUT_SECONDS", "7")
    settings = Settings(
        providers={
            "local": {
                "headers": {"X-Tenant": "private"},
                "endpoints": {
                    "rank": {
                        "api_type": "vllm_rerank",
                        "base_url": "https://local.test",
                        "auth": "none",
                    }
                },
            }
        },
        rerank={
            "model": "main",
            "api_key": "parent-key",
            "base_url": "https://parent.test",
            "agent_case": {"model": "cases"},
            "agent_skill": {"provider_ref": "local", "model": "skills"},
        },
    )
    for scenario in ("episode", "knowledge_topic"):
        assert resolve_rerank_settings(settings, scenario) == resolve_rerank_settings(
            settings
        )
    cases = resolve_rerank_settings(settings, "agent_case")
    assert (cases.model, cases.timeout_seconds, cases.base_url) == (
        "cases",
        7,
        "https://parent.test",
    )
    assert cases.api_key.get_secret_value() == "parent-key"
    assert cases.sources["timeout_seconds"] == "rerank.agent_case"
    skills = resolve_rerank_settings(settings, "agent_skill")
    assert (skills.provider, skills.auth, skills.api_key) == ("vllm", "none", None)
    assert skills.base_url == "https://local.test"
    assert skills.headers["x-tenant"].get_secret_value() == "private"
    assert skills.sources["base_url"] == "providers.local.endpoints.rank"


def test_switching_endpoint_drops_old_url_and_keeps_provider_key() -> None:
    settings = Settings(
        providers={
            "lab": {
                "api_key": "lab-key",
                "endpoints": {
                    name: {
                        "api_type": f"{name}_rerank",
                        "base_url": f"https://{name}.test",
                    }
                    for name in ("vllm", "dashscope")
                },
            }
        },
        rerank={
            "provider_ref": "lab",
            "endpoint": "vllm",
            "base_url": "https://parent.test",
            "episode": {"endpoint": "dashscope", "model": "gte-rerank-v2"},
            "agent_case": {"base_url": "   ", "api_key": "  "},
        },
    )
    route = resolve_rerank_settings(settings, "episode")
    assert route.provider == "dashscope"
    assert route.base_url == "https://dashscope.test"
    assert route.api_key.get_secret_value() == "lab-key"
    assert (
        resolve_rerank_settings(settings, "agent_case").base_url
        == "https://parent.test"
    )


def test_child_endpoint_must_match_inherited_explicit_format() -> None:
    settings = Settings(
        providers={
            "lab": {
                "api_key": "private",
                "endpoints": {
                    name: {
                        "api_type": f"{name}_rerank",
                        "base_url": f"https://{name}.test",
                    }
                    for name in ("vllm", "dashscope")
                },
            }
        },
        rerank={
            "provider_ref": "lab",
            "provider": "vllm",
            "episode": {"endpoint": "dashscope"},
            "agent_skill": {"provider": "dashscope", "model": "gte-rerank-v2"},
        },
    )
    with pytest.raises(
        ValueError, match=r"rerank.episode.*requires vllm_rerank.*dashscope_rerank"
    ):
        resolve_rerank_settings(settings, "episode")
    assert resolve_rerank_settings(settings, "agent_skill").provider == "dashscope"
