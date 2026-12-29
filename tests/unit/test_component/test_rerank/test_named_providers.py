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
