"""``everos config show`` prints what every LLM task resolves to.

The ``[llm.<task>]`` sections are not dumped as raw nested values: each task
shows its model, endpoint host and every field grouped by the section it came
from -- the view the server logs at startup -- with the key masked.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from everos.entrypoints.cli.main import app


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in list(os.environ):
        if key.startswith("EVEROS_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)


def _show(tmp_path: Path, toml: str) -> str:
    root = tmp_path / "root"
    root.mkdir()
    (root / "everos.toml").write_text(toml, encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "show", "--root", str(root)])
    assert result.exit_code == 0, result.output
    return result.output


def test_each_task_shows_its_model_and_where_each_field_came_from(
    tmp_path: Path,
) -> None:
    output = _show(
        tmp_path,
        '[llm]\napi_key = "sk-test-0123456789"\n'
        '[llm.boundary]\nmodel = "openai/gpt-4.1-nano"\n'
        '[llm.profile]\nbase_url = "http://localhost:8000/v1"\n',
    )
    tasks = output[output.index("[llm tasks]") :]

    assert "boundary: model = openai/gpt-4.1-nano, host = openrouter.ai" in tasks
    assert "llm.boundary: model=openai/gpt-4.1-nano" in tasks
    assert "profile: model = openai/gpt-4.1-mini, host = localhost" in tasks
    assert "decider: model = openai/gpt-4.1-mini" in tasks
    assert "timeout_seconds=60.0" in tasks, "the decider's own default is shown"


def test_the_key_is_masked_everywhere(tmp_path: Path) -> None:
    output = _show(tmp_path, '[llm]\napi_key = "sk-test-0123456789"\n')
    assert "sk-test-0123456789" not in output
    assert "api_key = ***\n" in output
    assert "api_key=***" in output
    assert "****" not in output


def test_config_show_describes_litellm_without_importing_the_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)
    output = _show(
        tmp_path,
        """
[providers.partner]
api_key = "partner-test-secret"
[providers.partner.endpoints.gateway]
api_type = "litellm"
base_url = "https://partner.test/private-path"
[llm.search]
provider_ref = "partner"
model = "anthropic/claude-test"
[embedding]
provider_ref = "partner"
model = "cohere/embed-test"
""",
    )
    assert (
        "search: model = anthropic/claude-test, "
        "host = partner.test, api_type = litellm" in output
    )
    assert "[embedding resolution]\n  api_type = litellm" in output
    assert "partner-test-secret" not in output
    assert "private-path" not in output


def test_named_connection_shows_each_field_source_without_credentials(
    tmp_path: Path,
) -> None:
    output = _show(
        tmp_path,
        '[providers.lab]\napi_key = "test-provider-secret"\n'
        'headers = { X-Tenant = "test-header-secret" }\n'
        '[providers.lab.endpoints.chat]\napi_type = "openai"\n'
        'base_url = "https://lab.test/private-route?token=private-query"\n'
        '[llm]\nprovider_ref = "lab"\n'
        '[llm.search]\napi_key = "test-task-secret"\n',
    )
    assert "host = lab.test" in output
    assert "providers.lab.endpoints.chat: base_url=" in output
    assert "providers.lab: api_key=" in output and "llm.search: api_key=" in output
    for sensitive in (
        "test-provider-secret",
        "test-task-secret",
        "test-header-secret",
        "private-route",
        "private-query",
    ):
        assert sensitive not in output


def test_the_llm_section_does_not_dump_the_task_sections(tmp_path: Path) -> None:
    output = _show(tmp_path, '[llm.boundary]\nmodel = "nano"\n')
    llm = output[output.index("[llm]") : output.index("[multimodal]")]
    assert "boundary" not in llm


def test_named_embedding_displays_effective_connection_without_secrets(
    tmp_path: Path,
) -> None:
    output = _show(
        tmp_path,
        '[providers.embed]\napi_key = "embedding-provider-secret"\n'
        'headers = { X-Tenant = "embedding-header-secret" }\n'
        '[providers.embed.endpoints.vectors]\napi_type = "openai"\n'
        'base_url = "https://user:password@vectors.test/private-path?token=secret-query"\n'
        '[embedding]\nprovider_ref = "embed"\nmodel = "embedding-model"\ndim = 256\n',
    )
    embedding = output[output.index("[embedding]") : output.index("[rerank]")]
    assert "base_url = vectors.test" in embedding
    assert "model = embedding-model" in embedding
    assert "dim = 256" in embedding
    assert "providers.embed.endpoints.vectors" in output
    assert "api_type = openai" in output
    assert "auth = bearer" in output
    assert "headers = (configured)" in output
    for sensitive in (
        "embedding-provider-secret",
        "embedding-header-secret",
        "private-path",
        "secret-query",
        "password",
        "https://user",
    ):
        assert sensitive not in output


def test_inline_embedding_hides_endpoint_path_and_credentials(tmp_path: Path) -> None:
    output = _show(
        tmp_path,
        '[embedding]\napi_key = "embedding-inline-secret"\n'
        'base_url = "https://user:password@inline.test/private-path?token=secret-query"\n',
    )
    assert "base_url = inline.test" in output
    for sensitive in (
        "private-path",
        "secret-query",
        "password",
        "embedding-inline-secret",
    ):
        assert sensitive not in output


def test_embedding_missing_history_is_reported_without_creating_index(
    tmp_path: Path,
) -> None:
    output = _show(tmp_path, '[embedding]\napi_key = "configured-secret"\n')
    assert "endpoint history unavailable" in output.lower()
    assert sorted(path.name for path in (tmp_path / "root").iterdir()) == [
        "everos.toml"
    ]


def test_embedding_endpoint_warning_persists_across_read_only_config_shows(
    tmp_path: Path,
) -> None:
    import asyncio

    from tests.fakes.storage import make_storage

    root = tmp_path / "root"
    root.mkdir()
    (root / "everos.toml").write_text(
        '[embedding]\nmodel = "embedding-model"\napi_key = "configured-secret"\n'
        'base_url = "https://new.test/private-path"\n',
        encoding="utf-8",
    )

    async def seed_attestation() -> None:
        storage = make_storage(root)
        try:
            await storage.backend.write_embedding_attestation(
                "embedding-model", "a" * 64
            )
        finally:
            await storage.aclose()

    asyncio.run(seed_attestation())
    before = {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    for _ in range(2):
        result = CliRunner().invoke(app, ["config", "show", "--root", str(root)])
        assert result.exit_code == 0, result.exception
        assert "Embedding endpoint changed since index attestation" in result.output
        assert "Verify that it serves the same model" in result.output
        assert "private-path" not in result.output
    after = {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_malformed_inline_embedding_url_keeps_diagnostics_readable(
    tmp_path: Path,
) -> None:
    output = _show(tmp_path, '[embedding]\nbase_url = "https://[broken/private-path"\n')
    assert "base_url = (invalid URL)" in output
    assert "private-path" not in output
    assert "[llm tasks]" in output


def test_inline_url_on_named_route_only_displays_host(tmp_path: Path) -> None:
    output = _show(
        tmp_path,
        '[providers.lab.endpoints.chat]\napi_type = "openai"\nbase_url = "https://lab.test"\n'
        '[llm]\nprovider_ref = "lab"\nbase_url = "https://parent.test/private-parent"\n'
        '[llm.profile]\nbase_url = "https://task.test/private-task"\n',
    )
    assert "parent.test" in output and "task.test" in output
    assert "private-parent" not in output and "private-task" not in output


def test_the_deprecated_decider_keys_are_pointed_out(tmp_path: Path) -> None:
    output = _show(tmp_path, "[decider]\ntimeout_seconds = 600\n")
    assert "decider: timeout_seconds=600.0" in output
    assert "move them to [llm.decider]" in output


def test_no_deprecation_note_without_them(tmp_path: Path) -> None:
    assert "[llm.decider]" not in _show(tmp_path, "[decider]\nmax_rounds = 4\n")


def test_nested_credentials_are_hidden_in_sections_and_resolved_tasks(
    tmp_path: Path,
) -> None:
    output = _show(
        tmp_path,
        """
[llm]
base_url = "https://user:secret-url-password@example.invalid/v1?token=secret-query"
[llm.extra.extra_headers]
X-Custom = "secret-header-value"
[llm.episode.extra.extra_body]
items = [{ password = "secret-task-password", label = "visible-task-label" }]
[decider.extra]
credentials = { token = "secret-decider-token" }
""",
    )
    assert "[llm tasks]" in output
    assert "visible-task-label" in output
    assert "example.invalid/v1" in output
    assert "secret-" not in output
    assert "user:" not in output


def test_named_rerank_shows_resolved_sources_without_secrets(tmp_path: Path) -> None:
    output = _show(
        tmp_path,
        '[providers.lab]\napi_key = "gateway-key-secret"\n'
        'headers = { X-Tenant = "tenant-header-secret" }\n'
        '[providers.lab.endpoints.rank]\napi_type = "vllm_rerank"\n'
        'base_url = "https://rank.test/private-path?token=query-secret"\n'
        '[rerank]\nprovider = "vllm"\nprovider_ref = "lab"\n'
        'api_key = "inline-key-secret"\n',
    )
    rerank = output[output.index("[rerank]") : output.index("[boundary_detection]")]
    assert "provider = vllm" in rerank
    assert "base_url = rank.test" in rerank
    resolution = output[output.index("[rerank resolution]") :]
    assert "api_type = vllm_rerank" in resolution
    assert "auth = bearer" in resolution
    assert "headers = (configured)" in resolution
    assert "base_url: providers.lab.endpoints.rank" in resolution
    assert "api_key: rerank" in resolution
    for secret in (
        "gateway-key-secret",
        "tenant-header-secret",
        "private-path",
        "query-secret",
        "inline-key-secret",
    ):
        assert secret not in output


def test_config_show_explains_incompatible_rerank_endpoint(tmp_path: Path) -> None:
    (tmp_path / "everos.toml").write_text(
        '[providers.lab.endpoints.chat]\nbase_url = "https://lab.test/private-path"\n'
        '[rerank]\nprovider = "vllm"\nprovider_ref = "lab"\nendpoint = "chat"\n',
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["config", "show", "--root", str(tmp_path)])
    assert result.exit_code == 2
    assert "[rerank] requires vllm_rerank" in result.output
    assert "[providers.lab.endpoints.chat] uses openai" in result.output
    assert "private-path" not in result.output


def test_config_show_identifies_presets_and_inferred_rerank_format(
    tmp_path: Path,
) -> None:
    output = _show(
        tmp_path,
        """
[providers.router]
preset = "openrouter"
api_key = "router-secret"
[providers.hosted]
preset = "dashscope"
api_key = "ranking-secret"
headers = { "X-Tenant" = "header-secret" }
[llm]
provider_ref = "router"
[rerank]
provider_ref = "hosted"
model = "gte-rerank-v2"
""",
    )
    assert "host = openrouter.ai" in output
    assert "providers.router.preset: base_url=" in output
    assert "provider = dashscope" in output
    assert "api_type = dashscope_rerank" in output
    assert "provider: providers.hosted.preset" in output
    assert "base_url: providers.hosted.preset" in output
    assert "api_key: providers.hosted" in output
    assert "-secret" not in output


@pytest.mark.parametrize(
    ("section", "provider", "role"),
    [
        (
            "llm.search",
            'base_url = "https://private.test"\ncapabilities = ["embedding"]',
            "chat",
        ),
        (
            "embedding",
            'base_url = "https://private.test"\ncapabilities = ["chat"]',
            "embedding",
        ),
        ("rerank", 'preset = "openrouter"', "rerank"),
    ],
)
def test_config_show_reports_unsupported_capabilities_safely(
    tmp_path: Path, section: str, provider: str, role: str
) -> None:
    (tmp_path / "everos.toml").write_text(
        f'[providers.lab]\n{provider}\napi_key = "provider-secret"\n'
        f'[{section}]\nprovider_ref = "lab"\n',
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["config", "show", "--root", str(tmp_path)])
    assert result.exit_code == 2
    assert f"[{section}] requires {role}" in result.output
    assert "[providers.lab]" in result.output
    assert (
        "private.test" not in result.output and "provider-secret" not in result.output
    )


def test_mixed_preset_and_url_is_a_safe_cli_configuration_error(tmp_path: Path) -> None:
    (tmp_path / "everos.toml").write_text(
        '[providers.lab]\npreset = "openrouter"\napi_key = "example-secret"\n'
        'base_url = "https://internal.test/private"\n',
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["config", "show", "--root", str(tmp_path)])
    assert result.exit_code == 2
    assert "providers.lab" in result.output and "preset" in result.output
    assert (
        "example-secret" not in result.output and "internal.test" not in result.output
    )


def test_multimodal_routes_show_sources_without_url_or_header_secrets(
    tmp_path: Path,
) -> None:
    output = _show(
        tmp_path,
        """
[providers.media]
api_key = "private-media-key"
headers = { x-tenant = "private-tenant" }
base_url = "https://media.test/private-path"
[multimodal]
provider_ref = "media"
[multimodal.vision.knowledge_pdf]
model = "reader"
base_url = "https://pdf.test/private-pdf"
[multimodal.audio.add]
model = "listener"
""",
    )
    assert "vision.knowledge_pdf: model = reader, host = pdf.test" in output
    assert "audio.add: model = listener, host = media.test" in output
    assert "providers.media: api_key=" in output
    assert "private-" not in output


def test_rerank_scenario_models_sources_and_hosts_are_safe(tmp_path: Path) -> None:
    output = _show(
        tmp_path,
        '[rerank]\nmodel = "shared"\nmax_concurrent = 3\n'
        '[rerank.agent_case]\nmodel = "cases"\napi_key = "private-token"\n'
        'base_url = "https://case.test/secret-path"\nmax_concurrent = 1\n',
    )
    assert "agent_case: model = cases, host = case.test" in output
    assert "episode: model = shared" in output
    assert "max_concurrent = 1" in output
    assert "rerank.agent_case" in output
    assert "secret-path" not in output
    assert "private-token" not in output
