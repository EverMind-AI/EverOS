"""Named chat connections resolve through the same factory the server uses."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from everos.component.llm import (
    LLMNotConfiguredError,
    build_llm_task_providers,
    llm_client_config,
    resolve_llm_task,
    resolve_llm_tasks,
)
from everos.config import LLMTask, Settings


def test_named_provider_replaces_shipped_url(tmp_path: Path) -> None:
    (tmp_path / "everos.toml").write_text(
        """
[providers.lab]
api_key = "test-lab-key"
[providers.lab.endpoints.chat]
api_type = "openai"
base_url = "https://lab.test/v1"
[llm]
provider_ref = "lab"
"""
    )
    settings = Settings(_everos_root=tmp_path)
    resolved = resolve_llm_task(settings, LLMTask.EPISODE)
    config = llm_client_config(resolved)
    assert (config.base_url, config.api_key) == ("https://lab.test/v1", "test-lab-key")
    assert resolved.sources["base_url"] == "providers.lab.endpoints.chat"
    assert resolved.sources["api_key"] == "providers.lab"


_LAB = {
    "api_key": "test-lab-key",
    "headers": {"X-Tenant": "private-test-value"},
    "endpoints": {
        "chat": {"api_type": "openai", "base_url": "https://lab.test/v1"},
        "rank": {"api_type": "vllm_rerank", "base_url": "https://rank.test"},
    },
}


def test_task_switches_connection_without_borrowing_parent_fields() -> None:
    settings = Settings(
        providers={"lab": _LAB},
        llm={
            "api_key": "test-parent-key",
            "base_url": "https://parent.test/v1",
            "boundary": {"provider_ref": "lab", "base_url": "https://override.test/v1"},
            "profile": {"provider_ref": "lab", "api_key": "test-profile-key"},
        },
    )
    boundary = resolve_llm_task(settings, LLMTask.BOUNDARY)
    profile = resolve_llm_task(settings, LLMTask.PROFILE)
    other = llm_client_config(resolve_llm_task(settings, LLMTask.SEARCH))
    assert (llm_client_config(boundary).api_key, boundary.sources["base_url"]) == (
        "test-lab-key",
        "llm.boundary",
    )
    assert boundary.settings.base_url == "https://override.test/v1"
    assert (llm_client_config(profile).api_key, profile.settings.base_url) == (
        "test-profile-key",
        "https://lab.test/v1",
    )
    assert profile.sources["api_key"] == "llm.profile"
    assert (other.api_key, other.base_url, other.headers) == (
        "test-parent-key",
        "https://parent.test/v1",
        None,
    )
    assert llm_client_config(boundary).headers == {"x-tenant": "private-test-value"}
    assert "private-test-value" not in repr(boundary) + repr(
        llm_client_config(boundary)
    )


def test_explicit_inline_url_equal_to_shipped_default_still_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "everos.toml").write_text(
        '[llm]\nprovider_ref = "lab"\nbase_url = "https://openrouter.ai/api/v1"\n'
    )
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__API_KEY", "test-env-key")
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__ENDPOINTS__CHAT__API_TYPE", "openai")
    monkeypatch.setenv(
        "EVEROS_PROVIDERS__LAB__ENDPOINTS__CHAT__BASE_URL", "https://lab.test"
    )
    monkeypatch.setenv("EVEROS_LLM__PROFILE__API_KEY", "test-env-profile")
    settings = Settings(_everos_root=tmp_path)
    episode = resolve_llm_task(settings, LLMTask.EPISODE)
    profile = resolve_llm_task(settings, LLMTask.PROFILE)
    assert episode.settings.base_url == "https://openrouter.ai/api/v1"
    assert (episode.sources["base_url"], llm_client_config(episode).api_key) == (
        "llm",
        "test-env-key",
    )
    assert llm_client_config(profile).api_key == "test-env-profile"
    assert profile.sources["api_key"] == "llm.profile"


def test_task_picks_another_endpoint_and_inherits_same_provider_key() -> None:
    endpoints = {
        **_LAB["endpoints"],
        "other": {"api_type": "openai", "base_url": "https://other.test"},
    }
    settings = Settings(
        providers={"lab": {**_LAB, "endpoints": endpoints}},
        llm={
            "provider_ref": "lab",
            "endpoint": "chat",
            "api_key": "test-inline-key",
            "profile": {"endpoint": "other"},
        },
    )
    task = resolve_llm_task(settings, LLMTask.PROFILE)
    assert (task.settings.base_url, llm_client_config(task).api_key) == (
        "https://other.test",
        "test-inline-key",
    )
    assert (
        resolve_llm_task(settings, LLMTask.SEARCH).settings.base_url
        == "https://lab.test/v1"
    )


@pytest.mark.parametrize(
    ("ref", "endpoint", "error"),
    [
        ("typo", None, "unknown provider"),
        ("lab", "typo", "unknown endpoint"),
        ("lab", "rank", "vllm_rerank"),
        (None, "chat", "provider_ref"),
    ],
)
def test_invalid_route_identifies_task(
    ref: str | None, endpoint: str | None, error: str
) -> None:
    settings = Settings(
        providers={"lab": _LAB},
        llm={"search": {"provider_ref": ref, "endpoint": endpoint}},
    )
    with pytest.raises(LLMNotConfiguredError, match=error) as exc:
        resolve_llm_task(settings, LLMTask.SEARCH)
    assert "llm.search" in str(exc.value)
    assert "test-lab-key" not in str(exc.value)


@pytest.mark.parametrize("matching", [0, 2])
def test_implicit_endpoint_requires_one_compatible_match(matching: int) -> None:
    endpoints = {"rank": _LAB["endpoints"]["rank"]}
    endpoints.update({f"chat{i}": _LAB["endpoints"]["chat"] for i in range(matching)})
    settings = Settings(
        providers={"lab": {**_LAB, "endpoints": endpoints}}, llm={"provider_ref": "lab"}
    )
    with pytest.raises(LLMNotConfiguredError, match="openai") as exc:
        resolve_llm_task(settings, LLMTask.EPISODE)
    assert "lab" in str(exc.value)
    if matching:
        assert all(name in str(exc.value) for name in ("chat0", "chat1"))


def test_missing_key_on_referenced_provider_does_not_borrow_parent_key() -> None:
    settings = Settings(
        providers={"lab": {**_LAB, "api_key": ""}},
        llm={
            "api_key": "test-parent-key",
            "search": {"provider_ref": "lab"},
        },
    )
    with pytest.raises(LLMNotConfiguredError, match=r"providers\.lab"):
        llm_client_config(resolve_llm_task(settings, LLMTask.SEARCH))


def test_reserved_header_rejected_without_echoing_value() -> None:
    with pytest.raises(ValidationError, match="Authorization") as exc:
        Settings(
            providers={"lab": {**_LAB, "headers": {"authorization": "test-private"}}}
        )
    assert "test-private" not in str(exc.value)


@pytest.mark.parametrize("url", ["https://[secret-host]", "http://host:secret-port"])
def test_invalid_named_url_has_a_safe_configuration_error(url: str) -> None:
    with pytest.raises(ValidationError, match="base_url") as exc:
        Settings(
            providers={
                "lab": {"endpoints": {"chat": {"api_type": "openai", "base_url": url}}}
            }
        )
    assert "secret-" not in str(exc.value)


def test_changing_provider_drops_headers_from_inherited_request_extras() -> None:
    settings = Settings(
        providers={"lab": _LAB},
        llm={
            "api_key": "test-inline",
            "extra": {
                "extra_headers": {"X-Api-Key": "test-inline-header"},
                "top_p": 0.5,
            },
            "profile": {"provider_ref": "lab"},
        },
    )
    named = llm_client_config(resolve_llm_task(settings, LLMTask.PROFILE))
    inline = llm_client_config(resolve_llm_task(settings, LLMTask.EPISODE))
    assert named.extra == {"top_p": 0.5}
    assert inline.extra["extra_headers"] == {"X-Api-Key": "test-inline-header"}


def test_headers_on_named_route_direct_operator_to_provider() -> None:
    settings = Settings(
        providers={"lab": _LAB},
        llm={
            "provider_ref": "lab",
            "extra": {"extra_headers": {"X-Key": "test-secret"}},
        },
    )
    with pytest.raises(LLMNotConfiguredError, match=r"providers\.lab") as exc:
        resolve_llm_task(settings, LLMTask.EPISODE)
    assert "test-secret" not in str(exc.value)


def test_clients_with_distinct_named_headers_do_not_share_a_pool() -> None:
    settings = Settings(
        providers={
            "lab": _LAB,
            "other": {**_LAB, "headers": {"X-Tenant": "other-tenant"}},
        },
        llm={"provider_ref": "lab", "boundary": {"provider_ref": "other"}},
    )
    clients = build_llm_task_providers(
        {
            task: llm_client_config(resolution)
            for task, resolution in resolve_llm_tasks(settings).items()
        }
    )
    assert clients[LLMTask.BOUNDARY] is not clients[LLMTask.EPISODE]
    assert clients[LLMTask.PROFILE] is clients[LLMTask.EPISODE]


@pytest.mark.parametrize("initializer", [False, True])
def test_header_override_is_case_insensitive_across_sources(
    initializer: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "everos.toml").write_text(
        '[providers.lab]\nheaders = { "X-Tenant" = "file" }\napi_key = "test"\n'
        '[providers.lab.endpoints.chat]\napi_type = "openai"\nbase_url = "https://lab.test"\n'
        '[llm]\nprovider_ref = "lab"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("EVEROS_PROVIDERS__LAB__HEADERS__X-TENANT", "env")
    kwargs = (
        {"providers": {"lab": {"headers": {"X-Tenant": "init"}}}} if initializer else {}
    )
    settings = Settings(_everos_root=tmp_path, **kwargs)
    headers = llm_client_config(resolve_llm_task(settings, LLMTask.EPISODE)).headers
    assert headers is not None
    assert [(k.lower(), v) for k, v in headers.items()] == [
        ("x-tenant", "init" if initializer else "env")
    ]
