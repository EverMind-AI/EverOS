# SPDX-License-Identifier: Apache-2.0

"""Contract tests for relay-plugin.toml, config.schema.json, config validation, and wheel builds."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from nemo_relay_plugin import DiagnosticLevel

from everos_nemo_relay import DEFAULT_CONFIG, PLUGIN_ID, EverOSRelayWorker, resolve_settings
from everos_nemo_relay.config import validate_config

PLUGIN_ROOT = Path(__file__).parents[1]


def _read_manifest() -> dict:
    return tomllib.loads((PLUGIN_ROOT / "relay-plugin.toml").read_text(encoding="utf-8"))


def test_manifest_digest_matches_worker_source() -> None:
    manifest = _read_manifest()
    artifact = PLUGIN_ROOT / manifest["source"]["artifact"]
    actual = f"sha256:{hashlib.sha256(artifact.read_bytes()).hexdigest()}"
    assert actual == manifest["integrity"]["sha256"]


def test_manifest_declares_relay_v1_contract_and_safe_defaults() -> None:
    manifest = _read_manifest()
    assert manifest["manifest_version"] == 1
    assert manifest["plugin"] == {"id": PLUGIN_ID, "kind": "worker"}
    assert manifest["compat"] == {
        "relay": ">=1.0.0,<2.0",
        "worker_protocol": "nvidia.nemo.relay.worker.v1",
    }
    assert manifest["defaults"] == {"enabled": False}
    assert manifest["load"]["runtime"] == "python"
    assert manifest["load"]["entrypoint"] == "everos_nemo_relay.worker:main"
    assert "EVEROS_API_KEY" in manifest["load"]["forward_env"]


def test_schema_matches_config_keys_and_forbids_unknown_fields() -> None:
    manifest = _read_manifest()
    schema = json.loads(
        (PLUGIN_ROOT / manifest["config_schema"]["path"]).read_text(encoding="utf-8")
    )
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == set(DEFAULT_CONFIG)
    assert schema["properties"]["recall"]["additionalProperties"] is False
    assert set(schema["properties"]["recall"]["properties"]) == set(DEFAULT_CONFIG["recall"])
    assert schema["properties"]["capture"]["additionalProperties"] is False
    assert set(schema["properties"]["capture"]["properties"]) == set(DEFAULT_CONFIG["capture"])


def test_default_and_null_config_are_valid() -> None:
    worker = EverOSRelayWorker()
    assert worker.validate(None) == []
    assert worker.validate({}) == []
    assert worker.validate(DEFAULT_CONFIG) == []


@pytest.mark.parametrize(
    ("bad_config", "expected_code", "expected_field"),
    [
        ("not-an-object", f"{PLUGIN_ID}.invalid_config", None),
        ({"unknown_key": 1}, f"{PLUGIN_ID}.unknown_field", "unknown_key"),
        ({"recall": {"unknown": True}}, f"{PLUGIN_ID}.unknown_field", "recall.unknown"),
        ({"base_url": "ftp://invalid"}, f"{PLUGIN_ID}.invalid_base_url", "base_url"),
        ({"app_id": "../escape"}, f"{PLUGIN_ID}.invalid_scope_id", "app_id"),
        ({"project_id": "bad space"}, f"{PLUGIN_ID}.invalid_scope_id", "project_id"),
        ({"recall": {"method": "magic"}}, f"{PLUGIN_ID}.unsupported_method", "recall.method"),
        (
            {"recall": {"inject_mode": "always"}},
            f"{PLUGIN_ID}.unsupported_inject_mode",
            "recall.inject_mode",
        ),
        (
            {"recall": {"inject_position": "footer"}},
            f"{PLUGIN_ID}.unsupported_inject_position",
            "recall.inject_position",
        ),
        ({"recall": {"top_k": 0}}, f"{PLUGIN_ID}.out_of_range", "recall.top_k"),
        ({"recall": {"timeout_ms": 50}}, f"{PLUGIN_ID}.out_of_range", "recall.timeout_ms"),
        ({"recall": {"priority": "high"}}, f"{PLUGIN_ID}.invalid_type", "recall.priority"),
        (
            {"capture": {"flush_every_n_turns": -1}},
            f"{PLUGIN_ID}.out_of_range",
            "capture.flush_every_n_turns",
        ),
    ],
)
def test_invalid_configs_produce_structured_diagnostics(
    bad_config: object, expected_code: str, expected_field: str | None
) -> None:
    diagnostics = validate_config(bad_config)  # type: ignore[arg-type]
    assert any(
        d.level == DiagnosticLevel.ERROR
        and d.code == expected_code
        and d.field == expected_field
        for d in diagnostics
    )


def test_env_var_resolution_for_cloud_key_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_BASE_URL", "https://api.evermind.ai/")
    monkeypatch.setenv("EVEROS_API_KEY", "test-cloud-token")
    monkeypatch.setenv("EVEROS_USER_ID", "alice-dev")

    settings = resolve_settings({})
    assert settings.base_url == "https://api.evermind.ai"
    assert settings.api_key == "test-cloud-token"
    assert settings.user_id == "alice-dev"

    # Explicit config overrides environment variable for base_url
    explicit = resolve_settings({"base_url": "http://127.0.0.1:9000/"})
    assert explicit.base_url == "http://127.0.0.1:9000"


def test_package_builds_clean_wheel(tmp_path: Path) -> None:
    project_root = tmp_path / "pkg"
    wheel_dir = tmp_path / "dist"
    shutil.copytree(
        PLUGIN_ROOT,
        project_root,
        ignore=shutil.ignore_patterns(".venv", "dist", "build", "__pycache__", "*.egg-info"),
    )
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(wheel_dir), str(project_root)],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(wheel_dir.glob("everos_nemo_relay-*.whl"))
    assert len(wheels) == 1
