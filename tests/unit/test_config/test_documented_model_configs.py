"""Shipped examples retain their pre-routing effective model configurations.

The golden was captured with Settings and the provider factories from 34ab32b
(an isolated ``git archive 34ab32b``), not computed from the implementation
under test. CI needs no git history. Each example is loaded independently,
including non-model TOML fragments, both as written and with distinct role keys
supplied through the environment. Credentials in examples are synthetic.

The fixture stores readable default snapshots and concrete per-example changed
leaves. Each task is compared using its effective settings and compiled client;
identical task settings share a common record inside each snapshot.

To recapture from the original baseline (review the resulting diff):

    mkdir -p /tmp/everos-baseline
    git archive 34ab32b | tar -x -C /tmp/everos-baseline
    PYTHONPATH=/tmp/everos-baseline/src .venv/bin/python \
        tests/unit/test_config/test_documented_model_configs.py \
        --capture-baseline /tmp/documented_model_configs.json \
        --examples-root /tmp/everos-baseline --revision 34ab32b

Read back by comparing that file with documented_model_configs.json. pytest only
reads the checked-in fixture; it never runs git or updates expected values.
Only public documentation is scanned; contributor workflows, historical change
logs and unshipped docs/superpowers plans are outside this compatibility corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import socket
import tomllib
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr

from everos.component import embedding as embedding_component
from everos.component import rerank as rerank_component
from everos.component.embedding import factory as embedding_factory
from everos.component.llm.factory import (
    llm_client_config,
    resolve_llm_tasks,
    resolve_multimodal_config,
)
from everos.component.rerank import factory as rerank_factory
from everos.config import Settings
from everos.core.errors import LLMNotConfiguredError

_ROOT = Path(__file__).resolve().parents[3]
_GOLDEN = Path(__file__).with_name("documented_model_configs.json")
_FENCES = re.compile(r"^[ \t]*```([^\n]*)\n(.*?)^[ \t]*```", re.MULTILINE | re.DOTALL)
_ASSIGNMENT = re.compile(r"\b(EVEROS_[A-Z0-9_]+)\s*=\s*([^\n]*)")
_ROLES = ("LLM", "MULTIMODAL", "EMBEDDING", "RERANK")


def _public_files(root: Path) -> list[Path]:
    files = list(root.glob("*.md"))
    for directory in (
        "docs",
        "examples",
        "benchmarks",
        "deploy",
        "scripts",
    ):
        files.extend((root / directory).rglob("*.md"))
    return sorted(
        p
        for p in files
        if not {"superpowers", "node_modules", ".venv"}.intersection(
            p.relative_to(root).parts
        )
        and p.name not in {"CHANGELOG.md", "CLAUDE.md", "AGENTS.md", "CONTRIBUTING.md"}
    )


def _env_assignments(text: str) -> dict[str, str]:
    """Read literal shell assignments without executing commands or expansion."""
    result = {}
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _ASSIGNMENT.search(line)
        if not match:
            continue
        key, tail = match.groups()
        if (
            key == "EVEROS_ROOT"
            or key.startswith("EVEROS_PROVIDERS__")
            or key.endswith("__PROVIDER_REF")
        ):
            continue  # Every case must keep its isolated temporary root.
        tokens = shlex.split(tail.rstrip().removesuffix("\\"), comments=True)
        value = tokens[0] if tokens else ""
        if tail.lstrip().startswith(("[", "{")):
            value = tail.split(" #", 1)[0].strip()
        if "API_KEY" in key:
            value = f"example-{key.lower()}" if value else ""
        elif "$" in value:
            # The documented NIM key pass-through is handled above. Other
            # shell expressions are launch instructions, not literal settings.
            continue
        result[key] = value
    return result


def _examples(root: Path) -> dict[str, tuple[str, dict[str, str]]]:
    examples = {"defaults": ("", {})}
    for path in _public_files(root):
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        # New examples must not shift the stable ordinal IDs of legacy fences.
        text = _FENCES.sub(
            lambda match: (
                ""
                if re.search(r"\[providers[.\]]|provider_ref\s*=", match.group(2))
                else match.group(0)
            ),
            text,
        )
        for index, match in enumerate(_FENCES.finditer(text), 1):
            language, body = match.groups()
            body = dedent(body)
            if language.strip() == "toml":
                # All published TOML fences are complete parseable fragments.
                parsed = tomllib.loads(body)
                # Named routing is a new feature, covered separately. Keep
                # this corpus strictly on the pre-change configuration surface.
                if "providers" in parsed or re.search(
                    r"^\s*provider_ref\s*=", body, re.MULTILINE
                ):
                    continue
                examples[f"{relative}:toml-{index}"] = (body, {})
            elif language.strip() in {
                "bash",
                "sh",
                "shell",
                "env",
                "dotenv",
                "dockerfile",
                "Dockerfile",
                "",
            }:
                env = _env_assignments(body)
                if env:
                    examples[f"{relative}:env-{index}"] = ("", env)
                    # A single fence can show alternative invocations (chat
                    # versus agent mode). Keep each distinct assignment too,
                    # rather than retaining only the last value for that key.
                    seen: dict[str, str] = {}
                    alternatives = []
                    for line_number, line in enumerate(body.splitlines(), 1):
                        assignment = _env_assignments(line)
                        alternatives.append((line_number, assignment))
                        for key, value in assignment.items():
                            if key in seen and seen[key] != value:
                                for number, alternative in alternatives:
                                    if alternative:
                                        examples[
                                            f"{relative}:env-{index}-line-{number}"
                                        ] = ("", alternative)
                            seen[key] = value

        # Inline assignments and tables are also runnable examples, including
        # isolated non-model settings that must retain all model defaults.
        outside_fences = _FENCES.sub("", text)
        for index, match in enumerate(
            (
                match
                for match in re.finditer(r"`([^`\n]*EVEROS_[^`\n]*)`", outside_fences)
                if "EVEROS_PROVIDERS__" not in match.group(1)
                and "PROVIDER_REF" not in match.group(1)
            ),
            1,
        ):
            env = _env_assignments(match.group(1))
            if env:
                examples[f"{relative}:inline-env-{index}"] = ("", env)
    for name in (
        "src/everos/config/default.toml",
        "config.example.toml",
        ".env.example",
        "src/everos/templates/env.template",
        "benchmarks/.env.example",
    ):
        path = root / name
        body = path.read_text(encoding="utf-8")
        examples[name] = (
            (body, {}) if name.endswith(".toml") else ("", _env_assignments(body))
        )
    # Disabled template examples are opt-in configurations, not inert prose.
    for name in ("src/everos/config/default.toml", "config.example.toml"):
        section = ""
        samples: dict[str, list[str]] = {}
        for line in (root / name).read_text(encoding="utf-8").splitlines():
            header = re.match(r"(?:# )?\[([^]]+)\]", line)
            if header:
                section = header.group(1)
            assignment = re.match(r"# ([a-z_]+\s*=.*)", line)
            if assignment and not section.startswith("providers"):
                fragment = f"[{section}]\n{assignment.group(1)}"
                try:
                    tomllib.loads(fragment)
                except tomllib.TOMLDecodeError:
                    continue  # Explanatory prose or an incomplete multiline value.
                samples.setdefault(section, []).append(assignment.group(1))
        for section, assignments in samples.items():
            examples[f"{name}:commented-{section}"] = (
                f"[{section}]\n" + "\n".join(assignments),
                {},
            )
    for name in (
        ".env.example",
        "src/everos/templates/env.template",
        "benchmarks/.env.example",
    ):
        body = (root / name).read_text(encoding="utf-8")
        for line in body.splitlines():
            if line.startswith("# EVEROS_"):
                env = _env_assignments(line.removeprefix("# "))
                if env:
                    key = next(iter(env))
                    examples[f"{name}:commented-{key}"] = ("", env)
    for path in sorted((root / "benchmarks").rglob("*.toml")):
        env = tomllib.loads(path.read_text(encoding="utf-8")).get("retrieval_env", {})
        if env:
            examples[f"{path.relative_to(root).as_posix()}:retrieval_env"] = ("", env)
    return examples


def _plain(value: Any) -> Any:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, BaseModel):
        dump = value.model_dump()
        # A selector is additive syntax; legacy examples never select a profile.
        assert dump.pop("provider_ref", None) is None
        assert dump.pop("endpoint", None) is None
        if "sources" in dump:
            role = "rerank" if "provider" in dump else "embedding"
            assert set(dump.pop("sources").values()) == {role}
            assert dump.pop("headers") is None
            assert dump.pop("auth") == "bearer"
            if role == "rerank":
                assert dump.pop("api_type") == f"{dump['provider']}_rerank"
            else:
                assert dump.pop("api_type", "openai") == "openai"
        return _plain(dump)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict) and item:
            result.update(_flatten(item, f"{name}/"))
        else:
            result[name] = item
    return result


def _difference(base: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    result = {}
    changed = {
        key: value
        for key, value in actual.items()
        if key not in base or base[key] != value
    }
    removed = sorted(set(base) - set(actual))
    if changed:
        result["set"] = changed
    if removed:
        result["remove"] = removed
    return result


def _apply_delta(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    actual = dict(base)
    for key in delta.get("remove", []):
        actual.pop(key)
    actual.update(delta.get("set", {}))
    return actual


def _legacy_client(config: Any) -> dict[str, Any]:
    assert getattr(config, "api_type", "openai") == "openai"
    client = asdict(config)
    # New records make the formerly implicit bearer/no-header contract explicit.
    assert client.pop("auth", "bearer") == "bearer"
    assert client.pop("headers", None) is None
    return client


def _check_client(client: dict[str, Any], effective: dict[str, Any], role: str) -> None:
    """Pin the pre-routing translation, without duplicating settings in goldens."""
    if role in {"llm", "multimodal"}:
        expected = {
            "timeout": 60.0,
            "max_retries": None,
            "extra": {},
            "temperature": None,
            "max_tokens": None,
        }
        fields = (
            "model",
            "api_key",
            "base_url",
            "response_format_mode",
            "invalid_reply_retries",
            "truncated_reply_retries",
        )
        expected.update({field: effective[field] for field in fields})
        if role == "llm":
            expected.update(
                {
                    field: effective[field]
                    for field in ("extra", "temperature", "max_tokens")
                }
            )
            expected.update(
                timeout=effective["timeout_seconds"],
                max_retries=effective["sdk_max_retries"],
            )
    else:
        expected = dict(effective)
        expected["timeout"] = expected.pop("timeout_seconds")
        expected["api_key"] = expected["api_key"] or ""
        if role == "embedding":
            expected["implementation"] = "OpenAIEmbeddingProvider"
        else:
            expected["implementation"] = {
                "deepinfra": "DeepInfraRerankProvider",
                "vllm": "VllmRerankProvider",
                "dashscope": "DashScopeRerankProvider",
            }[expected.pop("provider")]
    assert client == expected


def _snapshot(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    tasks = {}
    for task, resolution in resolve_llm_tasks(settings).items():
        assert getattr(resolution, "auth", "bearer") == "bearer"
        assert getattr(resolution, "headers", None) is None
        effective = _plain(resolution.settings)
        entry = {"effective": effective, "available": True}
        try:
            _check_client(
                _legacy_client(llm_client_config(resolution)), effective, "llm"
            )
        except LLMNotConfiguredError:
            entry["available"] = False
        tasks[task.value] = _flatten(entry)
    # The episode is the common extraction configuration in shipped recipes.
    # Keep concrete deltas for every task, including empty ones, so adding or
    # removing a task is visible without duplicating the common connection.
    common = tasks["episode"]
    snapshot["llm.common"] = common
    snapshot["llm.tasks"] = {
        task: _difference(common, entry) for task, entry in tasks.items()
    }
    effective = _plain(settings.multimodal)
    if hasattr(settings.multimodal, "vision"):
        effective.pop("vision")
        effective.pop("audio")
        for name, default in {
            "temperature": None,
            "timeout_seconds": 60.0,
            "extra": {},
            "max_tokens": None,
            "sdk_max_retries": None,
        }.items():
            assert effective.pop(name) == default
    entry = {"effective": effective, "available": True}
    try:
        _check_client(
            _legacy_client(resolve_multimodal_config(settings)), effective, "multimodal"
        )
    except LLMNotConfiguredError:
        entry["available"] = False
    if hasattr(settings.multimodal, "vision"):
        # The capture command also runs against the original flat schema.
        from everos.component.llm import resolve_multimodal_tasks

        routes = resolve_multimodal_tasks(settings)
        assert set(routes) == {
            "vision",
            "vision.add_image",
            "vision.add_pdf",
            "vision.knowledge_image",
            "vision.knowledge_pdf",
            "audio.add",
            "audio.knowledge",
        }
        for route in routes.values():
            if entry["available"]:
                _check_client(
                    _legacy_client(llm_client_config(route)), effective, "multimodal"
                )
            else:
                with pytest.raises(LLMNotConfiguredError):
                    llm_client_config(route)
    snapshot["multimodal"] = entry
    for role, factory, constructors, build in (
        (
            "embedding",
            embedding_factory,
            ("OpenAIEmbeddingProvider",),
            embedding_factory.build_embedding_provider,
        ),
        (
            "rerank",
            rerank_factory,
            (
                "DeepInfraRerankProvider",
                "VllmRerankProvider",
                "DashScopeRerankProvider",
            ),
            rerank_factory.build_rerank_provider,
        ),
    ):

        def capture(name: str) -> Callable[..., dict[str, Any]]:
            return lambda **kwargs: {"implementation": name, **kwargs}

        with monkeypatch.context() as patch:
            for name in constructors:
                patch.setattr(factory, name, capture(name))
            section = getattr(settings, role)
            # Keep baseline capture runnable against the pre-routing revision.
            component = embedding_component if role == "embedding" else rerank_component
            resolve = getattr(component, f"resolve_{role}_settings", None)
            if resolve is not None:
                section = resolve(settings)
            try:
                client = build(section)
            except ValueError:
                client = None
            effective = _plain(section)
            if client is not None:
                _check_client(client, effective, role)
            snapshot[role] = {"effective": effective, "available": client is not None}
            # Each untouched route must match the shared client pinned by the
            # original snapshot, including availability and transport budgets.
            if role == "rerank" and hasattr(rerank_component, "RERANK_SCENARIOS"):
                for kind in ("episode", "agent_case", "agent_skill", "knowledge_topic"):
                    route = rerank_component.resolve_rerank_settings(settings, kind)
                    assert _plain(route) == effective, kind
                    if client is None:
                        with pytest.raises(ValueError):
                            build(route)
                    else:
                        assert build(route) == client, kind
    snapshot["budgets"] = {
        name: _plain(getattr(settings, name))
        for name in ("decider", "profile", "boundary_detection")
    }
    return _flatten(snapshot)


def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("EVEROS_"):
            monkeypatch.delenv(key)

    def no_network(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Documented configuration checks must not access the network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch)


def _load_example(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    toml: str,
    env: dict[str, str],
    credentials: bool,
) -> Settings:
    # Preserve TOML precedence while giving every explicitly keyed section its
    # own credential. Blank keys remain blank in the as-written variant.
    section = ""
    lines = []
    for line in toml.splitlines():
        header = re.match(r"\s*\[([^]]+)\]", line)
        if header:
            section = header.group(1)
        key = re.match(r"(\s*api_key\s*=\s*)([\"'])(.*?)\2", line)
        if key and key.group(3):
            line = f'{key.group(1)}"example-{section}-api-key"'
        lines.append(line)
    (tmp_path / "everos.toml").write_text("\n".join(lines), encoding="utf-8")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    if credentials:
        for role in _ROLES:
            monkeypatch.setenv(f"EVEROS_{role}__API_KEY", f"credential-{role.lower()}")
    return Settings(_everos_root=tmp_path)


_CASES = _examples(_ROOT)
_EXPECTED = json.loads(_GOLDEN.read_text(encoding="utf-8")) if _GOLDEN.exists() else {}


def test_documented_configuration_inventory() -> None:
    assert sorted(_CASES) == sorted(_EXPECTED["examples"])
    for name, (toml, env) in _CASES.items():
        digest = hashlib.sha256(
            json.dumps([toml, env], sort_keys=True).encode()
        ).hexdigest()
        assert digest == _EXPECTED["examples"][name]["source_sha256"], name


@pytest.mark.parametrize("name", sorted(_CASES))
@pytest.mark.parametrize(
    "credentials", [False, True], ids=["as-written", "with-role-keys"]
)
def test_documented_model_connections_are_compatible(
    name: str,
    credentials: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toml, env = _CASES[name]
    settings = _load_example(tmp_path, monkeypatch, toml, env, credentials)
    actual = _snapshot(settings, monkeypatch)
    variant = "with-role-keys" if credentials else "as-written"
    expected = dict(_EXPECTED["defaults"])
    if credentials:
        expected = _apply_delta(expected, _EXPECTED["with_role_keys"])
    example = _EXPECTED["examples"][name]
    # Redundant examples point directly to one concrete expected outcome;
    # aliases never chain, and each source retains its own drift fingerprint.
    if "same_as" in example:
        example = _EXPECTED["examples"][example["same_as"]]
    delta = example[variant]
    assert actual == _apply_delta(expected, delta)


def _capture_baseline(output: Path, examples_root: Path, revision: str) -> None:
    """Explicit developer command, never invoked during pytest collection/run."""
    cases = _examples(examples_root.resolve())
    snapshots = {}
    for name, (toml, env) in cases.items():
        for credentials in (False, True):
            with pytest.MonkeyPatch.context() as patch, TemporaryDirectory() as root:
                _isolate(patch)
                settings = _load_example(Path(root), patch, toml, env, credentials)
                snapshots[name, credentials] = _snapshot(settings, patch)
    golden: dict[str, Any] = {
        "baseline_revision": revision,
        "defaults": snapshots["defaults", False],
        "with_role_keys": _difference(
            snapshots["defaults", False], snapshots["defaults", True]
        ),
        "examples": {},
    }
    for credentials in (False, True):
        variant = "with-role-keys" if credentials else "as-written"
        default = snapshots["defaults", credentials]
        for name, (toml, env) in cases.items():
            entry = golden["examples"].setdefault(
                name,
                {
                    "source_sha256": hashlib.sha256(
                        json.dumps([toml, env], sort_keys=True).encode()
                    ).hexdigest(),
                },
            )
            entry[variant] = _difference(default, snapshots[name, credentials])
    concrete = {}
    for name, entry in golden["examples"].items():
        outcome = {
            variant: entry[variant] for variant in ("as-written", "with-role-keys")
        }
        identity = json.dumps(outcome, sort_keys=True)
        if identity in concrete:
            golden["examples"][name] = {
                "source_sha256": entry["source_sha256"],
                "same_as": concrete[identity],
            }
        else:
            concrete[identity] = name
    output.write_text(
        json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Captured {len(cases)} examples ({len(snapshots)} loads) from {revision}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-baseline", type=Path, required=True)
    parser.add_argument("--examples-root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    _capture_baseline(args.capture_baseline, args.examples_root, args.revision)
