"""Unit tests for ``everos add``, ``everos search``, and ``everos status``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from everos.client import EverOS
from everos.config import load_settings
from everos.entrypoints.cli.commands import memory as memory_cmd
from everos.entrypoints.cli.main import app as root_app


def _patch_client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    def fake_make_client(**kwargs: Any) -> EverOS:
        resolved = memory_cmd._resolve_server_url(
            kwargs.get("url"), root=kwargs.get("root")
        )
        raw = httpx.Client(
            base_url=resolved,
            transport=httpx.MockTransport(handler),
        )
        return EverOS(
            base_url=resolved,
            user_id=kwargs.get("user_id"),
            agent_id=kwargs.get("agent_id"),
            app_id=kwargs.get("app_id", "default"),
            project_id=kwargs.get("project_id", "default"),
            http_client=raw,
        )

    monkeypatch.setattr(memory_cmd, "_make_client", fake_make_client)


def test_cli_add_text_stdin_assistant_role_and_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen.append(body)
        if request.url.path == "/api/v2/memory/flush":
            return httpx.Response(
                200, json={"request_id": "rf", "data": {"status": "extracted"}}
            )
        return httpx.Response(
            200,
            json={
                "request_id": "ra",
                "data": {"message_count": 1, "status": "accumulated"},
            },
        )

    _patch_client(monkeypatch, handler)
    runner = CliRunner()

    res = runner.invoke(
        root_app, ["add", "Prefer concise answers.", "--user", "alice", "--flush"]
    )
    assert res.exit_code == 0, res.output
    assert "Saved (accumulated, flush=extracted)" in res.output
    assert seen[0]["messages"][0]["sender_id"] == "alice"

    res_asst = runner.invoke(
        root_app,
        ["add", "Remembered.", "--role", "assistant", "--agent", "coder"],
    )
    assert res_asst.exit_code == 0, res_asst.output
    assert "agent=coder" in res_asst.output
    assert seen[-1]["messages"][0]["sender_id"] == "coder"

    res_stdin = runner.invoke(
        root_app, ["add", "-", "--json"], input="From stdin note\n"
    )
    assert res_stdin.exit_code == 0, res_stdin.output
    parsed = json.loads(res_stdin.output)
    assert parsed["status"] == "accumulated"
    assert parsed["message_count"] == 1


def test_cli_add_unreachable_server_prints_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _patch_client(monkeypatch, offline)
    res = CliRunner().invoke(root_app, ["add", "hello"])
    assert res.exit_code == 1
    assert "everos server start" in res.output


def test_cli_search_formats_results_and_allows_agent_with_env_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen.append(body)
        if body["query"] == "empty":
            return httpx.Response(
                200,
                json={
                    "request_id": "r0",
                    "data": {
                        "episodes": [],
                        "profiles": [],
                        "agent_cases": [],
                        "agent_skills": [],
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "request_id": "r1",
                "data": {
                    "episodes": [
                        {
                            "id": "ep1",
                            "timestamp": "2026-12-24T00:00:00Z",
                            "subject": "Build tool",
                            "summary": "Uses uv everywhere.",
                            "episode": "",
                            "score": 0.88,
                        }
                    ],
                    "profiles": [{"id": "p1", "profile_data": {"os": "macOS"}}],
                    "agent_cases": [],
                    "agent_skills": [],
                },
            },
        )

    _patch_client(monkeypatch, handler)
    runner = CliRunner()

    res = runner.invoke(
        root_app,
        ["search", "uv", "--user", "alice", "--profile", "--method", "llm_multiround"],
    )
    assert res.exit_code == 0, res.output
    assert "Profile:" in res.output
    assert "macOS" in res.output
    assert "Build tool" in res.output
    assert "Uses uv everywhere." in res.output
    assert seen[-1]["method"] == "llm_multiround"

    res_empty = runner.invoke(root_app, ["search", "empty"])
    assert res_empty.exit_code == 0
    assert "No matching memories found." in res_empty.output

    # Explicit --user + --agent on CLI must fail with exit code 2.
    res_both = runner.invoke(
        root_app, ["search", "x", "--user", "alice", "--agent", "coder"]
    )
    assert res_both.exit_code == 2

    # --agent must succeed even when EVEROS_USER_ID is set in the environment.
    monkeypatch.setenv("EVEROS_USER_ID", "alice")
    res_agent = runner.invoke(root_app, ["search", "deploy", "--agent", "coder"])
    assert res_agent.exit_code == 0, res_agent.output
    assert seen[-1]["agent_id"] == "coder"
    assert "user_id" not in seen[-1]


def test_cli_resolve_server_url_root_isolation_and_no_env_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("EVEROS_BASE_URL", raising=False)
    monkeypatch.delenv("EVEROS_ROOT", raising=False)

    # Warm load_settings() cache on root A first.
    root_a = tmp_path / "root_a"
    root_a.mkdir()
    (root_a / "everos.toml").write_text("[api]\nport = 8111\n", encoding="utf-8")
    monkeypatch.setenv("EVEROS_ROOT", str(root_a))
    load_settings.cache_clear()
    assert load_settings().api.port == 8111

    # Resolving root B must NOT read root A's cached port and must NOT mutate env.
    root_b = tmp_path / "root_b"
    root_b.mkdir()
    (root_b / "everos.toml").write_text("[api]\nport = 8222\n", encoding="utf-8")

    assert memory_cmd._resolve_server_url(None, root=str(root_b)) == (
        "http://127.0.0.1:8222"
    )
    assert os.environ["EVEROS_ROOT"] == str(root_a)
    # Whitespace-only --url falls through instead of returning empty string.
    assert memory_cmd._resolve_server_url("   ", root=str(root_b)) == (
        "http://127.0.0.1:8222"
    )
    load_settings.cache_clear()


def test_cli_status_reports_local_root_http_errors_and_redacts_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Nest root under a parent literally named `.index` to verify relative pruning.
    root = tmp_path / ".index" / "everos_root"
    root.mkdir(parents=True)
    (root / "everos.toml").write_text("# cfg\n", encoding="utf-8")
    md_dir = root / "default_app" / "default_project" / "users" / "alice"
    md_dir.mkdir(parents=True)
    (md_dir / "user.md").write_text("# alice\n", encoding="utf-8")
    (root / ".index" / "sqlite").mkdir(parents=True)
    (root / ".index" / "sqlite" / "system.db").write_bytes(b"")
    (root / ".index" / "ignored.md").write_text("ignored\n", encoding="utf-8")
    (root / ".tmp").mkdir(parents=True)
    (root / ".tmp" / "purged.md").write_text("purged\n", encoding="utf-8")

    def healthy(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "version": "1.8.0",
                "pid": 42,
                "capabilities": {
                    "embed": True,
                    "rerank": False,
                    "multimodal_llm": False,
                    "parser": False,
                },
                "disabled_features": [],
                "cascade": {"healthy": True},
            },
        )

    real_everos = EverOS

    def patched_everos(*args: Any, **kwargs: Any) -> EverOS:
        raw = httpx.Client(
            base_url=kwargs.get("base_url") or "http://127.0.0.1:8000",
            transport=httpx.MockTransport(healthy),
        )
        return real_everos(*args, http_client=raw, **kwargs)

    monkeypatch.setattr(memory_cmd, "EverOS", patched_everos)
    runner = CliRunner()

    res = runner.invoke(root_app, ["status", "--root", str(root)])
    assert res.exit_code == 0, res.output
    assert "Server:  running" in res.output
    assert "v1.8.0" in res.output
    assert "embed" in res.output
    assert "1 Markdown file(s)" in res.output
    assert "sqlite, no-lancedb" in res.output

    res_json = runner.invoke(
        root_app,
        [
            "status",
            "--root",
            str(root),
            "--url",
            "https://alice:topsecret@everos.internal:8000",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    assert "topsecret" not in res_json.output
    data = json.loads(res_json.output)
    assert data["server"]["reachable"] is True
    assert data["local"]["markdown_files"] == 1
    assert data["local"]["configured"] is True

    # HTTP 403 error is reported distinctly from "not reachable".
    def forbidden(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403, json={"error": {"code": "CROSS_SITE_REFUSED", "message": "denied"}}
        )

    def patched_err_everos(*args: Any, **kwargs: Any) -> EverOS:
        raw = httpx.Client(
            base_url=kwargs.get("base_url") or "http://127.0.0.1:8000",
            transport=httpx.MockTransport(forbidden),
        )
        return real_everos(*args, http_client=raw, **kwargs)

    monkeypatch.setattr(memory_cmd, "EverOS", patched_err_everos)
    res_err = runner.invoke(root_app, ["status", "--root", str(root)])
    assert res_err.exit_code == 0
    assert "HTTP 403" in res_err.output
    assert "not reachable" not in res_err.output


def test_cli_queued_add_and_flush_report_tasks_not_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        add = request.url.path.endswith("/add")
        return httpx.Response(
            202,
            json={
                "request_id": "job-add" if add else "job-flush",
                "data": {
                    "status": "queued",
                    "message_count": int(add),
                    "pending": 1 if add else 2,
                },
            },
        )

    _patch_client(monkeypatch, handler)
    res = CliRunner().invoke(root_app, ["add", "note", "--async", "--flush"])
    assert res.exit_code == 0
    assert "Queued" in res.output and "Saved" not in res.output
    assert "job-add" in res.output and "job-flush" in res.output


def test_cli_connection_lost_during_flush_reports_saved_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/add"):
            return httpx.Response(
                200,
                json={
                    "request_id": "request-1",
                    "data": {"status": "accumulated", "message_count": 1},
                },
            )
        raise httpx.ConnectError("refused", request=request)

    _patch_client(monkeypatch, handler)
    res = CliRunner().invoke(root_app, ["add", "note", "--flush", "--session", "trip"])
    assert res.exit_code == 1
    assert "trip" in res.output and "flush failed" in res.output
    assert "refused" in res.output
