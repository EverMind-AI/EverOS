"""Unit tests for ``everos add``, ``everos search``, and ``everos status``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from everos.client import EverOS
from everos.entrypoints.cli.commands import memory as memory_cmd
from everos.entrypoints.cli.main import app as root_app


def _patch_client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    def fake_make_client(**kwargs: Any) -> EverOS:
        raw = httpx.Client(
            base_url=kwargs.get("url") or "http://127.0.0.1:8000",
            transport=httpx.MockTransport(handler),
        )
        return EverOS(
            base_url=kwargs.get("url") or "http://127.0.0.1:8000",
            user_id=kwargs.get("user_id"),
            agent_id=kwargs.get("agent_id"),
            app_id=kwargs.get("app_id", "default"),
            project_id=kwargs.get("project_id", "default"),
            http_client=raw,
        )

    monkeypatch.setattr(memory_cmd, "_make_client", fake_make_client)


def test_cli_add_text_and_stdin_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_cli_search_formats_results_and_validates_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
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
                        "total_count": 0,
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
                    "total_count": 2,
                },
            },
        )

    _patch_client(monkeypatch, handler)
    runner = CliRunner()

    res = runner.invoke(root_app, ["search", "uv", "--user", "alice", "--profile"])
    assert res.exit_code == 0, res.output
    assert "Profile:" in res.output
    assert "macOS" in res.output
    assert "Build tool" in res.output
    assert "Uses uv everywhere." in res.output

    res_empty = runner.invoke(root_app, ["search", "empty"])
    assert res_empty.exit_code == 0
    assert "No matching memories found." in res_empty.output

    res_both = runner.invoke(
        root_app, ["search", "x", "--user", "alice", "--agent", "coder"]
    )
    assert res_both.exit_code == 2


def test_cli_status_reports_local_root_and_server_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "everos.toml").write_text("# cfg\n", encoding="utf-8")
    md_dir = tmp_path / "default_app" / "default_project" / "users" / "alice"
    md_dir.mkdir(parents=True)
    (md_dir / "user.md").write_text("# alice\n", encoding="utf-8")
    (tmp_path / ".index" / "sqlite").mkdir(parents=True)
    (tmp_path / ".index" / "sqlite" / "system.db").write_bytes(b"")
    (tmp_path / ".index" / "ignored.md").write_text("ignored\n", encoding="utf-8")

    def healthy(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "version": "1.8.0",
                "pid": 42,
                "capabilities": {"llm": True, "embedding": True},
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

    res = runner.invoke(root_app, ["status", "--root", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "Server:  running" in res.output
    assert "v1.8.0" in res.output
    assert "1 Markdown file(s)" in res.output
    assert "sqlite, no-lancedb" in res.output

    res_json = runner.invoke(root_app, ["status", "--root", str(tmp_path), "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["server"]["reachable"] is True
    assert data["local"]["markdown_files"] == 1
    assert data["local"]["configured"] is True
