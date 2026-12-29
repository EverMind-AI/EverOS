"""Self-tests for ``scripts/ci_changes.py``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "ci_changes.py"


def _load_module():
    assert _SCRIPT_PATH.exists(), "CI change classifier script should exist"
    spec = importlib.util.spec_from_file_location("_ci_changes", _SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("paths", "expect_doc_contracts", "expect_memtrace"),
    [
        (["README.md", "README.zh-CN.md", "docs/readme/README.ja.md"], True, False),
        (["QUICKSTART.md"], True, False),
        (["docs/api.md", "docs/configuration.md"], True, False),
        (["benchmarks/README.md", "benchmarks/locomo.md"], True, False),
        (["examples/langfuse/README.md", "examples/langfuse/demo.py"], True, False),
        (["examples/memtrace/cli.py"], False, True),
        (["examples/memtrace/README.md", "examples/memtrace/cli.py"], True, True),
        (["skills/everos-memory/SKILL.md"], False, False),
        (
            [
                "plugins/hermes/everos/provider.py",
                "plugins/README.md",
                ".claude-plugin/marketplace.json",
                ".agents/plugins/marketplace.json",
                "server.json",
            ],
            False,
            False,
        ),
        (
            [
                ".github/ISSUE_TEMPLATE/bug_report.yml",
                ".github/workflows/plugin-hermes.yml",
                ".github/workflows/docs.yml",
                "CHANGELOG.md",
                "LICENSE",
            ],
            False,
            False,
        ),
    ],
)
def test_non_core_pull_requests_skip_heavy_core_jobs(
    paths: list[str],
    expect_doc_contracts: bool,
    expect_memtrace: bool,
) -> None:
    mod = _load_module()

    plan = mod.classify_changes(paths, event="pull_request", is_draft=False)

    assert plan.core is False
    assert plan.milvus is False
    assert plan.py313 is False
    assert plan.doc_contracts is expect_doc_contracts
    assert plan.memtrace is expect_memtrace


@pytest.mark.parametrize(
    ("paths", "expect_milvus"),
    [
        (["src/everos/client/_http.py"], False),
        (["src/everos/entrypoints/cli/main.py"], False),
        (["tests/unit/test_scripts/test_check_pr_title.py"], False),
        (["benchmarks/run.py"], False),
        (["benchmarks/configs/locomo.toml"], False),
        (["docs/openapi.json"], False),
        (["README.md", "src/everos/client/_http.py"], False),
        (["unknown_top_level_file.py"], False),
        (["src/everos/infra/vector/milvus.py"], True),
        (["src/everos/memory/search/hybrid.py"], True),
        (["src/everos/entrypoints/api/routes.py"], True),
        (["pyproject.toml"], True),
        (["uv.lock"], True),
        ([".github/workflows/ci.yml"], True),
        (["scripts/ci_changes.py"], True),
        (["tests/e2e/conftest.py"], True),
        (["tests/integration/test_milvus_remote.py"], True),
    ],
)
def test_core_pull_requests_route_core_and_milvus_precisely(
    paths: list[str],
    expect_milvus: bool,
) -> None:
    mod = _load_module()

    plan = mod.classify_changes(paths, event="pull_request", is_draft=False)

    assert plan.core is True
    assert plan.milvus is expect_milvus
    assert plan.py313 is False
    assert plan.doc_contracts is False
    assert plan.memtrace is False


def test_draft_pull_request_skips_heavy_jobs_even_for_core_changes() -> None:
    mod = _load_module()

    plan = mod.classify_changes(
        ["src/everos/infra/vector/milvus.py", "uv.lock"],
        event="pull_request",
        is_draft=True,
    )

    assert plan.core is False
    assert plan.milvus is False
    assert plan.py313 is False
    assert plan.doc_contracts is False
    assert plan.memtrace is False


def test_push_to_main_runs_full_matrix_for_core_and_skips_for_docs() -> None:
    mod = _load_module()

    core_push = mod.classify_changes(["src/everos/client/_http.py"], event="push")
    assert core_push.core is True
    assert core_push.milvus is True
    assert core_push.py313 is True

    docs_push = mod.classify_changes(["README.md", "docs/mcp.md"], event="push")
    assert docs_push.core is False
    assert docs_push.milvus is False
    assert docs_push.py313 is False
    assert docs_push.doc_contracts is True

    quickstart_push = mod.classify_changes(["QUICKSTART.md"], event="push")
    assert quickstart_push.core is False
    assert quickstart_push.doc_contracts is True


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_scheduled_and_manual_runs_always_exercise_full_matrix(event: str) -> None:
    mod = _load_module()

    plan = mod.classify_changes(["README.md"], event=event, is_draft=True)

    assert plan.core is True
    assert plan.milvus is True
    assert plan.py313 is True
    assert plan.doc_contracts is False
    assert plan.memtrace is False


def test_empty_diff_fails_closed_to_core_and_milvus() -> None:
    mod = _load_module()

    pr_plan = mod.classify_changes([], event="pull_request")
    assert pr_plan.core is True
    assert pr_plan.milvus is True
    assert pr_plan.py313 is False

    push_plan = mod.classify_changes([], event="push")
    assert push_plan.core is True
    assert push_plan.milvus is True
    assert push_plan.py313 is True


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_cli_git_diff_handles_non_ascii_paths_and_writes_github_output(
    tmp_path: Path,
) -> None:
    mod = _load_module()
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.email", "ci@example.com")
    _git(tmp_path, "config", "user.name", "CI Test")

    (tmp_path / "README.md").write_text("# EverOS\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-m", "init")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "résumé-guide.md").write_text("# Guide\n", encoding="utf-8")
    _git(tmp_path, "add", "docs/résumé-guide.md")
    _git(tmp_path, "commit", "-m", "docs: add guide")

    out_file = tmp_path / "github_output.txt"
    rc = mod.main(
        [
            "--event",
            "pull_request",
            "--draft",
            "false",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--cwd",
            str(tmp_path),
            "--github-output",
            str(out_file),
        ]
    )

    assert rc == 0
    lines = dict(
        line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines()
    )
    assert lines == {
        "core": "false",
        "milvus": "false",
        "py313": "false",
        "doc_contracts": "true",
        "memtrace": "false",
    }


def test_cli_zero_sha_push_fails_closed(tmp_path: Path) -> None:
    mod = _load_module()
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.email", "ci@example.com")
    _git(tmp_path, "config", "user.name", "CI Test")
    (tmp_path / "README.md").write_text("# EverOS\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-m", "init")

    out_file = tmp_path / "github_output.txt"
    rc = mod.main(
        [
            "--event",
            "push",
            "--base",
            "0" * 40,
            "--head",
            "HEAD",
            "--cwd",
            str(tmp_path),
            "--github-output",
            str(out_file),
        ]
    )

    assert rc == 0
    lines = dict(
        line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines()
    )
    assert lines["core"] == "true"
    assert lines["milvus"] == "true"
    assert lines["py313"] == "true"
