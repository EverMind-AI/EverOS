"""Self-tests and repository isolation guards for ``scripts/ci_changes.py``."""

from __future__ import annotations

import importlib.util
import re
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
                ".claude/rules/language-policy.md",
                ".github/BRANCH_PROTECTION.md",
                ".github/ISSUE_TEMPLATE/bug_report.yml",
                ".github/workflows/plugin-hermes.yml",
                ".github/workflows/docs.yml",
                "CHANGELOG.md",
                "verification/memcell-delivery/MemCellDelivery.tla",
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
    ("paths", "expect_milvus", "expect_py313"),
    [
        # Core paths strictly isolated from Milvus and Python 3.13 PR triggers
        (["src/everos/client/_http.py"], False, False),
        (["tests/unit/test_client/test_sdk.py"], False, False),
        (["tests/unit/test_scripts/test_check_pr_title.py"], False, False),
        (["tests/unit/test_benchmark_config.py"], False, False),
        (["benchmarks/run.py"], False, False),
        (["benchmarks/configs/locomo.toml"], False, False),
        (["benchmarks/.env.example"], False, False),
        (["README.md", "src/everos/client/_http.py"], False, False),
        # Core paths that fail closed to Milvus on PRs
        (["unknown_top_level_file.py"], True, False),
        (["docs/openapi.json"], True, False),
        (["LICENSE"], True, False),
        (["NOTICE"], True, False),
        ([".agents/other.py"], True, False),
        ([".github/workflows/release.yml"], True, False),
        (["Makefile"], True, False),
        (["src/everos/__init__.py"], True, False),
        (["src/everos/component/tokenizer/nltk.py"], True, False),
        (["src/everos/component/embedding/factory.py"], True, False),
        (["src/everos/entrypoints/cli/commands/_backfill.py"], True, False),
        (["src/everos/entrypoints/api/routes.py"], True, False),
        (["src/everos/infra/vector/milvus.py"], True, False),
        (["src/everos/memory/search/hybrid.py"], True, False),
        (["tests/_dotenv_guard.py"], True, False),
        (["tests/conftest.py"], True, False),
        (["tests/e2e/conftest.py"], True, False),
        (["tests/fixtures/sample.json"], True, False),
        (["tests/helpers/ome.py"], True, False),
        (["tests/integration/test_milvus_remote.py"], True, False),
        # Dependency and CI routing files also trigger Python 3.13 on PRs
        (["pyproject.toml"], True, True),
        (["uv.lock"], True, True),
        ([".github/workflows/ci.yml"], True, True),
        (["scripts/ci_changes.py"], True, True),
    ],
)
def test_core_pull_requests_route_core_milvus_and_py313_precisely(
    paths: list[str],
    expect_milvus: bool,
    expect_py313: bool,
) -> None:
    mod = _load_module()

    plan = mod.classify_changes(paths, event="pull_request", is_draft=False)

    assert plan.core is True
    assert plan.milvus is expect_milvus
    assert plan.py313 is expect_py313
    assert plan.doc_contracts is False
    assert plan.memtrace is False


@pytest.mark.parametrize(
    "weird_path",
    [
        " README.md",
        "README.md ",
        "docs\\evil.py",
        "plugins\\evil.py",
        "docs/../src/everos/app.py",
        "../README.md",
    ],
)
def test_unsafe_or_tricky_paths_fail_closed(weird_path: str) -> None:
    mod = _load_module()

    plan = mod.classify_changes([weird_path], event="pull_request")

    assert plan.core is True
    assert plan.milvus is True


def test_draft_pull_request_skips_heavy_jobs_even_for_core_changes() -> None:
    mod = _load_module()

    plan = mod.classify_changes(
        ["src/everos/infra/vector/milvus.py", "uv.lock"],
        event="pull_request",
        is_draft=True,
        full_ci=True,
    )

    assert plan.core is False
    assert plan.milvus is False
    assert plan.py313 is False
    assert plan.doc_contracts is False
    assert plan.memtrace is False


def test_full_ci_label_forces_full_matrix_on_ready_pull_request() -> None:
    mod = _load_module()

    plan = mod.classify_changes(
        ["README.md"],
        event="pull_request",
        is_draft=False,
        full_ci=True,
    )

    assert plan.core is True
    assert plan.milvus is True
    assert plan.py313 is True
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


def test_only_memtrace_examples_are_imported_by_tests_and_src() -> None:
    """Guard against new tests importing non-core examples/plugins without CI wiring."""
    example_import_re = re.compile(
        r"^\s*(?:from|import)\s+examples\.([A-Za-z0-9_]+)", re.MULTILINE
    )
    plugin_import_re = re.compile(
        r"^\s*(?:from|import)\s+(?:plugins|skills)\b", re.MULTILINE
    )

    imported_examples: set[str] = set()
    for root_dir in (_REPO_ROOT / "src", _REPO_ROOT / "tests"):
        for py_file in root_dir.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            imported_examples.update(example_import_re.findall(text))
            assert not plugin_import_re.search(text), (
                f"{py_file.relative_to(_REPO_ROOT)} imports plugins/ or skills/"
            )

    assert imported_examples <= {"memtrace"}, (
        f"Unexpected examples imported by src/tests: {sorted(imported_examples)}; "
        "wire them into scripts/ci_changes.py and .github/workflows/ci.yml."
    )


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> str:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Test")
    (repo / "README.md").write_text("# EverOS\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


def test_cli_git_diff_handles_non_ascii_paths_and_writes_outputs(
    tmp_path: Path,
) -> None:
    mod = _load_module()
    base_sha = _init_repo(tmp_path)

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "résumé-guide.md").write_text("# Guide\n", encoding="utf-8")
    _git(tmp_path, "add", "docs/résumé-guide.md")
    _git(tmp_path, "commit", "-m", "docs: add guide")

    out_file = tmp_path / "github_output.txt"
    summary_file = tmp_path / "step_summary.md"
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
            "--step-summary",
            str(summary_file),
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
    summary = summary_file.read_text(encoding="utf-8")
    assert "### CI Change Routing" in summary
    assert "| `doc_contracts` | `true` |" in summary


def test_cli_rename_from_core_to_docs_still_triggers_core(tmp_path: Path) -> None:
    mod = _load_module()
    _init_repo(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "module.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "src/module.py")
    _git(tmp_path, "commit", "-m", "add core module")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")

    (tmp_path / "docs").mkdir()
    _git(tmp_path, "mv", "src/module.py", "docs/module.md")
    _git(tmp_path, "commit", "-m", "rename core to docs")

    out_file = tmp_path / "github_output.txt"
    rc = mod.main(
        [
            "--event",
            "pull_request",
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
    assert lines["core"] == "true"
    assert lines["milvus"] == "true"


def test_cli_unreachable_base_and_unrelated_histories_fail_closed(
    tmp_path: Path,
) -> None:
    mod = _load_module()
    _init_repo(tmp_path)

    # 1. Unreachable non-zero SHA
    out_missing = tmp_path / "out_missing.txt"
    rc = mod.main(
        [
            "--event",
            "push",
            "--base",
            "1" * 40,
            "--head",
            "HEAD",
            "--cwd",
            str(tmp_path),
            "--github-output",
            str(out_missing),
        ]
    )
    assert rc == 0
    lines = dict(
        line.split("=", 1)
        for line in out_missing.read_text(encoding="utf-8").splitlines()
    )
    assert lines["core"] == "true"
    assert lines["milvus"] == "true"
    assert lines["py313"] == "true"

    # 2. Unrelated histories (no merge base -> git diff base...head exits 128)
    main_sha = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "--orphan", "orphan-branch")
    (tmp_path / "README.md").write_text("# Orphan\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-m", "orphan commit")

    out_orphan = tmp_path / "out_orphan.txt"
    rc = mod.main(
        [
            "--event",
            "pull_request",
            "--base",
            main_sha,
            "--head",
            "HEAD",
            "--cwd",
            str(tmp_path),
            "--github-output",
            str(out_orphan),
        ]
    )
    assert rc == 0
    lines = dict(
        line.split("=", 1)
        for line in out_orphan.read_text(encoding="utf-8").splitlines()
    )
    assert lines["core"] == "true"
    assert lines["milvus"] == "true"


def test_cli_zero_sha_push_fails_closed(tmp_path: Path) -> None:
    mod = _load_module()
    _init_repo(tmp_path)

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
