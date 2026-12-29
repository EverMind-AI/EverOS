"""Classify changed repository paths for GitHub Actions CI routing.

Fail-closed by design:
- Heavy core Python / Windows jobs are skipped only when every changed file
  falls within an explicit non-core allowlist (documentation, examples/demos,
  agent skills, isolated plugins, or non-core repo metadata).
- Milvus 2.6 integration tests run for every core change except paths strictly
  isolated from the Milvus test suites (client SDK, benchmarks, script tests).
- Python 3.13 runs on core pushes to ``main``, PRs changing dependencies or CI
  routing, PRs carrying the ``full-ci`` label, nightly schedules, and manual
  dispatches.
- Unknown paths, empty/unresolvable diffs, git errors, and path-traversal or
  backslash edge cases always fail closed to the full core + Milvus suite.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

ZERO_SHA = "0" * 40

# Exact top-level documentation and repository metadata files that never affect
# core Python runtime, packaging, or integration behavior. (LICENSE and NOTICE
# are bundled into the wheel/sdist by Hatchling and intentionally stay core.)
_NON_CORE_ROOT_FILES = frozenset(
    {
        "ACKNOWLEDGMENTS.md",
        "CHANGELOG.md",
        "CITATION.md",
        "CLAUDE.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "QUICKSTART.md",
        "README.md",
        "README.zh-CN.md",
        "SECURITY.md",
        "server.json",
    }
)

# Directory prefixes whose files are isolated from the core Python runtime and
# wheel (most plugins have dedicated per-plugin workflows and none import src/).
_NON_CORE_PREFIXES = (
    ".agents/plugins/",
    ".claude/",
    ".claude-plugin/",
    ".github/ISSUE_TEMPLATE/",
    "examples/",
    "plugins/",
    "skills/",
    "verification/",
)

# Specific non-core files inside .github/.
_NON_CORE_GITHUB_PATTERNS = (
    ".github/BRANCH_PROTECTION.md",
    ".github/CODEOWNERS",
    ".github/PULL_REQUEST_TEMPLATE*",
    ".github/dependabot.yml",
    ".github/workflows/commits.yml",
    ".github/workflows/docs.yml",
    ".github/workflows/mcp-registry.yml",
    ".github/workflows/plugin-*.yml",
    ".github/workflows/release-mcp.yml",
    ".github/workflows/update-contributors.yml",
)

# Paths under docs/ that still affect runtime/contract verification.
_CORE_DOC_EXCEPTIONS = frozenset({"docs/openapi.json"})

# Core paths strictly isolated from the Milvus integration/e2e/contract suites
# (`test_milvus_remote`, `test_get_endpoint_e2e`, `test_tiers`,
# `test_index_contract`). Every other core path fails closed to `milvus=True`.
_MILVUS_EXEMPT_PREFIXES = (
    "benchmarks/",
    "src/everos/client/",
    "tests/unit/test_benchmark_",
    "tests/unit/test_client/",
    "tests/unit/test_memtrace_example/",
    "tests/unit/test_scripts/",
)

# Dependency and CI routing files that always exercise Python 3.13 even on PRs.
_PY313_PR_FILES = frozenset(
    {
        ".github/workflows/ci.yml",
        "pyproject.toml",
        "scripts/ci_changes.py",
        "uv.lock",
    }
)

# Top-level Markdown files excluded from test_documented_model_configs.py.
_DOC_CONTRACT_ROOT_EXCLUDES = frozenset(
    {"AGENTS.md", "CHANGELOG.md", "CLAUDE.md", "CONTRIBUTING.md"}
)


@dataclass(frozen=True)
class ChangePlan:
    """Routing decisions emitted to GitHub Actions."""

    core: bool
    milvus: bool
    py313: bool
    doc_contracts: bool
    memtrace: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "core": self.core,
            "milvus": self.milvus,
            "py313": self.py313,
            "doc_contracts": self.doc_contracts,
            "memtrace": self.memtrace,
        }

    def to_github_output(self) -> str:
        return "".join(
            f"{key}={'true' if value else 'false'}\n"
            for key, value in self.to_dict().items()
        )


def _normalize(path: str) -> str:
    """Normalize a POSIX git path without altering whitespace or backslashes."""
    cleaned = path
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _has_unsafe_path_syntax(path: str) -> bool:
    return not path or "\\" in path or ".." in path.split("/")


def is_non_core_path(raw_path: str) -> bool:
    """Return True only when ``raw_path`` is strictly outside core Python/CI."""
    path = _normalize(raw_path)
    if _has_unsafe_path_syntax(path):
        return False

    if path in _NON_CORE_ROOT_FILES:
        return True

    if path.startswith("docs/"):
        return path not in _CORE_DOC_EXCEPTIONS

    if path.startswith("benchmarks/") and path.endswith(".md"):
        return True

    if path.startswith(_NON_CORE_PREFIXES):
        return True

    return any(fnmatchcase(path, pattern) for pattern in _NON_CORE_GITHUB_PATTERNS)


def is_milvus_relevant_path(raw_path: str) -> bool:
    """Return True unless a core path is strictly isolated from Milvus suites."""
    path = _normalize(raw_path)
    if _has_unsafe_path_syntax(path):
        return True

    if is_non_core_path(path):
        return False

    return not path.startswith(_MILVUS_EXEMPT_PREFIXES)


def is_doc_contract_path(raw_path: str) -> bool:
    """Return True when a non-core doc file is checked by fast doc contracts."""
    path = _normalize(raw_path)
    if _has_unsafe_path_syntax(path) or not path.endswith(".md"):
        return False
    if "/" not in path:
        return path not in _DOC_CONTRACT_ROOT_EXCLUDES
    return path.startswith(("docs/", "examples/", "benchmarks/"))


def classify_changes(
    paths: Sequence[str],
    *,
    event: str,
    is_draft: bool = False,
    full_ci: bool = False,
) -> ChangePlan:
    """Compute CI job routing from changed paths and GitHub event metadata."""
    if event in {"schedule", "workflow_dispatch"}:
        return ChangePlan(
            core=True,
            milvus=True,
            py313=True,
            doc_contracts=False,
            memtrace=False,
        )

    if event == "pull_request" and is_draft:
        return ChangePlan(
            core=False,
            milvus=False,
            py313=False,
            doc_contracts=False,
            memtrace=False,
        )

    if event == "pull_request" and full_ci:
        return ChangePlan(
            core=True,
            milvus=True,
            py313=True,
            doc_contracts=False,
            memtrace=False,
        )

    normalized = [_normalize(p) for p in paths if _normalize(p)]
    if not normalized:
        # Fail closed when diff is empty or could not be enumerated.
        return ChangePlan(
            core=True,
            milvus=True,
            py313=(event != "pull_request"),
            doc_contracts=False,
            memtrace=False,
        )

    core = any(not is_non_core_path(p) for p in normalized)
    if not core:
        return ChangePlan(
            core=False,
            milvus=False,
            py313=False,
            doc_contracts=any(is_doc_contract_path(p) for p in normalized),
            memtrace=any(p.startswith("examples/memtrace/") for p in normalized),
        )

    is_pr = event == "pull_request"
    milvus = (not is_pr) or any(is_milvus_relevant_path(p) for p in normalized)
    py313 = (not is_pr) or any(p in _PY313_PR_FILES for p in normalized)
    return ChangePlan(
        core=True,
        milvus=milvus,
        py313=py313,
        doc_contracts=False,
        memtrace=False,
    )


def _git_commit_exists(ref: str, *, cwd: Path) -> bool:
    if not ref or ref == ZERO_SHA:
        return False
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def changed_files_from_git(
    *,
    event: str,
    base: str,
    head: str,
    cwd: Path,
) -> list[str] | None:
    """Return NUL-split changed paths from git, or None to trigger fail-closed."""
    if not _git_commit_exists(head, cwd=cwd):
        return None

    if event == "pull_request":
        if not _git_commit_exists(base, cwd=cwd):
            return None
        diff_spec = f"{base}...{head}"
    elif event == "push":
        if not _git_commit_exists(base, cwd=cwd):
            return None
        diff_spec = f"{base}..{head}"
    else:
        return None

    proc = subprocess.run(
        ["git", "diff", "-z", "--name-only", "--no-renames", diff_spec],
        cwd=cwd,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        print(
            f"ci_changes: git diff failed for {diff_spec!r} (rc={proc.returncode}): "
            f"{err}; failing closed.",
            file=sys.stderr,
        )
        return None
    raw = proc.stdout.decode("utf-8", errors="surrogateescape")
    return [entry for entry in raw.split("\0") if entry]


def format_step_summary(
    *,
    event: str,
    is_draft: bool,
    full_ci: bool,
    paths: Sequence[str],
    plan: ChangePlan,
) -> str:
    """Render a compact Markdown routing table for ``$GITHUB_STEP_SUMMARY``."""
    core_triggers = [p for p in paths if not is_non_core_path(p)]
    milvus_triggers = [p for p in paths if is_milvus_relevant_path(p)]
    event_meta = (
        f"`{event}` (draft=`{str(is_draft).lower()}`, full_ci=`{str(full_ci).lower()}`)"
    )
    lines = [
        "### CI Change Routing",
        "",
        "| Flag | Value |",
        "| --- | --- |",
        f"| Event | {event_meta} |",
        f"| Changed files | `{len(paths)}` |",
        f"| `core` | `{str(plan.core).lower()}` |",
        f"| `milvus` | `{str(plan.milvus).lower()}` |",
        f"| `py313` | `{str(plan.py313).lower()}` |",
        f"| `doc_contracts` | `{str(plan.doc_contracts).lower()}` |",
        f"| `memtrace` | `{str(plan.memtrace).lower()}` |",
    ]
    if core_triggers:
        sample = ", ".join(f"`{p}`" for p in core_triggers[:8])
        suffix = f" (+{len(core_triggers) - 8} more)" if len(core_triggers) > 8 else ""
        lines.extend(["", f"**Core triggers:** {sample}{suffix}"])
    if plan.milvus and milvus_triggers:
        sample = ", ".join(f"`{p}`" for p in milvus_triggers[:8])
        suffix = (
            f" (+{len(milvus_triggers) - 8} more)" if len(milvus_triggers) > 8 else ""
        )
        lines.extend(["", f"**Milvus triggers:** {sample}{suffix}"])
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event",
        required=True,
        help="GitHub event name (pull_request, push, schedule, workflow_dispatch)",
    )
    parser.add_argument(
        "--draft",
        default="false",
        help="Whether a pull_request is a draft ('true' or 'false')",
    )
    parser.add_argument(
        "--full-ci",
        default="false",
        help="Whether the full-ci PR label is present ('true' or 'false')",
    )
    parser.add_argument(
        "--base",
        default="",
        help=(
            "Base commit SHA or ref "
            "(PR base SHA / origin/<base_ref> or push before SHA)"
        ),
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Head commit SHA or ref (default: HEAD)",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Optional path to GitHub Actions $GITHUB_OUTPUT file",
    )
    parser.add_argument(
        "--step-summary",
        type=Path,
        default=None,
        help="Optional path to GitHub Actions $GITHUB_STEP_SUMMARY file",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    is_draft = str(args.draft).strip().lower() == "true"
    full_ci = str(args.full_ci).strip().lower() == "true"

    if args.event in {"schedule", "workflow_dispatch"} or (
        args.event == "pull_request" and (is_draft or full_ci)
    ):
        paths: list[str] = []
    else:
        resolved = changed_files_from_git(
            event=args.event,
            base=args.base,
            head=args.head,
            cwd=args.cwd,
        )
        if resolved is None:
            print(
                f"ci_changes: base={args.base!r} unavailable for event={args.event!r}; "
                "failing closed to full core checks.",
                file=sys.stderr,
            )
            paths = []
        else:
            paths = resolved

    plan = classify_changes(
        paths,
        event=args.event,
        is_draft=is_draft,
        full_ci=full_ci,
    )

    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(plan.to_github_output())

    summary_path = args.step_summary
    if summary_path is None:
        env_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if env_summary:
            summary_path = Path(env_summary)
    if summary_path is not None:
        with summary_path.open("a", encoding="utf-8") as fh:
            fh.write(
                format_step_summary(
                    event=args.event,
                    is_draft=is_draft,
                    full_ci=full_ci,
                    paths=paths,
                    plan=plan,
                )
            )

    print(
        json.dumps(
            {
                "event": args.event,
                "draft": is_draft,
                "full_ci": full_ci,
                "changed_count": len(paths),
                "plan": plan.to_dict(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
