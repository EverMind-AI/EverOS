"""Classify changed repository paths for GitHub Actions CI routing.

Fail-closed by design: only skip heavy core Python / Windows / Milvus jobs when
every changed file falls within an explicit non-core allowlist (documentation,
examples/demos, agent skills, isolated plugins, or non-core GitHub metadata).
Unknown paths, empty diffs, scheduled runs, and manual dispatches run the full
core suite.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

ZERO_SHA = "0" * 40

# Exact top-level documentation and repository metadata files that never affect
# core Python runtime, packaging, or integration behavior.
_NON_CORE_ROOT_FILES = frozenset(
    {
        "ACKNOWLEDGMENTS.md",
        "CHANGELOG.md",
        "CITATION.md",
        "CLAUDE.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "NOTICE",
        "QUICKSTART.md",
        "README.md",
        "README.zh-CN.md",
        "SECURITY.md",
        "server.json",
    }
)

# Directory prefixes whose files are isolated from the core Python runtime and
# wheel (plugins have dedicated per-plugin workflows and never import src/).
_NON_CORE_PREFIXES = (
    ".agents/",
    ".claude-plugin/",
    ".github/ISSUE_TEMPLATE/",
    "examples/",
    "plugins/",
    "skills/",
)

# Specific non-core files inside .github/.
_NON_CORE_GITHUB_PATTERNS = (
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

# Core paths whose changes can affect Milvus repository, search, API tiers, or
# dependency/CI behavior.
_MILVUS_PREFIXES = (
    "src/everos/config/",
    "src/everos/core/",
    "src/everos/entrypoints/api/",
    "src/everos/infra/",
    "src/everos/memory/",
    "src/everos/service/",
    "tests/fakes/",
    "tests/integration/test_tiers/",
)

_MILVUS_EXACT_OR_GLOBS = (
    ".github/workflows/ci.yml",
    "pyproject.toml",
    "scripts/ci_changes.py",
    "tests/conftest.py",
    "tests/e2e/conftest.py",
    "tests/e2e/test_get_endpoint_e2e.py",
    "tests/integration/test_milvus*",
    "tests/unit/test_infra/test_index_contract.py",
    "uv.lock",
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
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def is_non_core_path(raw_path: str) -> bool:
    """Return True only when ``raw_path`` is strictly outside core Python/CI."""
    path = _normalize(raw_path)
    if not path:
        return False

    if path in _NON_CORE_ROOT_FILES:
        return True

    if path.startswith("docs/"):
        return path not in _CORE_DOC_EXCEPTIONS

    if path.startswith("benchmarks/") and path.endswith(".md"):
        return True

    if path.startswith(_NON_CORE_PREFIXES):
        return True

    return any(fnmatch(path, pattern) for pattern in _NON_CORE_GITHUB_PATTERNS)


def is_milvus_relevant_path(raw_path: str) -> bool:
    """Return True when a core change can affect the Milvus integration suite."""
    path = _normalize(raw_path)
    if not path:
        return True

    if path.startswith(_MILVUS_PREFIXES):
        return True

    return any(fnmatch(path, pattern) for pattern in _MILVUS_EXACT_OR_GLOBS)


_DOC_CONTRACT_ROOT_EXCLUDES = frozenset(
    {"CHANGELOG.md", "CLAUDE.md", "AGENTS.md", "CONTRIBUTING.md"}
)


def is_doc_contract_path(raw_path: str) -> bool:
    """Return True when a non-core doc file is checked by fast doc contracts."""
    path = _normalize(raw_path)
    if not path.endswith(".md"):
        return False
    if "/" not in path:
        return path not in _DOC_CONTRACT_ROOT_EXCLUDES
    return path.startswith(("docs/", "examples/", "benchmarks/", "deploy/", "scripts/"))


def classify_changes(
    paths: Sequence[str],
    *,
    event: str,
    is_draft: bool = False,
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
    py313 = not is_pr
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
        check=True,
    )
    raw = proc.stdout.decode("utf-8", errors="surrogateescape")
    return [entry for entry in raw.split("\0") if entry]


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
        "--cwd",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    is_draft = str(args.draft).strip().lower() == "true"

    if args.event in {"schedule", "workflow_dispatch"} or (
        args.event == "pull_request" and is_draft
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

    plan = classify_changes(paths, event=args.event, is_draft=is_draft)

    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(plan.to_github_output())

    print(
        json.dumps(
            {
                "event": args.event,
                "draft": is_draft,
                "changed_count": len(paths),
                "plan": plan.to_dict(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
