"""Refresh the unified contributor avatar wall in README.md and README.zh-CN.md.

Combines three sources so the wall stays automatically up to date without losing
early contributors whose commits predated the repository's Git history cleanup:

1. GitHub REST ``/repos/{owner}/{repo}/contributors`` (live commit graph).
2. GitHub GraphQL merged pull requests (catches PR authors whose Git email is
   unlinked and recovers early pre-cleanup PR authors).
3. ``HISTORICAL_CONTRIBUTORS`` — early pre-cleanup contributors recovered from
   historical merged PRs and their pre-rewrite commits.

By default, updates both README files between ``<!-- contributors:start -->``
and ``<!-- contributors:end -->``. Pass ``--only-on-new`` in CI to avoid noisy
PRs when existing contributors merely swap ranks; a refresh is then triggered
only when at least one new contributor joins.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "EverMind-AI/EverOS"
DEFAULT_FILES = (
    Path("README.md"),
    Path("README.zh-CN.md"),
    Path("docs/readme/README.ja.md"),
    Path("docs/readme/README.ko.md"),
    Path("docs/readme/README.es.md"),
    Path("docs/readme/README.fr.md"),
    Path("docs/readme/README.pt.md"),
    Path("docs/readme/README.tr.md"),
    Path("docs/readme/README.ru.md"),
    Path("docs/readme/README.uk.md"),
)

START_MARKER = "<!-- contributors:start -->"
END_MARKER = "<!-- contributors:end -->"

# Early human contributors recovered from merged PRs and pre-cleanup commits
# before Git history was rewritten to purge large binary files. Keeping them
# here guarantees they are never dropped even if a future API query misses
# commit-only authors from pre-rewrite PRs.
HISTORICAL_CONTRIBUTORS: tuple[str, ...] = (
    "hylarucoder",
    "shallyan",
    "troyhua",
    "AI-J-IN",
    "deadpool66",
    "fatflowers",
    "kellyvv",
    "pazyork",
    "ww-k",
    "0xKT",
    "alwaysday1",
    "pazyorkcc",
)

IGNORED_LOGINS: frozenset[str] = frozenset(
    {
        "ghost",
        "web-flow",
    }
)

_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_EXISTING_HREF_RE = re.compile(r'href="https://github\.com/([^"/]+)"')

_MERGED_PRS_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: MERGED, first: 100, after: $cursor) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        author {
          __typename
          login
        }
      }
    }
  }
}
"""


def is_valid_human_login(login: str) -> bool:
    """Return True if *login* looks like a valid non-bot GitHub username."""
    if not login or login.endswith("[bot]"):
        return False
    if login.lower() in IGNORED_LOGINS:
        return False
    return bool(_LOGIN_RE.fullmatch(login))


def _resolve_token() -> str | None:
    for var in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(var, "").strip()
        if value:
            return value
    try:
        out = subprocess.check_output(
            ["gh", "auth", "token"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return out or None


def _api_request(
    url: str,
    *,
    token: str | None,
    payload: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, str]]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "EverOS-contributors-sync",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return body, resp_headers
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API {exc.code} for {url}: {detail[:300]}") from exc


def fetch_rest_contributors(
    repo: str,
    *,
    token: str | None,
) -> dict[str, tuple[str, int]]:
    """Fetch live human contributors from the GitHub REST contributors API."""
    counts: dict[str, tuple[str, int]] = {}
    url: str | None = f"https://api.github.com/repos/{repo}/contributors?per_page=100"

    while url:
        items, headers = _api_request(url, token=token)
        if not isinstance(items, list):
            raise RuntimeError(f"Unexpected REST contributors payload: {type(items)}")
        for item in items:
            if item.get("type") != "User":
                continue
            login = str(item.get("login", ""))
            if not is_valid_human_login(login):
                continue
            commits = int(item.get("contributions", 0))
            key = login.lower()
            prev_login, prev_commits = counts.get(key, (login, 0))
            counts[key] = (prev_login, prev_commits + commits)

        link_header = headers.get("link", "")
        match = _NEXT_LINK_RE.search(link_header)
        url = match.group(1) if match else None

    return counts


def fetch_merged_pr_authors(
    repo: str,
    *,
    token: str | None,
) -> dict[str, tuple[str, int]]:
    """Fetch human authors of all merged PRs via GitHub GraphQL API."""
    if not token:
        raise RuntimeError(
            "A GitHub token (GH_TOKEN, GITHUB_TOKEN, or `gh auth login`) is "
            "required to query merged pull requests via GraphQL."
        )
    owner, name = repo.split("/", 1)
    counts: dict[str, tuple[str, int]] = {}
    cursor: str | None = None

    while True:
        body, _ = _api_request(
            "https://api.github.com/graphql",
            token=token,
            payload={
                "query": _MERGED_PRS_QUERY,
                "variables": {"owner": owner, "name": name, "cursor": cursor},
            },
        )
        if body.get("errors"):
            raise RuntimeError(f"GitHub GraphQL error: {body['errors']}")

        prs = body["data"]["repository"]["pullRequests"]
        for node in prs.get("nodes") or []:
            author = node.get("author")
            if not author or author.get("__typename") != "User":
                continue
            login = str(author.get("login", ""))
            if not is_valid_human_login(login):
                continue
            key = login.lower()
            prev_login, prev_prs = counts.get(key, (login, 0))
            counts[key] = (prev_login, prev_prs + 1)

        page_info = prs["pageInfo"]
        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")

    return counts


def merge_contributors(
    rest_counts: dict[str, tuple[str, int]],
    pr_counts: dict[str, tuple[str, int]],
    historical: tuple[str, ...] = HISTORICAL_CONTRIBUTORS,
) -> list[str]:
    """Merge all sources into a deterministic, contribution-ranked login list."""
    canonical: dict[str, str] = {}
    scores: dict[str, tuple[int, int]] = {}

    def _register(login: str, *, prs: int = 0, commits: int = 0) -> None:
        if not is_valid_human_login(login):
            return
        key = login.lower()
        canonical.setdefault(key, login)
        prev_prs, prev_commits = scores.get(key, (0, 0))
        scores[key] = (prev_prs + prs, prev_commits + commits)

    for login, commits in rest_counts.values():
        _register(login, commits=commits)
    for login, prs in pr_counts.values():
        _register(login, prs=prs)
    for login in historical:
        _register(login)

    ordered_keys = sorted(
        canonical,
        key=lambda k: (-scores[k][0], -scores[k][1], k),
    )
    return [canonical[k] for k in ordered_keys]


def render_avatar_wall(logins: list[str]) -> str:
    """Render the unified 44px GitHub avatar wall enclosed in sync markers."""
    lines = [START_MARKER, "<p>"]
    for login in logins:
        escaped = html.escape(login, quote=True)
        lines.append(
            f'  <a href="https://github.com/{escaped}" title="{escaped}">'
            f'<img src="https://github.com/{escaped}.png?size=80" '
            f'width="44" height="44" alt="{escaped}"></a>'
        )
    lines.append("</p>")
    lines.append(END_MARKER)
    return "\n".join(lines)


def _locate_markers(text: str, path: Path) -> tuple[int, int]:
    start = text.find(START_MARKER)
    if start == -1:
        raise ValueError(f"{path}: missing {START_MARKER}")
    end = text.find(END_MARKER, start + len(START_MARKER))
    if end == -1:
        raise ValueError(f"{path}: missing {END_MARKER}")
    return start, end + len(END_MARKER)


def extract_existing_logins(text: str, path: Path) -> list[str]:
    """Extract GitHub logins currently listed inside the sync markers."""
    start, end = _locate_markers(text, path)
    block = text[start:end]
    return _EXISTING_HREF_RE.findall(block)


def replace_contributors_block(text: str, wall: str, path: Path) -> str:
    """Replace the marker-delimited contributor wall in *text*."""
    start, end = _locate_markers(text, path)
    return text[:start] + wall + text[end:]


def sync_files(
    paths: list[Path],
    logins: list[str],
    *,
    only_on_new: bool = False,
    check: bool = False,
) -> tuple[bool, list[str]]:
    """Sync *paths* with *logins*.

    Returns ``(changed, newly_added_logins)``.
    """
    existing_sets: list[set[str]] = []
    contents: dict[Path, str] = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        contents[path] = text
        existing_sets.append({u.lower() for u in extract_existing_logins(text, path)})

    # A login is considered newly added if any target README doesn't have it yet.
    common_existing = set.intersection(*existing_sets) if existing_sets else set()
    newly_added = [u for u in logins if u.lower() not in common_existing]

    if only_on_new and not newly_added:
        return False, []

    wall = render_avatar_wall(logins)
    changed = False
    for path, original in contents.items():
        updated = replace_contributors_block(original, wall, path)
        if updated != original:
            changed = True
            if not check:
                path.write_text(updated, encoding="utf-8")

    return changed, newly_added


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO),
        help=f"GitHub repository in owner/name form (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=list(DEFAULT_FILES),
        help="Markdown files containing contributor wall markers",
    )
    parser.add_argument(
        "--only-on-new",
        action="store_true",
        help="Skip rewriting files when no new contributor login was added",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether files would change without writing (exit 1 on drift)",
    )
    parser.add_argument(
        "--new-logins-out",
        type=Path,
        help="Optional path to write newly added logins (one per line)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    token = _resolve_token()

    rest_counts = fetch_rest_contributors(args.repo, token=token)
    pr_counts = fetch_merged_pr_authors(args.repo, token=token)
    logins = merge_contributors(rest_counts, pr_counts)

    changed, newly_added = sync_files(
        args.files,
        logins,
        only_on_new=args.only_on_new,
        check=args.check,
    )

    if args.new_logins_out is not None:
        args.new_logins_out.write_text(
            "\n".join(newly_added) + ("\n" if newly_added else ""),
            encoding="utf-8",
        )

    if args.only_on_new and not newly_added:
        print(f"No new contributors found ({len(logins)} total); skipping update.")
        return 0

    if not changed:
        print(f"Contributor wall already up to date ({len(logins)} contributors).")
        return 0

    if args.check:
        print(
            f"Contributor wall is out of date ({len(logins)} total, "
            f"{len(newly_added)} new)."
        )
        return 1

    added_note = f" (added: {', '.join(newly_added)})" if newly_added else ""
    print(f"Updated contributor wall ({len(logins)} contributors){added_note}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
