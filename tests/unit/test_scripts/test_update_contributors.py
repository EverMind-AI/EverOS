"""Unit tests for scripts/update_contributors.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[3] / "scripts" / "update_contributors.py"
)


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("update_contributors", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()


def test_is_valid_human_login_filters_bots_and_invalid_names() -> None:
    assert _MOD.is_valid_human_login("cyfyifanchen")
    assert _MOD.is_valid_human_login("Kendrick-Song")
    assert _MOD.is_valid_human_login("0xKT")
    assert not _MOD.is_valid_human_login("dependabot[bot]")
    assert not _MOD.is_valid_human_login("ghost")
    assert not _MOD.is_valid_human_login("web-flow")
    assert not _MOD.is_valid_human_login('bad"quote')
    assert not _MOD.is_valid_human_login("-leading-dash")
    assert not _MOD.is_valid_human_login("")


def test_merge_contributors_dedups_case_insensitively_and_ranks() -> None:
    rest = {
        "alice": ("Alice", 50),
        "bob": ("bob", 10),
    }
    prs = {
        "bob": ("Bob", 8),
        "alice": ("alice", 3),
        "charlie": ("Charlie", 4),
    }
    merged = _MOD.merge_contributors(
        rest,
        prs,
        historical=("ALICE", "early-dev", "dependabot[bot]"),
    )
    # Ranked by merged PR count desc, then REST commits desc, then login asc.
    assert merged == ["bob", "Charlie", "Alice", "early-dev"]


def test_sync_files_only_on_new_skips_rank_only_changes(tmp_path: Path) -> None:
    initial_wall = _MOD.render_avatar_wall(["alice", "bob"])
    doc = tmp_path / "README.md"
    doc.write_text(f"# Header\n\n{initial_wall}\n\nFooter\n", encoding="utf-8")

    # Same logins in swapped order -> skipped when only_on_new=True.
    changed, added = _MOD.sync_files([doc], ["bob", "alice"], only_on_new=True)
    assert not changed
    assert added == []
    assert _MOD.extract_existing_logins(doc.read_text(encoding="utf-8"), doc) == [
        "alice",
        "bob",
    ]

    # When only_on_new=False (reorder mode), the swap is applied.
    changed, added = _MOD.sync_files([doc], ["bob", "alice"], only_on_new=False)
    assert changed
    assert added == []
    assert _MOD.extract_existing_logins(doc.read_text(encoding="utf-8"), doc) == [
        "bob",
        "alice",
    ]


def test_sync_files_updates_when_new_contributor_joins(tmp_path: Path) -> None:
    wall = _MOD.render_avatar_wall(["alice", "bob"])
    en = tmp_path / "README.md"
    zh = tmp_path / "README.zh-CN.md"
    en.write_text(f"EN\n\n{wall}\n", encoding="utf-8")
    zh.write_text(f"ZH\n\n{wall}\n", encoding="utf-8")

    changed, added = _MOD.sync_files(
        [en, zh],
        ["bob", "charlie", "alice"],
        only_on_new=True,
    )
    assert changed
    assert added == ["charlie"]
    for path in (en, zh):
        assert _MOD.extract_existing_logins(path.read_text(encoding="utf-8"), path) == [
            "bob",
            "charlie",
            "alice",
        ]


def test_sync_files_check_mode_does_not_write(tmp_path: Path) -> None:
    wall = _MOD.render_avatar_wall(["alice"])
    doc = tmp_path / "README.md"
    original = f"Intro\n\n{wall}\n"
    doc.write_text(original, encoding="utf-8")

    changed, added = _MOD.sync_files([doc], ["alice", "bob"], check=True)
    assert changed
    assert added == ["bob"]
    assert doc.read_text(encoding="utf-8") == original


def test_replace_contributors_block_errors_without_markers(tmp_path: Path) -> None:
    doc = tmp_path / "README.md"
    with pytest.raises(ValueError, match="missing <!-- contributors:start -->"):
        _MOD.replace_contributors_block("no markers here", "<p></p>", doc)
