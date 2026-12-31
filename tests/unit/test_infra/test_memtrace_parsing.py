"""Unit tests for MemTrace markdown entry boundary parsing."""

from __future__ import annotations

from pathlib import Path

from everos.infra.memtrace.parsing import parse_memory_file


def _write_episode(root: Path, body: str) -> Path:
    path = (
        root
        / "default_app"
        / "default_project"
        / "users"
        / "alice"
        / "episodes"
        / "episode-2026-12-31.md"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nuser_id: alice\n---\n{body}", encoding="utf-8")
    return path


def test_unterminated_entry_does_not_swallow_following_entry(tmp_path: Path) -> None:
    path = _write_episode(
        tmp_path,
        """<!-- entry:ep_20261231_00000001 -->
**session_id**: sess-1
**timestamp**: 2026-12-31T10:00:00+00:00

### Subject
First episode

### Summary
First summary

<!-- entry:ep_20261231_00000002 -->
**session_id**: sess-2
**timestamp**: 2026-12-31T11:00:00+00:00

### Subject
Second episode

### Summary
Second summary
<!-- /entry:ep_20261231_00000002 -->
""",
    )

    snapshot = parse_memory_file(path, relative_to=tmp_path)

    assert len(snapshot.entries) == 2
    first, second = snapshot.entries
    assert first.entry_id == "ep_20261231_00000001"
    assert first.session_id == "sess-1"
    assert first.subject == "First episode"
    assert first.summary == "First summary"
    assert second.entry_id == "ep_20261231_00000002"
    assert second.session_id == "sess-2"
    assert second.subject == "Second episode"
    assert second.summary == "Second summary"


def test_mismatched_closing_marker_stops_at_next_open_marker(tmp_path: Path) -> None:
    path = _write_episode(
        tmp_path,
        """<!-- entry:ep_a -->
### Subject
Alpha
<!-- /entry:ep_wrong -->
<!-- entry:ep_b -->
### Subject
Beta
<!-- /entry:ep_b -->
""",
    )

    snapshot = parse_memory_file(path, relative_to=tmp_path)

    assert [entry.entry_id for entry in snapshot.entries] == ["ep_a", "ep_b"]
    assert snapshot.entries[0].subject == "Alpha\n<!-- /entry:ep_wrong -->"
    assert snapshot.entries[1].subject == "Beta"


def test_unterminated_entry_does_not_match_duplicate_id_closer(tmp_path: Path) -> None:
    path = _write_episode(
        tmp_path,
        """<!-- entry:ep_dup -->
**session_id**: sess-1

### Subject
First copy

<!-- entry:ep_dup -->
**session_id**: sess-2

### Subject
Second copy
<!-- /entry:ep_dup -->
""",
    )

    snapshot = parse_memory_file(path, relative_to=tmp_path)

    assert len(snapshot.entries) == 2
    assert snapshot.entries[0].session_id == "sess-1"
    assert snapshot.entries[0].subject == "First copy"
    assert snapshot.entries[1].session_id == "sess-2"
    assert snapshot.entries[1].subject == "Second copy"


def test_entry_id_with_regex_metacharacters_matches_literally(tmp_path: Path) -> None:
    path = _write_episode(
        tmp_path,
        """<!-- entry:ep.1 -->
### Subject
Dot entry
<!-- /entry:epX1 -->
<!-- entry:ep_2 -->
### Subject
Next entry
<!-- /entry:ep_2 -->
""",
    )

    snapshot = parse_memory_file(path, relative_to=tmp_path)

    assert [entry.entry_id for entry in snapshot.entries] == ["ep.1", "ep_2"]
    assert snapshot.entries[0].subject == "Dot entry\n<!-- /entry:epX1 -->"
    assert snapshot.entries[1].subject == "Next entry"


def test_single_unterminated_entry_reads_to_eof(tmp_path: Path) -> None:
    path = _write_episode(
        tmp_path,
        """<!-- entry:ep_only -->
**session_id**: sess-only

### Subject
Only entry

### Summary
Still parsed cleanly
""",
    )

    snapshot = parse_memory_file(path, relative_to=tmp_path)

    assert len(snapshot.entries) == 1
    assert snapshot.entries[0].entry_id == "ep_only"
    assert snapshot.entries[0].session_id == "sess-only"
    assert snapshot.entries[0].subject == "Only entry"
    assert snapshot.entries[0].summary == "Still parsed cleanly"
