"""Unit tests for entry marker parsing."""

from __future__ import annotations

from everos.infra.persistence.markdown import find_entry, split_entries
from everos.infra.persistence.markdown._base.entries import section_value_span


def test_split_no_entries() -> None:
    assert split_entries("# heading\n\nbody.") == []


def test_split_single_entry() -> None:
    body = (
        "preamble\n"
        "<!-- entry:abc123 -->\n"
        "content here\n"
        "<!-- /entry:abc123 -->\n"
        "trailing\n"
    )
    entries = split_entries(body)
    assert len(entries) == 1
    e = entries[0]
    assert e.id == "abc123"
    assert e.body == "content here"
    # offsets should bracket the markers
    assert body[e.start : e.end].startswith("<!-- entry:abc123 -->")
    assert body[e.start : e.end].endswith("<!-- /entry:abc123 -->")


def test_split_multiple_entries() -> None:
    body = (
        "<!-- entry:e1 -->\nfirst\n<!-- /entry:e1 -->\n"
        "<!-- entry:e2 -->\nsecond\n<!-- /entry:e2 -->\n"
    )
    entries = split_entries(body)
    assert [e.id for e in entries] == ["e1", "e2"]
    assert entries[0].body == "first"
    assert entries[1].body == "second"


def test_split_unmatched_open() -> None:
    """Open without close → scan stops; preceding entries are still returned."""
    body = "<!-- entry:e1 -->\nok\n<!-- /entry:e1 -->\n<!-- entry:e2 -->\nno close\n"
    entries = split_entries(body)
    assert [e.id for e in entries] == ["e1"]


def test_split_mismatched_id() -> None:
    """Open id != close id → no match → scan stops at unterminated open."""
    body = "<!-- entry:e1 -->\ncontent\n<!-- /entry:other -->\n"
    entries = split_entries(body)
    assert entries == []


def test_split_id_with_underscore_and_hyphen() -> None:
    body = "<!-- entry:abc_def-123 -->\nx\n<!-- /entry:abc_def-123 -->\n"
    entries = split_entries(body)
    assert len(entries) == 1
    assert entries[0].id == "abc_def-123"


def test_split_offsets_consistent() -> None:
    body = "before\n<!-- entry:e1 -->\nx\n<!-- /entry:e1 -->\nafter\n"
    e = split_entries(body)[0]
    assert body[e.start : e.end] == "<!-- entry:e1 -->\nx\n<!-- /entry:e1 -->"


def test_find_entry_found() -> None:
    body = (
        "<!-- entry:a -->\nfirst\n<!-- /entry:a -->\n"
        "<!-- entry:b -->\nsecond\n<!-- /entry:b -->\n"
    )
    e = find_entry(body, "b")
    assert e is not None
    assert e.id == "b"
    assert e.body == "second"


def test_find_entry_not_found() -> None:
    body = "<!-- entry:a -->\nx\n<!-- /entry:a -->\n"
    assert find_entry(body, "missing") is None


def test_find_entry_open_without_close() -> None:
    body = "<!-- entry:a -->\nx\n"  # no close
    assert find_entry(body, "a") is None


def test_split_entry_body_no_internal_newline_stripping() -> None:
    """Internal blank lines preserved; only the *single* leading/trailing
    newline introduced by formatter is stripped."""
    body = "<!-- entry:e1 -->\nline1\n\nline3\n<!-- /entry:e1 -->\n"
    e = split_entries(body)[0]
    assert e.body == "line1\n\nline3"


# ── section_value_span ──────────────────────────────────────────────────


def test_section_value_span_covers_a_fenced_example() -> None:
    """The span is the value the parser reports, code fence and all."""
    body = (
        "<!-- entry:a -->\n### Summary\nreal\n"
        "```md\n### Summary\nexample\n```\n"
        "<!-- /entry:a -->"
    )
    span = section_value_span(body, "a", "Summary")
    assert span is not None
    value = "real\n```md\n### Summary\nexample\n```"
    assert body[span[0] : span[1]] == value
    found = find_entry(body, "a")
    assert found is not None
    assert found.as_structured().sections == {"Summary": value}


def test_section_value_span_stops_at_the_next_real_heading() -> None:
    body = (
        "<!-- entry:a -->\n### Summary\nreal\n"
        "~~~\n### Summary\nexample\n~~~\n\n"
        "### Body\nthe body\n<!-- /entry:a -->"
    )
    span = section_value_span(body, "a", "Summary")
    assert span is not None
    assert body[span[0] : span[1]] == "real\n~~~\n### Summary\nexample\n~~~"


# ── fenced examples of entry markers ────────────────────────────────────


def test_split_ignores_entry_markers_inside_a_closed_fence() -> None:
    body = (
        "```markdown\n"
        "<!-- entry:example -->\nexample\n<!-- /entry:example -->\n"
        "```\n"
        "<!-- entry:e1 -->\nreal\n<!-- /entry:e1 -->\n"
    )
    entries = split_entries(body)
    assert [e.id for e in entries] == ["e1"]
    assert entries[0].body == "real"
    assert find_entry(body, "example") is None


def test_split_keeps_real_entries_after_an_unclosed_marker_in_a_fence() -> None:
    """Showing how an entry opens must not hide every entry below the fence."""
    body = (
        "```markdown\n<!-- entry:format_example -->\n```\n"
        "<!-- entry:e1 -->\nfirst\n<!-- /entry:e1 -->\n"
        "<!-- entry:e2 -->\nsecond\n<!-- /entry:e2 -->\n"
    )
    assert [e.id for e in split_entries(body)] == ["e1", "e2"]


def test_find_entry_matches_the_real_entry_not_its_fenced_example() -> None:
    body = (
        "```md\n"
        "<!-- entry:e1 -->\n### Summary\nexample summary\n<!-- /entry:e1 -->\n"
        "```\n"
        "<!-- entry:e1 -->\n### Summary\nthe real summary\n<!-- /entry:e1 -->\n"
    )
    found = find_entry(body, "e1")
    assert found is not None
    assert found.as_structured().sections == {"Summary": "the real summary"}
    span = section_value_span(body, "e1", "Summary")
    assert span is not None
    assert body[span[0] : span[1]] == "the real summary"


def test_split_does_not_pair_a_stray_fence_across_entries() -> None:
    """A stray fence in one entry cannot hide later entries with closed fences."""
    texts = ["```py\nprint(1)", "plain", "```py\nprint(2)\n```", "plain 4"]
    body = "".join(
        f"<!-- entry:e{i} -->\n{text}\n<!-- /entry:e{i} -->\n"
        for i, text in enumerate(texts, 1)
    )
    assert [e.id for e in split_entries(body)] == ["e1", "e2", "e3", "e4"]
    for i in range(1, 5):
        found = find_entry(body, f"e{i}")
        assert found is not None and found.body == texts[i - 1]


def test_split_ignores_same_id_close_inside_a_fence_within_the_entry() -> None:
    """A complete fence inside an entry may show an example close of that entry."""
    body = (
        "<!-- entry:e1 -->\n"
        "```md\n<!-- /entry:e1 -->\n```\n"
        "real body\n"
        "<!-- /entry:e1 -->\n"
        "<!-- entry:e2 -->\nsecond\n<!-- /entry:e2 -->\n"
    )
    entries = split_entries(body)
    assert [(e.id, e.body) for e in entries] == [
        ("e1", "```md\n<!-- /entry:e1 -->\n```\nreal body"),
        ("e2", "second"),
    ]
    found = find_entry(body, "e1")
    assert found is not None and found.body == entries[0].body


def test_find_entry_recovers_after_an_unrelated_unterminated_entry() -> None:
    """find_entry skips an unterminated unrelated opener to reach later entries."""
    body = (
        "<!-- entry:draft -->\nunterminated draft\n\n"
        "<!-- entry:e1 -->\n### Summary\nthe real summary\n<!-- /entry:e1 -->\n"
    )
    found = find_entry(body, "e1")
    assert found is not None
    assert found.as_structured().sections == {"Summary": "the real summary"}
    span = section_value_span(body, "e1", "Summary")
    assert span is not None
    assert body[span[0] : span[1]] == "the real summary"
