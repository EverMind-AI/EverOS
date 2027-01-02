"""Unit tests for entry marker parsing."""

from __future__ import annotations

from everos.infra.persistence.markdown import (
    find_entry,
    render_structured_entry,
    split_entries,
)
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


def test_section_value_span_covers_rendered_h3_headings_in_body() -> None:
    """Rendered H3 lines stay inside their section span and never hijack another."""
    content = (
        "Planning meeting\n"
        "### Action items\n"
        "Send the revised quote on Friday.\n"
        "### Summary\n"
        "Not the episode summary."
    )
    rendered = render_structured_entry(
        header="a",
        sections={"Summary": "Budget agreed.", "Content": content},
    )
    body = f"<!-- entry:a -->\n{rendered}\n<!-- /entry:a -->"

    summary_span = section_value_span(body, "a", "Summary")
    assert summary_span is not None
    assert body[summary_span[0] : summary_span[1]] == "Budget agreed."

    content_span = section_value_span(body, "a", "Content")
    assert content_span is not None
    raw_content = body[content_span[0] : content_span[1]]
    assert "Send the revised quote on Friday." in raw_content
    assert "Not the episode summary." in raw_content
