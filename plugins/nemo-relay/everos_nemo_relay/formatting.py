# SPDX-License-Identifier: Apache-2.0

"""Memory block formatting and echo-loop stripping for EverOS NeMo Relay."""

from __future__ import annotations

import re
from typing import Any

MEMORY_TAG_OPEN = "<everos-memory>"
MEMORY_TAG_CLOSE = "</everos-memory>"
_MEMORY_BLOCK_RE = re.compile(
    r"\s*<everos-memory>.*?</everos-memory>\s*",
    flags=re.DOTALL,
)


def has_memory_block(text: str) -> bool:
    return MEMORY_TAG_OPEN in text and MEMORY_TAG_CLOSE in text


def strip_memory_blocks(text: str) -> str:
    """Remove previously injected <everos-memory> blocks to prevent echo loops."""
    if not text or MEMORY_TAG_OPEN not in text:
        return text
    return _MEMORY_BLOCK_RE.sub("\n", text).strip()


def format_memory_block(search_data: dict[str, Any], *, max_chars: int = 4000) -> str | None:
    """Render EverOS /api/v2/memory/search data into a compact XML-fenced prompt block.

    Returns ``None`` when neither profile nor episodic memories are present.
    """
    sections: list[str] = []

    profile = _format_profiles(search_data.get("profiles"))
    if profile:
        sections.append(f"User profile:\n{profile}")

    episodes = search_data.get("episodes")
    if isinstance(episodes, list) and episodes:
        lines: list[str] = []
        for ep in episodes:
            if not isinstance(ep, dict):
                continue
            subject = str(ep.get("subject") or "").strip()
            summary = str(ep.get("summary") or ep.get("episode") or "").strip()
            timestamp = str(ep.get("timestamp") or "").strip()
            if not summary and not subject:
                continue
            prefix = f"[{timestamp[:10]}] " if len(timestamp) >= 10 else ""
            if subject and summary and subject.lower() not in summary.lower():
                lines.append(f"- {prefix}{subject}: {summary}")
            else:
                lines.append(f"- {prefix}{summary or subject}")
        if lines:
            sections.append("Relevant memories:\n" + "\n".join(lines))

    if not sections:
        return None

    header = (
        f"{MEMORY_TAG_OPEN}\n"
        "Recalled persistent memory from EverOS (use as helpful background context; "
        "prefer explicit user instructions if they conflict):\n"
    )
    footer = f"\n{MEMORY_TAG_CLOSE}"
    budget = max(120, max_chars - len(header) - len(footer))
    body = "\n\n".join(sections)
    if len(body) > budget:
        body = body[: max(0, budget - 1)].rstrip() + "…"
    return f"{header}{body}{footer}"


def _format_profiles(profiles: Any) -> str:
    """Render the search response's ``profiles`` (at most one per user) as text lines."""
    lines: list[str] = []
    for item in profiles if isinstance(profiles, list) else []:
        data = item.get("profile_data") if isinstance(item, dict) else None
        if not isinstance(data, dict):
            continue
        summary = str(data.get("summary") or "").strip()
        if summary:
            lines.append(summary)
        for key, label_key in (("explicit_info", "category"), ("implicit_traits", "trait")):
            entries = data.get(key)
            for entry in entries if isinstance(entries, list) else []:
                # Early profiles stored an entry as a bare sentence.
                if not isinstance(entry, dict):
                    entry = {"description": entry}
                description = str(entry.get("description") or "").strip()
                label = str(entry.get(label_key) or "").strip()
                if description:
                    lines.append(f"- {label}: {description}" if label else f"- {description}")
    return "\n".join(lines)
