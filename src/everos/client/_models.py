"""Typed result models and error type for the EverOS HTTP SDK.

The SDK speaks to EverOS's ``/api/v2/memory/*`` and ``/health`` endpoints and
returns lightweight dataclasses rather than leaking internal domain models
across the client boundary.
"""

from __future__ import annotations

import dataclasses
from typing import Any


class EverOSClientError(RuntimeError):
    """Raised when an EverOS HTTP call fails or returns an error envelope.

    Attributes:
        status_code: HTTP status returned by the server, or ``None`` for
            transport / connection errors.
        code: Structured EverOS error code when present in the JSON body.
        detail: Raw error body or transport reason.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        detail: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class AddResult:
    """Response from :meth:`EverOS.add` / :meth:`AsyncEverOS.add`.

    Attributes:
        session_id: Session identifier sent to EverOS (caller-supplied or
            auto-generated).
        status: ``"accumulated"``, ``"extracted"``, or ``"queued"`` (HTTP 202).
        message_count: Number of messages accepted in the request.
        pending: Queued batches pending for the session when ``status == "queued"``.
        request_id: Server-assigned request id when present.
        flush_status: Status returned by the follow-up ``/flush`` call when
            ``flush=True`` was passed; ``None`` otherwise.
        raw: Full decoded JSON payload returned by ``/api/v2/memory/add``.
    """

    session_id: str
    status: str
    message_count: int
    pending: int | None = None
    request_id: str | None = None
    flush_status: str | None = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class FlushResult:
    """Response from :meth:`EverOS.flush` / :meth:`AsyncEverOS.flush`."""

    session_id: str
    status: str
    pending: int | None = None
    request_id: str | None = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class SearchResult:
    """Response from :meth:`EverOS.search` / :meth:`AsyncEverOS.search`.

    Attributes:
        query: The query string sent to EverOS.
        episodes: User-scoped episode matches (each may contain nested
            ``atomic_facts``).
        profiles: Optional user profile list when ``include_profile=True``.
        agent_cases: Agent-scoped task case matches.
        agent_skills: Agent-scoped reusable skill matches.
        total_count: Total items returned across active tracks.
        request_id: Server-assigned request id when present.
        raw: Full decoded JSON payload returned by ``/api/v2/memory/search``.
    """

    query: str
    episodes: tuple[dict[str, Any], ...] = ()
    profiles: tuple[dict[str, Any], ...] = ()
    agent_cases: tuple[dict[str, Any], ...] = ()
    agent_skills: tuple[dict[str, Any], ...] = ()
    total_count: int = 0
    request_id: str | None = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """True when no memory items of any kind were returned."""
        return not (
            self.episodes or self.profiles or self.agent_cases or self.agent_skills
        )

    def format_context(self, *, max_items: int = 5) -> str:
        """Format recalled memories as compact plain text for prompt injection.

        Returns an empty string when there is nothing to inject.
        """
        sections: list[str] = []

        if self.profiles:
            profile_lines: list[str] = []
            for profile in self.profiles:
                data = profile.get("profile_data")
                if isinstance(data, dict) and data:
                    pairs = [
                        f"{k}: {v}" for k, v in data.items() if v not in (None, "")
                    ]
                    if pairs:
                        profile_lines.append("; ".join(pairs))
            if profile_lines:
                sections.append("User profile:\n- " + "\n- ".join(profile_lines))

        if self.episodes:
            ep_lines: list[str] = []
            for ep in self.episodes[:max_items]:
                summary = (
                    ep.get("summary") or ep.get("subject") or ep.get("episode") or ""
                )
                summary_text = str(summary).strip()
                if not summary_text:
                    continue
                ts = str(ep.get("timestamp") or "")[:10]
                prefix = f"[{ts}] " if ts else ""
                ep_lines.append(f"- {prefix}{summary_text}")
            if ep_lines:
                sections.append("Relevant memories:\n" + "\n".join(ep_lines))

        if self.agent_skills:
            skill_lines: list[str] = []
            for skill in self.agent_skills[:max_items]:
                name = str(skill.get("name") or "").strip()
                desc = str(skill.get("description") or "").strip()
                if name or desc:
                    skill_lines.append(f"- {name}: {desc}" if name else f"- {desc}")
            if skill_lines:
                sections.append("Reusable agent skills:\n" + "\n".join(skill_lines))

        if self.agent_cases:
            case_lines: list[str] = []
            for case in self.agent_cases[:max_items]:
                intent = str(case.get("task_intent") or "").strip()
                insight = str(
                    case.get("key_insight") or case.get("approach") or ""
                ).strip()
                if intent or insight:
                    line = (
                        f"{intent} — {insight}"
                        if intent and insight
                        else (intent or insight)
                    )
                    case_lines.append(f"- {line}")
            if case_lines:
                sections.append("Past agent cases:\n" + "\n".join(case_lines))

        return "\n\n".join(sections)


@dataclasses.dataclass(frozen=True)
class HealthSnapshot:
    """Response from :meth:`EverOS.health` / :meth:`AsyncEverOS.health`."""

    status: str
    version: str
    pid: int | None = None
    capabilities: dict[str, Any] = dataclasses.field(default_factory=dict)
    disabled_features: tuple[str, ...] = ()
    cascade: dict[str, Any] | None = None
    memorize_queue: dict[str, Any] | None = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)
