# SPDX-License-Identifier: Apache-2.0

"""Core stateful bridge connecting NeMo Relay lifecycle hooks to EverOS API v2."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .client import EverOSClient, EverOSClientError, now_ms
from .codec_utils import (
    extract_assistant_text_from_response,
    extract_last_user_query,
    inject_memory_into_request,
)
from .config import EverOSRelaySettings, sanitize_scope_id
from .formatting import format_memory_block, strip_memory_blocks

logger = logging.getLogger("everos_nemo_relay")

_MAX_TRACKED_SCOPES = 4096
_MAX_TRACKED_SESSIONS = 1024
_SESSION_HEADERS = (
    "x-everos-session-id",
    "x-dynamo-session-id",
    "x-nemo-relay-session-id",
    "x-session-id",
)
_USER_HEADERS = (
    "x-everos-user-id",
    "x-user-id",
)
_FLUSH_MARK_KEYWORDS = ("session.end", "session_end", "compaction", "compact")


@dataclass(slots=True)
class RecallResult:
    request: dict[str, Any]
    annotated_request: dict[str, Any] | None
    injected: bool
    episode_count: int = 0
    reason: str = "ok"


@dataclass(slots=True)
class _ScopeRecord:
    parent_uuid: str | None
    category: str
    name: str
    session_id: str | None
    user_id: str | None


@dataclass(slots=True)
class _PendingLlmCall:
    session_id: str
    user_id: str
    user_text: str
    started_ms: int


@dataclass(slots=True)
class _SessionState:
    recalled_once: bool = False
    last_user_sent: str = ""
    unsent_user: dict[str, Any] | None = None
    dirty_turns: int = 0
    has_unflushed: bool = False


class EverOSMemoryBridge:
    """Orchestrates fail-open recall injection and async ATOF turn capture for EverOS."""

    def __init__(
        self,
        settings: EverOSRelaySettings,
        *,
        client: EverOSClient | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or EverOSClient(settings)
        self._scopes: OrderedDict[str, _ScopeRecord] = OrderedDict()
        self._pending_llm: OrderedDict[str, _PendingLlmCall] = OrderedDict()
        self._sessions: OrderedDict[str, _SessionState] = OrderedDict()

    async def aclose(self) -> None:
        await self.client.aclose()

    # -- Read path: LLM request intercept ------------------------------------

    async def recall_and_inject(
        self,
        request: dict[str, Any],
        annotated: dict[str, Any] | None,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> RecallResult:
        """Recall memories from EverOS and inject them into the outbound LLM request.

        Always fails open: if EverOS is unreachable, times out, or returns no matches,
        the original request and annotation are returned unmodified.
        """
        recall_cfg = self.settings.recall
        if not recall_cfg.enabled:
            return RecallResult(request, annotated, injected=False, reason="disabled")

        query = extract_last_user_query(request, annotated)
        if len(query) < recall_cfg.min_query_chars:
            return RecallResult(request, annotated, injected=False, reason="query_too_short")

        resolved_session = self._resolve_request_session(request, annotated, session_id)
        resolved_user = self._resolve_request_user(request, annotated, user_id)
        session_state = self._get_session(resolved_session)

        if recall_cfg.inject_mode == "first_turn" and session_state.recalled_once:
            return RecallResult(request, annotated, injected=False, reason="already_recalled")

        try:
            data = await self.client.search(query, user_id=resolved_user)
        except EverOSClientError as exc:
            logger.warning("EverOS recall failed (fail-open): [%s] %s", exc.code, exc)
            return RecallResult(
                request, annotated, injected=False, reason=f"everos_error:{exc.code}"
            )
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - fail-open guard
            logger.warning("Unexpected EverOS recall error (fail-open): %s", exc)
            return RecallResult(request, annotated, injected=False, reason="unexpected_error")

        block = format_memory_block(data, max_chars=recall_cfg.max_context_chars)
        if not block:
            return RecallResult(request, annotated, injected=False, reason="no_memories")

        new_req, new_ann, changed = inject_memory_into_request(
            request,
            annotated,
            block,
            position=recall_cfg.inject_position,
        )
        if not changed:
            return RecallResult(request, annotated, injected=False, reason="already_injected")

        session_state.recalled_once = True
        episodes = data.get("episodes")
        ep_count = len(episodes) if isinstance(episodes, list) else 0
        return RecallResult(
            request=new_req,
            annotated_request=new_ann,
            injected=True,
            episode_count=ep_count,
            reason="injected",
        )

    # -- Write path: ATOF event subscriber -----------------------------------

    async def handle_event(self, event: dict[str, Any]) -> None:
        """Process one canonical ATOF scope or mark event and persist turns to EverOS."""
        if not self.settings.capture.enabled or not isinstance(event, dict):
            return

        kind = str(event.get("kind") or "")
        if kind == "scope":
            await self._handle_scope_event(event)
        elif kind == "mark":
            await self._handle_mark_event(event)

    async def _handle_scope_event(self, event: dict[str, Any]) -> None:
        scope_cat = str(event.get("scope_category") or "")
        category = str(event.get("category") or "")
        uuid = str(event.get("uuid") or "")
        parent_uuid = str(event.get("parent_uuid") or "") or None
        name = str(event.get("name") or "")
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}

        if scope_cat == "start":
            session_id = self._extract_session_from_event(event, metadata, parent_uuid)
            user_id = self._extract_user_from_event(metadata, parent_uuid)
            if uuid:
                self._remember_scope(
                    uuid,
                    _ScopeRecord(
                        parent_uuid=parent_uuid,
                        category=category,
                        name=name,
                        session_id=session_id,
                        user_id=user_id,
                    ),
                )
            if category == "llm" and uuid:
                user_text = self._extract_user_from_llm_start(event)
                self._pending_llm[uuid] = _PendingLlmCall(
                    session_id=session_id or parent_uuid or uuid,
                    user_id=user_id or self.settings.user_id,
                    user_text=user_text,
                    started_ms=now_ms(),
                )
                self._trim(self._pending_llm, _MAX_TRACKED_SCOPES)
            return

        if scope_cat == "end":
            if category == "llm" and uuid:
                pending = self._pending_llm.pop(uuid, None)
                if pending is not None:
                    await self._record_completed_llm_turn(pending, event)
            scope = self._scopes.pop(uuid, None) if uuid else None
            if (
                self.settings.capture.flush_on_session_end
                and category == "agent"
            ):
                session_id = (
                    (scope.session_id if scope else None)
                    or self._extract_session_from_event(event, metadata, parent_uuid)
                    or uuid
                )
                if session_id:
                    await self._flush_if_dirty(session_id)

    async def _handle_mark_event(self, event: dict[str, Any]) -> None:
        if not self.settings.capture.flush_on_session_end:
            return
        name = str(event.get("name") or "").lower()
        if not any(kw in name for kw in _FLUSH_MARK_KEYWORDS):
            return
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
        parent_uuid = str(event.get("parent_uuid") or "") or None
        session_id = self._extract_session_from_event(event, metadata, parent_uuid)
        if session_id:
            await self._flush_if_dirty(session_id)

    async def _record_completed_llm_turn(
        self,
        pending: _PendingLlmCall,
        end_event: dict[str, Any],
    ) -> None:
        assistant_text = self._extract_assistant_from_llm_end(end_event)
        session_state = self._get_session(pending.session_id)

        messages: list[dict[str, Any]] = []
        ts_start = pending.started_ms
        ts_end = max(ts_start + 1, now_ms())

        user_message: dict[str, Any] | None = None
        user_clean = strip_memory_blocks(pending.user_text).strip()
        if user_clean and user_clean != session_state.last_user_sent:
            user_message = {
                "sender_id": sanitize_scope_id(pending.user_id, self.settings.user_id),
                "role": "user",
                "timestamp": ts_start,
                "content": user_clean,
            }
            unsent = session_state.unsent_user
            if unsent is not None and unsent["content"] == user_clean:
                # EverOS derives message ids from the timestamp too, so repeating the message
                # as it was cannot store it twice if the failed add got through after all.
                user_message = unsent
            messages.append(user_message)
            session_state.last_user_sent = user_clean
            session_state.unsent_user = None

        if assistant_text:
            messages.append(
                {
                    "sender_id": self.settings.assistant_sender_id,
                    "role": "assistant",
                    "timestamp": ts_end,
                    "content": assistant_text,
                }
            )

        if not messages:
            return

        try:
            await self.client.add(pending.session_id, messages)
        except EverOSClientError as exc:
            logger.warning("EverOS capture add failed (non-fatal): [%s] %s", exc.code, exc)
            if user_message is not None and _may_succeed_later(exc.status):
                # Later LLM calls of this turn carry the same user message: let one deliver it.
                session_state.last_user_sent = ""
                session_state.unsent_user = user_message
            return
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - fail-open guard
            logger.warning("Unexpected EverOS capture add error (non-fatal): %s", exc)
            return

        session_state.has_unflushed = True
        session_state.dirty_turns += 1
        interval = self.settings.capture.flush_every_n_turns
        if interval > 0 and session_state.dirty_turns >= interval:
            await self._flush_if_dirty(pending.session_id)

    async def _flush_if_dirty(self, session_id: str) -> None:
        state = self._sessions.get(session_id)
        if state is None or not state.has_unflushed:
            return
        try:
            await self.client.flush(session_id)
        except EverOSClientError as exc:
            logger.warning("EverOS session flush failed (non-fatal): [%s] %s", exc.code, exc)
            return
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - fail-open guard
            logger.warning("Unexpected EverOS session flush error (non-fatal): %s", exc)
            return
        state.has_unflushed = False
        state.dirty_turns = 0

    # -- Helpers -------------------------------------------------------------

    def _get_session(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState()
            self._sessions[session_id] = state
            self._trim(self._sessions, _MAX_TRACKED_SESSIONS)
        else:
            self._sessions.move_to_end(session_id)
        return state

    def _remember_scope(self, uuid: str, record: _ScopeRecord) -> None:
        self._scopes[uuid] = record
        self._trim(self._scopes, _MAX_TRACKED_SCOPES)

    @staticmethod
    def _trim(mapping: OrderedDict[Any, Any], max_size: int) -> None:
        while len(mapping) > max_size:
            mapping.popitem(last=False)

    def _resolve_request_session(
        self,
        request: dict[str, Any],
        annotated: dict[str, Any] | None,
        explicit: str | None,
    ) -> str:
        if explicit:
            return sanitize_scope_id(explicit, "relay-default")
        header_val = _find_header(request.get("headers"), _SESSION_HEADERS)
        if header_val:
            return sanitize_scope_id(header_val, "relay-default")
        if isinstance(annotated, dict):
            meta = annotated.get("metadata")
            if isinstance(meta, dict) and isinstance(meta.get("session_id"), str):
                return sanitize_scope_id(meta["session_id"], "relay-default")
        return "relay-default"

    def _resolve_request_user(
        self,
        request: dict[str, Any],
        annotated: dict[str, Any] | None,
        explicit: str | None,
    ) -> str:
        if explicit:
            return sanitize_scope_id(explicit, self.settings.user_id)
        header_val = _find_header(request.get("headers"), _USER_HEADERS)
        if header_val:
            return sanitize_scope_id(header_val, self.settings.user_id)
        if isinstance(annotated, dict) and isinstance(annotated.get("user"), str):
            return sanitize_scope_id(annotated["user"], self.settings.user_id)
        return self.settings.user_id

    def _extract_session_from_event(
        self,
        event: dict[str, Any],
        metadata: dict[str, Any],
        parent_uuid: str | None,
    ) -> str | None:
        # Explicit HTTP session headers override Relay's generic standalone gateway fallback.
        data = event.get("data")
        header_val = (
            _find_header(data.get("headers"), _SESSION_HEADERS)
            if isinstance(data, dict)
            else None
        )
        if header_val:
            return sanitize_scope_id(header_val, "relay-session")
        for key in ("session_id", "session_instance_id"):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                return sanitize_scope_id(val, "relay-session")
        cur = parent_uuid
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            parent = self._scopes.get(cur)
            if parent is None:
                break
            if parent.session_id:
                return parent.session_id
            cur = parent.parent_uuid
        return None

    def _extract_user_from_event(
        self,
        metadata: dict[str, Any],
        parent_uuid: str | None,
    ) -> str | None:
        for key in ("user_id", "enduser.id"):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                return sanitize_scope_id(val, self.settings.user_id)
        cur = parent_uuid
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            parent = self._scopes.get(cur)
            if parent is None:
                break
            if parent.user_id:
                return parent.user_id
            cur = parent.parent_uuid
        return None

    @staticmethod
    def _extract_user_from_llm_start(event: dict[str, Any]) -> str:
        profile = event.get("category_profile")
        annotated = (
            profile.get("annotated_request")
            if isinstance(profile, dict) and isinstance(profile.get("annotated_request"), dict)
            else None
        )
        data = event.get("data")
        req = data if isinstance(data, dict) else {}
        return extract_last_user_query(req, annotated)

    @staticmethod
    def _extract_assistant_from_llm_end(event: dict[str, Any]) -> str:
        profile = event.get("category_profile")
        if isinstance(profile, dict):
            annotated_resp = profile.get("annotated_response")
            if isinstance(annotated_resp, dict):
                text = extract_assistant_text_from_response(annotated_resp)
                if text:
                    return text
        return extract_assistant_text_from_response(event.get("data"))


def _may_succeed_later(status: int) -> bool:
    """Whether a failed request is worth repeating; ``0`` means no HTTP answer at all."""
    return status in (0, 408, 409, 429) or status >= 500


def _find_header(headers: Any, names: tuple[str, ...]) -> str | None:
    if not isinstance(headers, dict):
        return None
    lower_map = {str(k).lower(): v for k, v in headers.items()}
    for name in names:
        val = lower_map.get(name)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val and isinstance(val[0], str) and val[0].strip():
            return val[0].strip()
    return None
