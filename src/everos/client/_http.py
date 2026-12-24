"""Synchronous (:class:`EverOS`) and asynchronous (:class:`AsyncEverOS`) HTTP SDKs.

Both clients target EverOS's canonical ``/api/v2/memory/*`` and ``/health``
endpoints so the same code works against a local ``everos server start``
instance or a hosted deployment (passing ``api_key`` when required).

External usage::

    from everos import EverOS

    with EverOS(user_id="alice") as mem:
        mem.add("I prefer concise Rust examples and dark terminals.", flush=True)
        hits = mem.search("coding preferences")
        print(hits.format_context())
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from everos.core.utils.datetime import get_utc_now, to_timestamp_ms
from everos.core.utils.redact import collect_secrets, mask_secrets, redact_url

from ._models import (
    AddResult,
    EverOSClientError,
    FlushResult,
    HealthSnapshot,
    SearchResult,
)
from ._openai import wrap_openai

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_USER_ID = "default-user"
DEFAULT_TIMEOUT_SECONDS = 60.0

_NATIVE_CONTENT_TYPES = frozenset(
    {"text", "image", "audio", "doc", "pdf", "html", "email"}
)
_CONTENT_ITEM_KEYS = frozenset(
    {"type", "text", "uri", "base64", "ext", "name", "extras"}
)
_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,(?P<data>.+)$",
    re.DOTALL,
)
_AGENT_MEMORY_TYPES = frozenset({"agent_case", "agent_skill"})


def _msg_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dict/Mapping or a Pydantic/attribute object."""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _resolve_base_url(base_url: str | None) -> str:
    raw = base_url if base_url is not None else os.environ.get("EVEROS_BASE_URL")
    resolved = (raw or DEFAULT_BASE_URL).strip().rstrip("/")
    if not resolved:
        return DEFAULT_BASE_URL
    parts = urlsplit(resolved)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(
            f"base_url must be a valid http(s) URL, got {redact_url(resolved)!r}"
        )
    if parts.query or parts.fragment:
        raise ValueError(
            f"base_url must not contain query parameters or fragments, "
            f"got {redact_url(resolved)!r}"
        )
    return resolved


def _resolve_api_key(api_key: str | None) -> str | None:
    raw = api_key if api_key is not None else os.environ.get("EVEROS_API_KEY")
    cleaned = raw.strip() if raw else ""
    return cleaned or None


def _clean_optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _new_session_id() -> str:
    return f"sdk-{uuid.uuid4().hex[:12]}"


def _normalize_tool_calls(raw_tool_calls: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert OpenAI SDK objects or dicts into ``ToolCallDTO`` wire dicts."""
    normalized: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls):
        tc_id = str(_msg_get(tc, "id") or f"call_{idx}")
        tc_type = str(_msg_get(tc, "type") or "function")
        fn = _msg_get(tc, "function")
        if fn is not None:
            fn_name = str(_msg_get(fn, "name") or "")
            fn_args = _msg_get(fn, "arguments", "{}")
        else:
            custom = _msg_get(tc, "custom")
            if custom is not None:
                fn_name = str(_msg_get(custom, "name") or "")
                fn_args = _msg_get(custom, "input", "{}")
            else:
                fn_name = str(_msg_get(tc, "name") or "")
                fn_args = _msg_get(tc, "arguments", "{}")

        if fn_args is None:
            fn_args = "{}"
        elif not isinstance(fn_args, str):
            fn_args = json.dumps(fn_args, ensure_ascii=False)
        normalized.append(
            {
                "id": tc_id,
                "type": tc_type,
                "function": {"name": fn_name, "arguments": fn_args},
            }
        )
    return normalized


def _normalize_content_parts(
    parts: Sequence[Any], *, keep_blank_text: bool = False
) -> list[dict[str, Any]]:
    """Convert OpenAI or EverOS multipart content lists into ``ContentItemDTO``."""
    out: list[dict[str, Any]] = []
    for part in parts:
        part_type = _msg_get(part, "type")
        if not isinstance(part_type, str):
            continue

        if part_type == "text":
            text = _msg_get(part, "text")
            if isinstance(text, str) and (keep_blank_text or text.strip()):
                out.append({"type": "text", "text": text})
            continue

        if part_type == "image_url":
            img = _msg_get(part, "image_url")
            url = _msg_get(img, "url") if img is not None else _msg_get(part, "url")
            if isinstance(url, str) and url.strip():
                url_clean = url.strip()
                m = _DATA_URI_RE.match(url_clean)
                if m:
                    ext = m.group("mime").split("/", 1)[-1].split("+", 1)[0]
                    out.append({"type": "image", "base64": m.group("data"), "ext": ext})
                else:
                    out.append({"type": "image", "uri": url_clean})
            continue

        if part_type == "input_audio":
            audio = _msg_get(part, "input_audio")
            data = _msg_get(audio, "data") if audio is not None else None
            fmt = _msg_get(audio, "format") if audio is not None else None
            if isinstance(data, str) and data.strip():
                item: dict[str, Any] = {"type": "audio", "base64": data.strip()}
                if isinstance(fmt, str) and fmt.strip():
                    item["ext"] = fmt.strip()
                out.append(item)
            continue

        if part_type in _NATIVE_CONTENT_TYPES:
            native: dict[str, Any] = {"type": part_type}
            for key in _CONTENT_ITEM_KEYS:
                if key == "type":
                    continue
                val = _msg_get(part, key)
                if val is not None:
                    native[key] = val
            if len(native) > 1:
                out.append(native)
    return out


def _normalize_messages(
    content: str | Sequence[Any],
    *,
    default_user_id: str,
    default_agent_id: str | None,
    role: Literal["user", "assistant"],
    sender_name: str | None,
) -> list[dict[str, Any]]:
    """Turn a plain string or OpenAI-style message list into ``/memory/add`` items."""
    now_ms = to_timestamp_ms(get_utc_now())

    if isinstance(content, str):
        if role not in ("user", "assistant"):
            raise ValueError(
                f"string shorthand supports role='user' or 'assistant', got {role!r}; "
                "pass a message dict list with tool_call_id for 'tool' messages"
            )
        text = content.strip()
        if not text:
            raise ValueError("content must not be empty")
        sender = (
            default_user_id if role == "user" else (default_agent_id or "assistant")
        )
        item: dict[str, Any] = {
            "sender_id": sender,
            "role": role,
            "timestamp": now_ms,
            "content": text,
        }
        if sender_name:
            item["sender_name"] = sender_name
        return [item]

    items: list[dict[str, Any]] = []
    for idx, raw in enumerate(content):
        msg_role = str(_msg_get(raw, "role") or role)
        if msg_role in ("system", "developer"):
            continue
        if msg_role not in ("user", "assistant", "tool"):
            raise ValueError(
                f"unsupported message role {msg_role!r} at index {idx}; "
                "expected 'user', 'assistant', or 'tool'"
            )
        raw_tool_calls = _msg_get(raw, "tool_calls")
        tool_calls = (
            _normalize_tool_calls(raw_tool_calls)
            if isinstance(raw_tool_calls, Sequence)
            and not isinstance(raw_tool_calls, (str, bytes))
            and len(raw_tool_calls) > 0
            else None
        )
        tool_call_id = _msg_get(raw, "tool_call_id")
        if msg_role == "tool" and not tool_call_id:
            raise ValueError(
                f"tool message at index {idx} is missing required 'tool_call_id'"
            )

        raw_content = _msg_get(raw, "content")
        msg_content: str | list[dict[str, Any]]
        has_content: bool
        if isinstance(raw_content, str):
            msg_content = raw_content
            has_content = msg_role == "tool" or bool(raw_content.strip())
        elif isinstance(raw_content, Sequence) and not isinstance(
            raw_content, (bytes, bytearray)
        ):
            # Whitespace-only parts can be meaningful inside a user's text.
            # Continue skipping messages made entirely of blank text.
            keep_blanks = msg_role == "tool" or (
                msg_role == "user"
                and any(
                    _msg_get(part, "type") == "text"
                    and isinstance(text := _msg_get(part, "text"), str)
                    and text.strip()
                    for part in raw_content
                )
            )
            parts = _normalize_content_parts(raw_content, keep_blank_text=keep_blanks)
            msg_content = parts
            has_content = bool(parts)
        else:
            msg_content = ""
            has_content = False

        # Keep assistant rows carrying tool_calls (OpenAI sets content=None)
        # and linked tool result rows even when their text body is empty.
        if not has_content:
            if (msg_role == "assistant" and tool_calls is not None) or (
                msg_role == "tool" and tool_call_id
            ):
                msg_content = ""
            else:
                continue

        sender = _msg_get(raw, "sender_id")
        if not sender:
            sender = (
                default_user_id
                if msg_role == "user"
                else (default_agent_id or "assistant")
            )
        ts = _msg_get(raw, "timestamp")
        if ts is not None:
            ts_int = int(ts)
            if ts_int <= 0:
                raise ValueError(
                    f"timestamp at index {idx} must be a positive Unix epoch integer, "
                    f"got {ts!r}"
                )
        else:
            ts_int = now_ms + idx

        item = {
            "sender_id": str(sender),
            "role": msg_role,
            "timestamp": ts_int,
            "content": msg_content,
        }
        name = _msg_get(raw, "sender_name") or (
            sender_name if msg_role == "user" else None
        )
        if name:
            item["sender_name"] = str(name)
        if tool_calls is not None:
            item["tool_calls"] = tool_calls
        if tool_call_id is not None:
            item["tool_call_id"] = str(tool_call_id)
        items.append(item)

    if not items:
        raise ValueError("messages must contain at least one non-empty item")
    return items


def _resolve_owner(
    *,
    user_id: str | None,
    agent_id: str | None,
    default_user_id: str | None,
    default_agent_id: str | None,
    prefer_agent: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve ``user_id`` XOR ``agent_id`` for read/search calls."""
    clean_user = _clean_optional_id(user_id)
    clean_agent = _clean_optional_id(agent_id)
    if clean_user is not None and clean_agent is not None:
        raise ValueError("pass either user_id or agent_id, not both")
    if clean_user is not None:
        return clean_user, None
    if clean_agent is not None:
        return None, clean_agent
    if prefer_agent:
        if default_agent_id is not None:
            return None, default_agent_id
        raise ValueError(
            "agent_id is required for agent memory types ('agent_case', 'agent_skill')"
        )
    if default_user_id is not None:
        return default_user_id, None
    if default_agent_id is not None:
        return None, default_agent_id
    return DEFAULT_USER_ID, None


def _parse_json_response(
    response: httpx.Response, *, path: str, secrets: Sequence[str] = ()
) -> dict[str, Any]:
    """Decode JSON and convert non-2xx responses into :class:`EverOSClientError`."""
    body: Any
    try:
        body = response.json()
    except ValueError:
        body = response.text

    if not response.is_success:
        code: str | None = None
        message = f"EverOS {path} failed with HTTP {response.status_code}"
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                code = str(err["code"]) if err.get("code") is not None else None
                if err.get("message"):
                    message = f"{message}: {err['message']}"
            elif body.get("detail"):
                message = f"{message}: {body['detail']}"
        if secrets:
            message = mask_secrets(message, secrets)
        raise EverOSClientError(
            message,
            status_code=response.status_code,
            code=code,
            detail=body,
        )

    if not isinstance(body, dict):
        raise EverOSClientError(
            f"EverOS {path} returned unexpected non-object JSON payload",
            status_code=response.status_code,
            detail=body,
        )
    return body


def _to_add_result(
    session_id: str,
    payload: dict[str, Any],
    *,
    flush_status: str | None = None,
    flush_pending: int | None = None,
    flush_request_id: str | None = None,
) -> AddResult:
    data = payload.get("data")
    data_map = data if isinstance(data, dict) else {}
    add_pending = (
        int(data_map["pending"]) if data_map.get("pending") is not None else None
    )
    return AddResult(
        session_id=session_id,
        status=str(data_map.get("status", "unknown")),
        message_count=int(data_map.get("message_count", 0)),
        pending=flush_pending if flush_pending is not None else add_pending,
        request_id=(
            str(payload["request_id"])
            if payload.get("request_id") is not None
            else None
        ),
        flush_status=flush_status,
        flush_request_id=flush_request_id,
        raw=payload,
    )


def _flush_error(
    session_id: str, payload: dict[str, Any], exc: EverOSClientError
) -> EverOSClientError:
    """Keep the accepted add distinguishable from a failed follow-up flush."""
    added = _to_add_result(session_id, payload)
    state = "saved"
    if added.status == "queued":
        state = f"queued (request_id={added.request_id})"
    return EverOSClientError(
        f"Messages {state} under session {session_id!r}, "
        f"but follow-up flush failed: {exc}",
        status_code=exc.status_code,
        code=exc.code,
        detail=exc.detail,
        session_id=session_id,
        add_result=added,
    )


def _to_flush_result(session_id: str, payload: dict[str, Any]) -> FlushResult:
    data = payload.get("data")
    data_map = data if isinstance(data, dict) else {}
    return FlushResult(
        session_id=session_id,
        status=str(data_map.get("status", "unknown")),
        pending=(
            int(data_map["pending"]) if data_map.get("pending") is not None else None
        ),
        request_id=(
            str(payload["request_id"])
            if payload.get("request_id") is not None
            else None
        ),
        raw=payload,
    )


def _to_search_result(query: str, payload: dict[str, Any]) -> SearchResult:
    data = payload.get("data")
    data_map = data if isinstance(data, dict) else payload
    episodes = tuple(data_map.get("episodes") or ())
    profiles = tuple(data_map.get("profiles") or ())
    agent_cases = tuple(data_map.get("agent_cases") or ())
    agent_skills = tuple(data_map.get("agent_skills") or ())
    unprocessed = tuple(data_map.get("unprocessed_messages") or ())
    total_raw = data_map.get("total_count")
    total = (
        int(total_raw)
        if total_raw is not None
        else len(episodes) + len(profiles) + len(agent_cases) + len(agent_skills)
    )
    return SearchResult(
        query=query,
        episodes=episodes,
        profiles=profiles,
        agent_cases=agent_cases,
        agent_skills=agent_skills,
        unprocessed_messages=unprocessed,
        total_count=total,
        request_id=(
            str(payload["request_id"])
            if payload.get("request_id") is not None
            else None
        ),
        raw=payload,
    )


def _to_health_snapshot(payload: dict[str, Any]) -> HealthSnapshot:
    caps = payload.get("capabilities")
    cascade = payload.get("cascade")
    queue = payload.get("memorize_queue")
    resume = payload.get("resume")
    return HealthSnapshot(
        status=str(payload.get("status", "unknown")),
        version=str(payload.get("version", "unknown")),
        pid=int(payload["pid"]) if payload.get("pid") is not None else None,
        capabilities=dict(caps) if isinstance(caps, dict) else {},
        disabled_features=tuple(payload.get("disabled_features") or ()),
        cascade=dict(cascade) if isinstance(cascade, dict) else None,
        memorize_queue=dict(queue) if isinstance(queue, dict) else None,
        resume=dict(resume) if isinstance(resume, dict) else None,
        raw=payload,
    )


def _extract_profile(payload: dict[str, Any]) -> dict[str, Any] | None:
    data = payload.get("data")
    data_map = data if isinstance(data, dict) else payload
    items = data_map.get("profiles") or data_map.get("items") or ()
    if not items:
        return None
    first = items[0]
    if not isinstance(first, dict):
        return None
    profile_data = first.get("profile_data")
    if isinstance(profile_data, dict):
        return profile_data
    return first


class _ClientConfigMixin:
    """Shared request-building helpers for sync and async clients."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        app_id: str = "default",
        project_id: str = "default",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._base_url_explicit = base_url is not None
        self._base_url = _resolve_base_url(base_url)
        self._api_key = _resolve_api_key(api_key)
        self._user_id = _clean_optional_id(user_id)
        self._agent_id = _clean_optional_id(agent_id)
        self._app_id = app_id
        self._project_id = project_id
        self._timeout = timeout
        secrets = collect_secrets(self._base_url)
        if self._api_key:
            secrets.append(self._api_key)
        self._secrets: tuple[str, ...] = tuple(secrets)
        self._safe_base_url = redact_url(self._base_url)

    @property
    def base_url(self) -> str:
        """Resolved EverOS server base URL."""
        return self._base_url

    @property
    def safe_base_url(self) -> str:
        """Display-safe EverOS server base URL with any credentials redacted."""
        return self._safe_base_url

    def _transport_error(self, path: str, exc: Exception) -> EverOSClientError:
        masked_detail = mask_secrets(str(exc), self._secrets)
        if isinstance(exc, httpx.TimeoutException):
            return EverOSClientError(
                f"EverOS request timed out at {self._safe_base_url}{path}: "
                f"{masked_detail}",
                code="TIMEOUT",
                detail=masked_detail,
            )
        return EverOSClientError(
            f"Could not reach EverOS at {self._safe_base_url}{path}: {masked_detail}",
            code="TRANSPORT_ERROR",
            detail=masked_detail,
        )

    def _custom_request_target(
        self, http_client: httpx.Client | httpx.AsyncClient, path: str
    ) -> tuple[str, dict[str, Any]]:
        """Build URL and per-request kwargs for a caller-supplied ``httpx`` client."""
        client_base = str(http_client.base_url).rstrip("/")
        target = (
            f"{self._base_url}{path}"
            if (self._base_url_explicit or not client_base)
            else path
        )
        kwargs: dict[str, Any] = {}
        if self._api_key and "authorization" not in {
            k.lower() for k in http_client.headers
        }:
            kwargs["headers"] = {"Authorization": f"Bearer {self._api_key}"}
        return target, kwargs

    def _add_body(
        self,
        content: str | Sequence[Any],
        *,
        user_id: str | None,
        agent_id: str | None,
        session_id: str | None,
        role: Literal["user", "assistant"],
        sender_name: str | None,
        app_id: str | None,
        project_id: str | None,
        async_mode: bool,
        defer_extraction: bool,
    ) -> tuple[str, dict[str, Any]]:
        resolved_session = _clean_optional_id(session_id) or _new_session_id()
        resolved_user = _clean_optional_id(user_id) or self._user_id or DEFAULT_USER_ID
        resolved_agent = _clean_optional_id(agent_id) or self._agent_id
        messages = _normalize_messages(
            content,
            default_user_id=resolved_user,
            default_agent_id=resolved_agent,
            role=role,
            sender_name=sender_name,
        )
        body: dict[str, Any] = {
            "session_id": resolved_session,
            "app_id": app_id or self._app_id,
            "project_id": project_id or self._project_id,
            "messages": messages,
            "async_mode": async_mode,
            "defer_extraction": defer_extraction,
        }
        return resolved_session, body

    def _flush_body(
        self,
        session_id: str,
        *,
        app_id: str | None,
        project_id: str | None,
    ) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "app_id": app_id or self._app_id,
            "project_id": project_id or self._project_id,
        }

    def _search_body(
        self,
        query: str,
        *,
        user_id: str | None,
        agent_id: str | None,
        method: str,
        top_k: int,
        include_profile: bool,
        agent_memory_type: str | None,
        min_score: float | None,
        radius: float | None,
        enable_llm_rerank: bool,
        filters: Mapping[str, Any] | None,
        app_id: str | None,
        project_id: str | None,
    ) -> dict[str, Any]:
        if not query.strip():
            raise ValueError("query must not be empty")
        owner_user, owner_agent = _resolve_owner(
            user_id=user_id,
            agent_id=agent_id,
            default_user_id=self._user_id,
            default_agent_id=self._agent_id,
            prefer_agent=agent_memory_type is not None,
        )
        body: dict[str, Any] = {
            "query": query,
            "method": method,
            "top_k": top_k,
            "include_profile": include_profile,
            "enable_llm_rerank": enable_llm_rerank,
            "app_id": app_id or self._app_id,
            "project_id": project_id or self._project_id,
        }
        if owner_user is not None:
            body["user_id"] = owner_user
        else:
            body["agent_id"] = owner_agent
        if agent_memory_type is not None:
            body["agent_memory_type"] = agent_memory_type
        if min_score is not None:
            body["min_score"] = min_score
        if radius is not None:
            body["radius"] = radius
        if filters is not None:
            body["filters"] = dict(filters)
        return body

    def _get_body(
        self,
        *,
        memory_type: str | None,
        user_id: str | None,
        agent_id: str | None,
        page: int,
        page_size: int,
        sort_by: str,
        sort_order: str,
        filters: Mapping[str, Any] | None,
        app_id: str | None,
        project_id: str | None,
    ) -> dict[str, Any]:
        prefer_agent = memory_type in _AGENT_MEMORY_TYPES
        owner_user, owner_agent = _resolve_owner(
            user_id=user_id,
            agent_id=agent_id,
            default_user_id=self._user_id,
            default_agent_id=self._agent_id,
            prefer_agent=prefer_agent,
        )
        resolved_type = memory_type or (
            "agent_case" if owner_agent is not None else "episode"
        )
        body: dict[str, Any] = {
            "memory_type": resolved_type,
            "page": page,
            "page_size": page_size,
            "sort_by": sort_by,
            "sort_order": sort_order,
            "app_id": app_id or self._app_id,
            "project_id": project_id or self._project_id,
        }
        if owner_user is not None:
            body["user_id"] = owner_user
        else:
            body["agent_id"] = owner_agent
        if filters is not None:
            body["filters"] = dict(filters)
        return body

    def _delete_body(
        self,
        *,
        user_id: str | None,
        agent_id: str | None,
        session_id: str | None,
        app_id: str | None,
        project_id: str | None,
    ) -> dict[str, Any]:
        clean_user = _clean_optional_id(user_id)
        clean_agent = _clean_optional_id(agent_id)
        clean_session = _clean_optional_id(session_id)
        if clean_user is not None and clean_agent is not None:
            raise ValueError("pass either user_id or agent_id, not both")
        if clean_user is None and clean_agent is None and clean_session is None:
            raise ValueError("pass at least one of user_id, agent_id, or session_id")
        body: dict[str, Any] = {
            "app_id": app_id or self._app_id,
            "project_id": project_id or self._project_id,
        }
        if clean_user is not None:
            body["user_id"] = clean_user
        if clean_agent is not None:
            body["agent_id"] = clean_agent
        if clean_session is not None:
            body["session_id"] = clean_session
        return body


class EverOS(_ClientConfigMixin):
    """Synchronous Python SDK for EverOS.

    Args:
        base_url: EverOS server URL (defaults to ``EVEROS_BASE_URL`` or
            ``http://127.0.0.1:8000``).
        api_key: Optional Bearer token (defaults to ``EVEROS_API_KEY``).
        user_id: Default ``user_id`` used when a call omits it.
        agent_id: Default ``agent_id`` used for agent-memory calls.
        app_id: Default application namespace (``"default"``).
        project_id: Default project namespace (``"default"``).
        timeout: Per-request HTTP timeout in seconds (default ``60.0``).
        http_client: Optional pre-built ``httpx.Client`` (caller owns its
            lifecycle).
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        app_id: str = "default",
        project_id: str = "default",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            user_id=user_id,
            agent_id=agent_id,
            app_id=app_id,
            project_id=project_id,
            timeout=timeout,
        )
        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
            client_base = str(http_client.base_url).rstrip("/")
            if not self._base_url_explicit and client_base:
                self._safe_base_url = redact_url(client_base)
        else:
            self._client = httpx.Client(
                base_url=self._base_url,
                headers=_build_headers(self._api_key),
                timeout=self._timeout,
            )

    def close(self) -> None:
        """Close the underlying ``httpx.Client`` if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> EverOS:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _request(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            if self._owns_client:
                response = self._client.request(method, path, json=json_body)
            else:
                target, extra = self._custom_request_target(self._client, path)
                response = self._client.request(method, target, json=json_body, **extra)
        except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError) as exc:
            raise self._transport_error(path, exc) from exc
        return _parse_json_response(response, path=path, secrets=self._secrets)

    def health(self) -> HealthSnapshot:
        """Fetch server liveness, capabilities, and cascade readiness."""
        return _to_health_snapshot(self._request("GET", "/health"))

    def add(
        self,
        content: str | Sequence[Any],
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        role: Literal["user", "assistant"] = "user",
        sender_name: str | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
        flush: bool = False,
        async_mode: bool = False,
        defer_extraction: bool = False,
    ) -> AddResult:
        """Save a string note or OpenAI-style message list to EverOS."""
        resolved_session, body = self._add_body(
            content,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            role=role,
            sender_name=sender_name,
            app_id=app_id,
            project_id=project_id,
            async_mode=async_mode,
            defer_extraction=defer_extraction,
        )
        payload = self._request("POST", "/api/v2/memory/add", json_body=body)
        flush_status: str | None = None
        flush_pending: int | None = None
        flush_request_id: str | None = None
        if flush:
            try:
                flushed = self.flush(
                    resolved_session, app_id=app_id, project_id=project_id
                )
            except EverOSClientError as exc:
                raise _flush_error(resolved_session, payload, exc) from exc
            flush_status = flushed.status
            flush_pending = flushed.pending
            flush_request_id = flushed.request_id
        return _to_add_result(
            resolved_session,
            payload,
            flush_status=flush_status,
            flush_pending=flush_pending,
            flush_request_id=flush_request_id,
        )

    def flush(
        self,
        session_id: str,
        *,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> FlushResult:
        """Force boundary detection and extraction for an open session buffer."""
        body = self._flush_body(session_id, app_id=app_id, project_id=project_id)
        payload = self._request("POST", "/api/v2/memory/flush", json_body=body)
        return _to_flush_result(session_id, payload)

    def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        method: str = "hybrid",
        top_k: int = 10,
        include_profile: bool = False,
        agent_memory_type: str | None = None,
        min_score: float | None = None,
        radius: float | None = None,
        enable_llm_rerank: bool = False,
        filters: Mapping[str, Any] | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> SearchResult:
        """Search stored user or agent memories."""
        body = self._search_body(
            query,
            user_id=user_id,
            agent_id=agent_id,
            method=method,
            top_k=top_k,
            include_profile=include_profile,
            agent_memory_type=agent_memory_type,
            min_score=min_score,
            radius=radius,
            enable_llm_rerank=enable_llm_rerank,
            filters=filters,
            app_id=app_id,
            project_id=project_id,
        )
        payload = self._request("POST", "/api/v2/memory/search", json_body=body)
        return _to_search_result(query, payload)

    def get(
        self,
        *,
        memory_type: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "timestamp",
        sort_order: str = "desc",
        filters: Mapping[str, Any] | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """List stored memories with pagination."""
        body = self._get_body(
            memory_type=memory_type,
            user_id=user_id,
            agent_id=agent_id,
            page=page,
            page_size=page_size,
            sort_by=sort_by,
            sort_order=sort_order,
            filters=filters,
            app_id=app_id,
            project_id=project_id,
        )
        return self._request("POST", "/api/v2/memory/get", json_body=body)

    def profile(
        self,
        *,
        user_id: str | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the latest evolved user profile, or ``None`` if absent."""
        payload = self.get(
            memory_type="profile",
            user_id=_clean_optional_id(user_id) or self._user_id or DEFAULT_USER_ID,
            page=1,
            page_size=1,
            sort_by="updated_at",
            app_id=app_id,
            project_id=project_id,
        )
        return _extract_profile(payload)

    def delete(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete memories by user, agent, and/or session scope."""
        body = self._delete_body(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            app_id=app_id,
            project_id=project_id,
        )
        return self._request("POST", "/api/v2/memory/delete", json_body=body)

    def wrap_openai(
        self,
        openai_client: Any,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        recall_limit: int = 5,
        method: str = "hybrid",
        include_profile: bool = True,
        auto_memorize: bool = True,
        flush: bool = False,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> Any:
        """Wrap an OpenAI-compatible client with automatic recall & capture."""
        return wrap_openai(
            openai_client,
            self,
            user_id=_clean_optional_id(user_id) or self._user_id or DEFAULT_USER_ID,
            session_id=session_id,
            recall_limit=recall_limit,
            method=method,
            include_profile=include_profile,
            auto_memorize=auto_memorize,
            flush=flush,
            app_id=app_id or self._app_id,
            project_id=project_id or self._project_id,
        )


class AsyncEverOS(_ClientConfigMixin):
    """Asynchronous Python SDK for EverOS."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        app_id: str = "default",
        project_id: str = "default",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            user_id=user_id,
            agent_id=agent_id,
            app_id=app_id,
            project_id=project_id,
            timeout=timeout,
        )
        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
            client_base = str(http_client.base_url).rstrip("/")
            if not self._base_url_explicit and client_base:
                self._safe_base_url = redact_url(client_base)
        else:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=_build_headers(self._api_key),
                timeout=self._timeout,
            )

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> AsyncEverOS:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _request(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            if self._owns_client:
                response = await self._client.request(method, path, json=json_body)
            else:
                target, extra = self._custom_request_target(self._client, path)
                response = await self._client.request(
                    method, target, json=json_body, **extra
                )
        except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError) as exc:
            raise self._transport_error(path, exc) from exc
        return _parse_json_response(response, path=path, secrets=self._secrets)

    async def health(self) -> HealthSnapshot:
        """Fetch server liveness, capabilities, and cascade readiness."""
        return _to_health_snapshot(await self._request("GET", "/health"))

    async def add(
        self,
        content: str | Sequence[Any],
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        role: Literal["user", "assistant"] = "user",
        sender_name: str | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
        flush: bool = False,
        async_mode: bool = False,
        defer_extraction: bool = False,
    ) -> AddResult:
        """Save a string note or OpenAI-style message list to EverOS."""
        resolved_session, body = self._add_body(
            content,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            role=role,
            sender_name=sender_name,
            app_id=app_id,
            project_id=project_id,
            async_mode=async_mode,
            defer_extraction=defer_extraction,
        )
        payload = await self._request("POST", "/api/v2/memory/add", json_body=body)
        flush_status: str | None = None
        flush_pending: int | None = None
        flush_request_id: str | None = None
        if flush:
            try:
                flushed = await self.flush(
                    resolved_session, app_id=app_id, project_id=project_id
                )
            except EverOSClientError as exc:
                raise _flush_error(resolved_session, payload, exc) from exc
            flush_status = flushed.status
            flush_pending = flushed.pending
            flush_request_id = flushed.request_id
        return _to_add_result(
            resolved_session,
            payload,
            flush_status=flush_status,
            flush_pending=flush_pending,
            flush_request_id=flush_request_id,
        )

    async def flush(
        self,
        session_id: str,
        *,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> FlushResult:
        """Force boundary detection and extraction for an open session buffer."""
        body = self._flush_body(session_id, app_id=app_id, project_id=project_id)
        payload = await self._request("POST", "/api/v2/memory/flush", json_body=body)
        return _to_flush_result(session_id, payload)

    async def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        method: str = "hybrid",
        top_k: int = 10,
        include_profile: bool = False,
        agent_memory_type: str | None = None,
        min_score: float | None = None,
        radius: float | None = None,
        enable_llm_rerank: bool = False,
        filters: Mapping[str, Any] | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> SearchResult:
        """Search stored user or agent memories."""
        body = self._search_body(
            query,
            user_id=user_id,
            agent_id=agent_id,
            method=method,
            top_k=top_k,
            include_profile=include_profile,
            agent_memory_type=agent_memory_type,
            min_score=min_score,
            radius=radius,
            enable_llm_rerank=enable_llm_rerank,
            filters=filters,
            app_id=app_id,
            project_id=project_id,
        )
        payload = await self._request("POST", "/api/v2/memory/search", json_body=body)
        return _to_search_result(query, payload)

    async def get(
        self,
        *,
        memory_type: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "timestamp",
        sort_order: str = "desc",
        filters: Mapping[str, Any] | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """List stored memories with pagination."""
        body = self._get_body(
            memory_type=memory_type,
            user_id=user_id,
            agent_id=agent_id,
            page=page,
            page_size=page_size,
            sort_by=sort_by,
            sort_order=sort_order,
            filters=filters,
            app_id=app_id,
            project_id=project_id,
        )
        return await self._request("POST", "/api/v2/memory/get", json_body=body)

    async def profile(
        self,
        *,
        user_id: str | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the latest evolved user profile, or ``None`` if absent."""
        payload = await self.get(
            memory_type="profile",
            user_id=_clean_optional_id(user_id) or self._user_id or DEFAULT_USER_ID,
            page=1,
            page_size=1,
            sort_by="updated_at",
            app_id=app_id,
            project_id=project_id,
        )
        return _extract_profile(payload)

    async def delete(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete memories by user, agent, and/or session scope."""
        body = self._delete_body(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            app_id=app_id,
            project_id=project_id,
        )
        return await self._request("POST", "/api/v2/memory/delete", json_body=body)

    def wrap_openai(
        self,
        openai_client: Any,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        recall_limit: int = 5,
        method: str = "hybrid",
        include_profile: bool = True,
        auto_memorize: bool = True,
        flush: bool = False,
        app_id: str | None = None,
        project_id: str | None = None,
    ) -> Any:
        """Wrap an ``AsyncOpenAI``-compatible client with automatic recall & capture."""
        return wrap_openai(
            openai_client,
            self,
            user_id=_clean_optional_id(user_id) or self._user_id or DEFAULT_USER_ID,
            session_id=session_id,
            recall_limit=recall_limit,
            method=method,
            include_profile=include_profile,
            auto_memorize=auto_memorize,
            flush=flush,
            app_id=app_id or self._app_id,
            project_id=project_id or self._project_id,
        )
