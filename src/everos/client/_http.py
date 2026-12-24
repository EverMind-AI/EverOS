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
import uuid
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Literal

import httpx

from everos.core.utils.datetime import get_utc_now, to_timestamp_ms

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
DEFAULT_TIMEOUT_SECONDS = 30.0


def _resolve_base_url(base_url: str | None) -> str:
    raw = base_url if base_url is not None else os.environ.get("EVEROS_BASE_URL")
    resolved = (raw or DEFAULT_BASE_URL).strip().rstrip("/")
    if not resolved:
        return DEFAULT_BASE_URL
    return resolved


def _resolve_api_key(api_key: str | None) -> str | None:
    raw = api_key if api_key is not None else os.environ.get("EVEROS_API_KEY")
    cleaned = raw.strip() if raw else ""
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
        if isinstance(tc, Mapping):
            tc_id = str(tc.get("id") or f"call_{idx}")
            tc_type = str(tc.get("type") or "function")
            fn = tc.get("function")
            if isinstance(fn, Mapping):
                fn_name = str(fn.get("name") or "")
                fn_args = fn.get("arguments", "{}")
            else:
                fn_name = str(tc.get("name") or "")
                fn_args = tc.get("arguments", "{}")
        else:
            tc_id = str(getattr(tc, "id", None) or f"call_{idx}")
            tc_type = str(getattr(tc, "type", None) or "function")
            fn_obj = getattr(tc, "function", None)
            fn_name = str(getattr(fn_obj, "name", "") or "")
            fn_args = getattr(fn_obj, "arguments", "{}")

        if not isinstance(fn_args, str):
            fn_args = json.dumps(fn_args, ensure_ascii=False)
        normalized.append(
            {
                "id": tc_id,
                "type": tc_type,
                "function": {"name": fn_name, "arguments": fn_args},
            }
        )
    return normalized


def _normalize_messages(
    content: str | Sequence[Mapping[str, Any]],
    *,
    default_user_id: str,
    default_agent_id: str | None,
    role: Literal["user", "assistant", "tool"],
    sender_name: str | None,
) -> list[dict[str, Any]]:
    """Turn a plain string or OpenAI-style message list into ``/memory/add`` items."""
    now_ms = to_timestamp_ms(get_utc_now())

    if isinstance(content, str):
        text = content.strip()
        if not text:
            raise ValueError("content must not be empty")
        item: dict[str, Any] = {
            "sender_id": default_user_id,
            "role": role,
            "timestamp": now_ms,
            "content": text,
        }
        if sender_name:
            item["sender_name"] = sender_name
        return [item]

    items: list[dict[str, Any]] = []
    for idx, raw in enumerate(content):
        msg_role = str(raw.get("role") or role)
        if msg_role == "system":
            continue
        if msg_role not in ("user", "assistant", "tool"):
            raise ValueError(
                f"unsupported message role {msg_role!r} at index {idx}; "
                "expected 'user', 'assistant', or 'tool'"
            )
        raw_tool_calls = raw.get("tool_calls")
        tool_calls = (
            _normalize_tool_calls(raw_tool_calls)
            if isinstance(raw_tool_calls, Sequence)
            and not isinstance(raw_tool_calls, (str, bytes))
            and len(raw_tool_calls) > 0
            else None
        )
        tool_call_id = raw.get("tool_call_id")
        msg_content = raw.get("content")
        has_text = msg_content is not None and not (
            isinstance(msg_content, str) and not msg_content.strip()
        )
        # Keep assistant rows carrying tool_calls (OpenAI sets content=None)
        # and linked tool result rows even when their text body is empty.
        if not has_text:
            if (msg_role == "assistant" and tool_calls is not None) or (
                msg_role == "tool" and tool_call_id
            ):
                msg_content = ""
            else:
                continue
        sender = raw.get("sender_id")
        if not sender:
            sender = (
                default_user_id
                if msg_role == "user"
                else (default_agent_id or "assistant")
            )
        ts = raw.get("timestamp")
        item = {
            "sender_id": str(sender),
            "role": msg_role,
            "timestamp": int(ts) if ts is not None else now_ms + idx,
            "content": msg_content,
        }
        name = raw.get("sender_name") or (sender_name if msg_role == "user" else None)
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
) -> tuple[str | None, str | None]:
    """Resolve ``user_id`` XOR ``agent_id`` for read/search calls."""
    if user_id is not None and agent_id is not None:
        raise ValueError("pass either user_id or agent_id, not both")
    if user_id is not None:
        return user_id, None
    if agent_id is not None:
        return None, agent_id
    if default_user_id is not None:
        return default_user_id, None
    if default_agent_id is not None:
        return None, default_agent_id
    return DEFAULT_USER_ID, None


def _parse_json_response(response: httpx.Response, *, path: str) -> dict[str, Any]:
    """Decode JSON and convert non-2xx responses into :class:`EverOSClientError`."""
    body: Any
    try:
        body = response.json()
    except ValueError:
        body = response.text

    if response.status_code >= 400:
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
) -> AddResult:
    data = payload.get("data")
    data_map = data if isinstance(data, dict) else {}
    return AddResult(
        session_id=session_id,
        status=str(data_map.get("status", "unknown")),
        message_count=int(data_map.get("message_count", 0)),
        pending=(
            int(data_map["pending"]) if data_map.get("pending") is not None else None
        ),
        request_id=(
            str(payload["request_id"])
            if payload.get("request_id") is not None
            else None
        ),
        flush_status=flush_status,
        raw=payload,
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
    return HealthSnapshot(
        status=str(payload.get("status", "unknown")),
        version=str(payload.get("version", "unknown")),
        pid=int(payload["pid"]) if payload.get("pid") is not None else None,
        capabilities=dict(caps) if isinstance(caps, dict) else {},
        disabled_features=tuple(payload.get("disabled_features") or ()),
        cascade=dict(cascade) if isinstance(cascade, dict) else None,
        memorize_queue=dict(queue) if isinstance(queue, dict) else None,
        raw=payload,
    )


def _extract_profile(payload: dict[str, Any]) -> dict[str, Any] | None:
    data = payload.get("data")
    data_map = data if isinstance(data, dict) else payload
    items = data_map.get("items") or data_map.get("profiles") or ()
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
        self._base_url = _resolve_base_url(base_url)
        self._api_key = _resolve_api_key(api_key)
        self._user_id = user_id
        self._agent_id = agent_id
        self._app_id = app_id
        self._project_id = project_id
        self._timeout = timeout

    @property
    def base_url(self) -> str:
        """Resolved EverOS server base URL."""
        return self._base_url

    def _add_body(
        self,
        content: str | Sequence[Mapping[str, Any]],
        *,
        user_id: str | None,
        session_id: str | None,
        role: Literal["user", "assistant", "tool"],
        sender_name: str | None,
        app_id: str | None,
        project_id: str | None,
        async_mode: bool,
        defer_extraction: bool,
    ) -> tuple[str, dict[str, Any]]:
        resolved_session = session_id or _new_session_id()
        resolved_user = user_id or self._user_id or DEFAULT_USER_ID
        messages = _normalize_messages(
            content,
            default_user_id=resolved_user,
            default_agent_id=self._agent_id,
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
        return body

    def _get_body(
        self,
        *,
        memory_type: str,
        user_id: str | None,
        agent_id: str | None,
        page: int,
        page_size: int,
        sort_by: str,
        sort_order: str,
        app_id: str | None,
        project_id: str | None,
    ) -> dict[str, Any]:
        owner_user, owner_agent = _resolve_owner(
            user_id=user_id,
            agent_id=agent_id,
            default_user_id=self._user_id,
            default_agent_id=self._agent_id,
        )
        body: dict[str, Any] = {
            "memory_type": memory_type,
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
        if user_id is not None and agent_id is not None:
            raise ValueError("pass either user_id or agent_id, not both")
        if user_id is None and agent_id is None and session_id is None:
            raise ValueError("pass at least one of user_id, agent_id, or session_id")
        body: dict[str, Any] = {
            "app_id": app_id or self._app_id,
            "project_id": project_id or self._project_id,
        }
        if user_id is not None:
            body["user_id"] = user_id
        if agent_id is not None:
            body["agent_id"] = agent_id
        if session_id is not None:
            body["session_id"] = session_id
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
        timeout: Per-request HTTP timeout in seconds.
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
        self._client = http_client or httpx.Client(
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
            response = self._client.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise EverOSClientError(
                f"Could not reach EverOS at {self._base_url}{path}: {exc}",
                detail=str(exc),
            ) from exc
        return _parse_json_response(response, path=path)

    def health(self) -> HealthSnapshot:
        """Fetch server liveness, capabilities, and cascade readiness."""
        return _to_health_snapshot(self._request("GET", "/health"))

    def add(
        self,
        content: str | Sequence[Mapping[str, Any]],
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        role: Literal["user", "assistant", "tool"] = "user",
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
        if flush:
            flushed = self.flush(resolved_session, app_id=app_id, project_id=project_id)
            flush_status = flushed.status
        return _to_add_result(resolved_session, payload, flush_status=flush_status)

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
            app_id=app_id,
            project_id=project_id,
        )
        payload = self._request("POST", "/api/v2/memory/search", json_body=body)
        return _to_search_result(query, payload)

    def get(
        self,
        *,
        memory_type: str = "episode",
        user_id: str | None = None,
        agent_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "timestamp",
        sort_order: str = "desc",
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
            user_id=user_id or self._user_id or DEFAULT_USER_ID,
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
            user_id=user_id or self._user_id or DEFAULT_USER_ID,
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
        self._client = http_client or httpx.AsyncClient(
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
            response = await self._client.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise EverOSClientError(
                f"Could not reach EverOS at {self._base_url}{path}: {exc}",
                detail=str(exc),
            ) from exc
        return _parse_json_response(response, path=path)

    async def health(self) -> HealthSnapshot:
        """Fetch server liveness, capabilities, and cascade readiness."""
        return _to_health_snapshot(await self._request("GET", "/health"))

    async def add(
        self,
        content: str | Sequence[Mapping[str, Any]],
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        role: Literal["user", "assistant", "tool"] = "user",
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
        if flush:
            flushed = await self.flush(
                resolved_session, app_id=app_id, project_id=project_id
            )
            flush_status = flushed.status
        return _to_add_result(resolved_session, payload, flush_status=flush_status)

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
            app_id=app_id,
            project_id=project_id,
        )
        payload = await self._request("POST", "/api/v2/memory/search", json_body=body)
        return _to_search_result(query, payload)

    async def get(
        self,
        *,
        memory_type: str = "episode",
        user_id: str | None = None,
        agent_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "timestamp",
        sort_order: str = "desc",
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
            user_id=user_id or self._user_id or DEFAULT_USER_ID,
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
            user_id=user_id or self._user_id or DEFAULT_USER_ID,
            session_id=session_id,
            recall_limit=recall_limit,
            method=method,
            include_profile=include_profile,
            auto_memorize=auto_memorize,
            flush=flush,
            app_id=app_id or self._app_id,
            project_id=project_id or self._project_id,
        )
