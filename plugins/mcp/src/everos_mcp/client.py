"""Thin async HTTP client for the EverOS Cloud Memory API v2.

Deliberately dependency-free (plain httpx, no everos-cloud SDK) so this
package tracks only the wire contract (docs.evermind.ai / openapi.json).

Envelope: success `{"request_id": ..., "data": {...}}`, error
`{"request_id": ..., "error": {"code": ..., "message": ...}}`.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import httpx

from .config import Settings

# Reads answer in well under a second; a synchronous add/flush waits for LLM
# extraction server-side and can legitimately take tens of seconds.
READ_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
WRITE_TIMEOUT = httpx.Timeout(180.0, connect=10.0)


class EverOSError(Exception):
    """API-level error, with a message safe to show to the model."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def now_ms() -> int:
    """Unix time in milliseconds — the only timestamp unit v2 accepts."""
    return int(time.time() * 1000)


def make_http(
    base_url: str, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    """Connection pool for one EverOS endpoint. Carries no credentials, so the
    HTTP server can share one pool across every user's client."""
    return httpx.AsyncClient(
        base_url=base_url,
        timeout=READ_TIMEOUT,
        # Retries cover connection failures only (the request never left),
        # so they are safe for non-idempotent writes.
        transport=transport or httpx.AsyncHTTPTransport(retries=2),
    )


class EverOSClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._headers = {}
        if settings.api_key:
            self._headers["Authorization"] = f"Bearer {settings.api_key}"
        self._owns_http = http is None
        self._http = http or make_http(settings.base_url, transport)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    # -- transport -----------------------------------------------------------

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        return await self._request("GET", path, params=params)

    async def _post(
        self, path: str, payload: dict[str, Any], *, write: bool = False
    ) -> dict[str, Any]:
        return await self._request("POST", path, json=payload, write=write)

    async def _request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        write: bool = False,
    ) -> dict[str, Any]:
        try:
            resp = await self._http.request(
                method,
                path,
                json=json,
                params=params,
                headers=self._headers,
                timeout=WRITE_TIMEOUT if write else READ_TIMEOUT,
            )
        except httpx.TimeoutException as exc:
            # Connect and pool timeouts happen before the request is sent, so
            # nothing can have been stored and a retry is safe.
            if write and not isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
                # The server may already have applied the write.
                raise EverOSError(
                    "timeout",
                    "EverOS did not answer in time. The write outcome is unknown. "
                    "Please do NOT retry before checking it.",
                ) from exc
            raise EverOSError(
                "unavailable", f"EverOS at {self.settings.base_url} timed out: {exc!r}"
            ) from exc
        except httpx.HTTPError as exc:
            # A dropped response can follow a committed write. Connection
            # setup failures still take the ordinary unavailable path.
            if write and isinstance(
                exc,
                (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError, httpx.DecodingError),
            ):
                raise EverOSError(
                    "invalid_response",
                    "EverOS lost the response to a write. The outcome is unknown; "
                    "please do not retry before checking it.",
                ) from exc
            hint = ""
            if (self._http.base_url.host or "") in ("127.0.0.1", "localhost", "::1"):
                hint = " — is the local server running? Start it with `everos server start`"
            raise EverOSError(
                "unavailable",
                f"could not reach EverOS at {self.settings.base_url}: {exc}{hint}",
            ) from exc

        try:
            body = resp.json()
        except ValueError:
            body = {}

        if not isinstance(body, dict):
            body = {}
        error = body.get("error")
        if resp.is_success and not error and isinstance(body.get("data"), dict):
            return body["data"]
        if not isinstance(error, dict):
            error = {}
        if not error and (resp.status_code < 400 or (write and resp.status_code >= 500)):
            # A proxy can send a redirect or a 200 maintenance page instead
            # of an API response. A gateway 5xx can also follow an applied write.
            message = (
                f"Unexpected EverOS response (HTTP {resp.status_code}). Check EVEROS_BASE_URL."
            )
            if write:
                message += " The write outcome is unknown. Please do not retry before checking it."
            raise EverOSError("invalid_response", message)

        code = error.get("code") or str(resp.status_code)
        message = error.get("message") or resp.text[:300]
        if resp.status_code == 429 and code in ("resource_exhausted", "quota_exceeded"):
            message = (
                "the EverOS account's usage quota (MCU) is exhausted; writing/reading "
                "memory will keep failing until the plan is upgraded — do not retry"
            )
        elif resp.status_code == 401:
            message = (
                "authentication failed: the API key is invalid or belongs to a "
                "different environment than the configured base URL"
            )
        raise EverOSError(code, message)

    # -- memory ops (all scoped to the configured app/project) ----------------

    def _scope(self) -> dict[str, str]:
        return {"app_id": self.settings.app_id, "project_id": self.settings.project_id}

    def _owner(self, agent: bool) -> dict[str, str]:
        # v2 requires exactly one of user_id / agent_id. The agent identity is
        # the assistant sender id — the engine attributes agent-track memories
        # to the assistant participant of the trajectory.
        if agent:
            return {"agent_id": self.settings.assistant_sender_id}
        return {"user_id": self.settings.user_id}

    @staticmethod
    def _check_status(data: dict[str, Any], operation: str, allowed: tuple[str, ...]) -> None:
        # Never echo an unrecognized server value into a tool result.
        if data.get("status") not in allowed:
            raise EverOSError(
                "invalid_response",
                f"EverOS did not confirm the {operation} status. The write outcome is unknown. "
                "Please do not retry before checking it.",
            )

    async def add(
        self, messages: list[dict[str, Any]], session_id: str, *, sync: bool = False
    ) -> dict[str, Any]:
        payload = {**self._scope(), "session_id": session_id, "messages": messages}
        if sync:
            # Gateway-level flag: without it the gateway queues the add and
            # returns "queued", so an immediate flush races the buffer write.
            payload["async_mode"] = False
        data = await self._post("/api/v2/memory/add", payload, write=True)
        self._check_status(data, "add", ("accumulated", "extracted", "queued"))
        return data

    async def flush(self, session_id: str) -> dict[str, Any]:
        data = await self._post(
            "/api/v2/memory/flush",
            {**self._scope(), "session_id": session_id},
            write=True,
        )
        self._check_status(data, "flush", ("extracted", "no_extraction", "queued"))
        # Cloud uses a separate flag alongside no_extraction. Normalize it to
        # the self-hosted status before combining the add and flush outcomes.
        queued = data.get("queued")
        if queued is not None and not isinstance(queued, bool):
            raise EverOSError(
                "invalid_response",
                "Invalid flush queue flag. The write outcome is unknown. "
                "Please do not retry before checking it.",
            )
        if queued:
            return {**data, "status": "queued"}
        return data

    async def search(
        self,
        query: str,
        *,
        top_k: int = -1,
        method: str = "hybrid",
        include_profile: bool = False,
        agent: bool = False,
        agent_kind: Literal["case", "skill", "both"] = "both",
    ) -> dict[str, Any]:
        path = "/api/v2/memory/search"
        payload = {
            **self._scope(),
            **self._owner(agent),
            "query": query,
            "method": method,
            "top_k": top_k,
            "include_profile": include_profile,
        }
        if agent and agent_kind != "both":
            try:
                return await self._post(
                    path, {**payload, "agent_memory_type": f"agent_{agent_kind}"}
                )
            except EverOSError as exc:
                # Older v2 servers reject extra fields. Retry this read with
                # the original payload only when they reject the selector.
                invalid_input = exc.code in ("INVALID_INPUT", "invalid_argument")
                if not invalid_input or "agent_memory_type" not in str(exc):
                    raise
        return await self._post(path, payload)

    async def get(
        self,
        memory_type: str,
        *,
        page: int = 1,
        page_size: int = 20,
        agent: bool = False,
    ) -> dict[str, Any]:
        return await self._post(
            "/api/v2/memory/get",
            {
                **self._scope(),
                **self._owner(agent),
                "memory_type": memory_type,
                "page": page,
                "page_size": page_size,
            },
        )

    @staticmethod
    def _check_delete(data: dict[str, Any], field: str, *, limit: int | None = None) -> None:
        count = data.get(field)
        if (
            data.get("success", True) is not True
            or type(count) is not int
            or count < 0
            or (limit is not None and count > limit)
        ):
            raise EverOSError(
                "invalid_response",
                "EverOS did not confirm the deletion. Please do not retry before checking it.",
            )

    async def delete_session(self, session_id: str, *, owner: bool = True) -> dict[str, Any]:
        """Delete what one session produced. The user profile survives: it is
        not session-derived (v2 API-009). With owner=False the delete is keyed
        by session alone, which also covers agent-track memories."""
        payload = {**self._scope(), "session_id": session_id}
        if owner:
            payload.update(self._owner(False))
        data = await self._post("/api/v2/memory/delete", payload, write=True)
        self._check_delete(data, "count")
        return data

    async def delete_by_ids(self, memory_ids: list[str]) -> dict[str, Any]:
        """Delete episodes by id, guarded to this user and scope: an id another
        user owns, or one in another app or project, counts as not found.
        Self-hosted EverOS locates the files by the scope; the cloud checks it
        as a guard."""
        data = await self._post(
            "/api/v2/memory/delete_by_ids",
            {
                **self._scope(),
                "memory_type": "episode",
                "memory_ids": memory_ids,
                "user_id": self.settings.user_id,
            },
            write=True,
        )
        self._check_delete(data, "deleted", limit=len(set(memory_ids)))
        return data

    # -- knowledge base (self-hosted; shared by every user of the app/project) --

    async def knowledge_search(
        self, query: str, *, top_k: int = 10, include_content: bool = False
    ) -> dict[str, Any]:
        return await self._post(
            "/api/v2/knowledge/search",
            {
                **self._scope(),
                "query": query,
                "top_k": top_k,
                "include_content": include_content,
            },
        )

    async def knowledge_categories(self) -> dict[str, Any]:
        return await self._get("/api/v2/knowledge/categories", self._scope())

    async def knowledge_documents(
        self, *, category_id: str = "", page: int = 1, page_size: int = 20
    ) -> dict[str, Any]:
        params = {**self._scope(), "page": page, "page_size": page_size}
        if category_id:
            params["category_id"] = category_id
        return await self._get("/api/v2/knowledge/documents", params)

    async def knowledge_document(self, doc_id: str) -> dict[str, Any]:
        return await self._get(f"/api/v2/knowledge/documents/{doc_id}", self._scope())

    async def knowledge_topic(self, topic_id: str) -> dict[str, Any]:
        return await self._get(f"/api/v2/knowledge/topics/{topic_id}", self._scope())
