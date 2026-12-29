# SPDX-License-Identifier: Apache-2.0

"""Thin async HTTP client for the EverOS Memory API v2 (local or EverOS Cloud)."""

from __future__ import annotations

import time
from typing import Any

import httpx

from .config import EverOSRelaySettings, sanitize_scope_id


class EverOSClientError(Exception):
    """Raised on network or API-level failures from EverOS."""

    def __init__(self, code: str, message: str, *, status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def now_ms() -> int:
    """Current Unix epoch time in milliseconds (EverOS API v2 wire unit)."""
    return int(time.time() * 1000)


class EverOSClient:
    """Async HTTP client speaking only the public EverOS v2 HTTP contract."""

    def __init__(
        self,
        settings: EverOSRelaySettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._headers: dict[str, str] = {"Content-Type": "application/json"}
        if settings.api_key:
            self._headers["Authorization"] = f"Bearer {settings.api_key}"
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(
            base_url=settings.base_url,
            transport=transport or httpx.AsyncHTTPTransport(retries=1),
        )

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_s: float,
    ) -> dict[str, Any]:
        try:
            resp = await self._http.post(
                path,
                json=payload,
                headers=self._headers,
                timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 5.0)),
            )
        except httpx.TimeoutException as exc:
            raise EverOSClientError(
                "timeout", f"EverOS request to {path} timed out after {timeout_s:.2f}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise EverOSClientError(
                "unavailable", f"EverOS request to {path} failed: {exc}"
            ) from exc

        try:
            body = resp.json()
        except ValueError:
            body = {}

        error = body.get("error") if isinstance(body, dict) else None
        if resp.status_code < 400 and not error:
            data = body.get("data") if isinstance(body, dict) else {}
            return data if isinstance(data, dict) else {}

        code = str((error or {}).get("code") or resp.status_code)
        message = str((error or {}).get("message") or resp.text[:300])
        raise EverOSClientError(code, message, status=resp.status_code)

    async def health(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        try:
            resp = await self._http.get("/health", timeout=timeout_s)
            body = resp.json()
        except Exception as exc:
            raise EverOSClientError("unavailable", f"/health failed: {exc}") from exc
        if resp.status_code < 400 and isinstance(body, dict) and body.get("status") == "ok":
            return body
        raise EverOSClientError(
            "unhealthy", f"/health returned HTTP {resp.status_code}", status=resp.status_code
        )

    async def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        method: str | None = None,
        top_k: int | None = None,
        include_profile: bool | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        owner = sanitize_scope_id(user_id, self.settings.user_id)
        payload = {
            "app_id": self.settings.app_id,
            "project_id": self.settings.project_id,
            "user_id": owner,
            "query": query,
            "method": method or self.settings.recall.method,
            "top_k": top_k if top_k is not None else self.settings.recall.top_k,
            "include_profile": (
                include_profile
                if include_profile is not None
                else self.settings.recall.include_profile
            ),
        }
        return await self._post(
            "/api/v2/memory/search",
            payload,
            timeout_s=timeout_s if timeout_s is not None else self.settings.recall.timeout_ms / 1000.0,
        )

    async def add(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        safe_session = sanitize_scope_id(session_id, "relay-session")
        payload = {
            "app_id": self.settings.app_id,
            "project_id": self.settings.project_id,
            "session_id": safe_session,
            "messages": messages,
        }
        return await self._post(
            "/api/v2/memory/add",
            payload,
            timeout_s=(
                timeout_s if timeout_s is not None else self.settings.capture.timeout_ms / 1000.0
            ),
        )

    async def flush(
        self,
        session_id: str,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        safe_session = sanitize_scope_id(session_id, "relay-session")
        payload = {
            "app_id": self.settings.app_id,
            "project_id": self.settings.project_id,
            "session_id": safe_session,
        }
        return await self._post(
            "/api/v2/memory/flush",
            payload,
            timeout_s=(
                timeout_s if timeout_s is not None else self.settings.capture.timeout_ms / 1000.0
            ),
        )
