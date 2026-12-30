"""Profile inheritance is a server-side opt-in on the search path only."""

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from everos.config import load_settings
from everos.entrypoints.api.app import create_app
from everos.infra.persistence.lancedb import UserProfile
from everos.service import build_application
from tests.fakes import make_providers
from tests.fakes.storage import Storage


async def test_shared_profile_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: Storage
) -> None:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    (tmp_path / "everos.toml").write_text(
        """
[[profile.shared_fallbacks]]
app_id = "default"
user_id = "u_alice"
project_id = "beta"
source_project_id = "personal"
""",
        encoding="utf-8",
    )
    load_settings.cache_clear()
    settings = load_settings()
    await storage.repos.user_profile.upsert(
        [
            UserProfile(
                id="u_alice",
                project_id="personal",
                owner_id="u_alice",
                owner_type="user",
                summary="Prefers short replies.",
                explicit_info_json="[]",
                implicit_traits_json="[]",
                profile_timestamp_ms=1_700_000_000_000,
                md_path="users/u_alice/user.md",
                content_sha256="x" * 64,
            )
        ]
    )
    async with (
        build_application(settings, providers=make_providers()) as application,
        AsyncClient(
            transport=ASGITransport(app=create_app(application=application)),
            base_url="http://test",
        ) as client,
    ):
        request = {
            "user_id": "u_alice",
            "project_id": "beta",
            "query": "preferences",
            "method": "keyword",
            "include_profile": True,
        }
        response = await client.post("/api/v2/memory/search", json=request)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        (profile,) = data["profiles"]
        assert profile["project_id"] == "personal"
        assert profile["profile_data"]["summary"] == "Prefers short replies."
        assert data["episodes"] == []
        for override in ({"include_profile": False}, {"project_id": "gamma"}):
            response = await client.post(
                "/api/v2/memory/search", json=request | override
            )
            assert response.status_code == 200, response.text
            assert response.json()["data"]["profiles"] == []
