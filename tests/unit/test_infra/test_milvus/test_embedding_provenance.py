"""Milvus metadata contract: attestation travels as one model/endpoint pair."""

from __future__ import annotations

import pytest

from everos.config import load_settings
from everos.infra.persistence.milvus import MilvusConnection, MilvusIndexBackend
from everos.infra.persistence.records import EMBEDDING_ENDPOINT_KEY, EMBEDDING_MODEL_KEY


@pytest.fixture(autouse=True)
def _configured_embedding(monkeypatch):
    from everos.config import load_settings

    monkeypatch.setenv("EVEROS_EMBEDDING__MODEL", "fake-768")
    monkeypatch.setenv("EVEROS_EMBEDDING__API_KEY", "key")
    monkeypatch.setenv("EVEROS_EMBEDDING__BASE_URL", "https://embedding.example/v1")
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()


class _MetadataClient:
    def __init__(self):
        self.properties = {"unrelated": "keep"}
        self.closed = False

    def describe_collection(self, name, **kwargs):
        return {"properties": dict(self.properties)}

    def alter_collection_properties(self, name, properties):
        self.properties.update(properties)

    def close(self):
        self.closed = True


class _AsyncMetadataClient(_MetadataClient):
    async def describe_collection(self, name, **kwargs):
        return super().describe_collection(name, **kwargs)

    async def close(self):
        super().close()


async def test_model_and_endpoint_are_replaced_together(monkeypatch):
    client = _MetadataClient()

    async def connected(self):
        return client

    monkeypatch.setattr(MilvusConnection, "client", connected)
    backend = MilvusIndexBackend(MilvusConnection(load_settings().milvus), dim=1024)
    await backend.write_embedding_attestation("model-a", "endpoint-a")
    assert await backend.read_embedding_model() == "model-a"
    assert await backend.read_embedding_endpoint() == "endpoint-a"
    await backend.write_embedding_attestation("model-b", "endpoint-b")
    assert await backend.read_embedding_model() == "model-b"
    assert await backend.read_embedding_endpoint() == "endpoint-b"
    assert client.properties["unrelated"] == "keep"
    await backend.write_embedding_model("legacy-model")
    assert await backend.read_embedding_endpoint() is None


async def test_read_only_lookup_uses_bounded_client_and_never_creates(
    monkeypatch, tmp_path
):
    import pymilvus

    from everos.infra.persistence.factories import read_embedding_endpoint_warning
    from everos.infra.persistence.memory_root import MemoryRoot

    client = _AsyncMetadataClient()
    client.properties.update(
        {EMBEDDING_MODEL_KEY: "model", EMBEDDING_ENDPOINT_KEY: "old"}
    )
    captured = {}

    def connect(**kwargs):
        captured.update(kwargs)
        return client

    monkeypatch.setattr(pymilvus, "AsyncMilvusClient", connect)
    settings = load_settings()
    settings = settings.model_copy(
        update={
            "index": settings.index.model_copy(update={"backend": "milvus"}),
            "milvus": settings.milvus.model_copy(
                update={"uri": "https://milvus.example"}
            ),
        }
    )
    warning = await read_embedding_endpoint_warning(
        settings, MemoryRoot(tmp_path / "missing"), settings.embedding
    )
    assert "Embedding endpoint changed" in warning
    assert 0 < captured["timeout"] <= 2
    assert client.closed
    assert not (tmp_path / "missing").exists()


async def test_unreachable_history_returns_safe_warning(monkeypatch, tmp_path):
    from everos.infra.persistence import factories
    from everos.infra.persistence.memory_root import MemoryRoot

    async def unavailable(*args):
        raise OSError("https://secret:password@host/private-path")

    monkeypatch.setattr(factories, "_read_embedding_endpoint", unavailable)
    settings = load_settings()
    warning = await factories.read_embedding_endpoint_warning(
        settings, MemoryRoot(tmp_path), settings.embedding
    )
    assert "history unavailable" in warning
    assert "password" not in warning
    assert "private-path" not in warning


async def test_read_only_milvus_lookup_cancels_connection_on_deadline(
    monkeypatch, tmp_path
):
    import asyncio

    import pymilvus

    from everos.infra.persistence import factories
    from everos.infra.persistence.memory_root import MemoryRoot

    client = _AsyncMetadataClient()
    cancelled = False

    async def stalled(*args, **kwargs):
        nonlocal cancelled
        try:
            await asyncio.sleep(10)
        finally:
            cancelled = True

    client.describe_collection = stalled
    monkeypatch.setattr(pymilvus, "AsyncMilvusClient", lambda **kwargs: client)
    monkeypatch.setattr(factories, "_ENDPOINT_LOOKUP_TIMEOUT_SECONDS", 0.01)
    settings = load_settings()
    settings = settings.model_copy(
        update={
            "index": settings.index.model_copy(update={"backend": "milvus"}),
            "milvus": settings.milvus.model_copy(
                update={"uri": "https://milvus.example"}
            ),
        }
    )
    warning = await asyncio.wait_for(
        factories.read_embedding_endpoint_warning(
            settings, MemoryRoot(tmp_path), settings.embedding
        ),
        timeout=0.2,
    )
    assert "history unavailable" in warning
    assert cancelled
    assert client.closed


async def test_read_only_milvus_rejects_local_database_before_client_creation(
    monkeypatch, tmp_path
):
    import pymilvus

    from everos.infra.persistence import factories
    from everos.infra.persistence.memory_root import MemoryRoot

    called = False

    def forbidden(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("must never open local milvus lite")

    monkeypatch.setattr(pymilvus, "AsyncMilvusClient", forbidden)
    settings = load_settings()
    settings = settings.model_copy(
        update={
            "index": settings.index.model_copy(update={"backend": "milvus"}),
            "milvus": settings.milvus.model_copy(
                update={"uri": str(tmp_path / "missing.db")}
            ),
        }
    )
    warning = await factories.read_embedding_endpoint_warning(
        settings, MemoryRoot(tmp_path), settings.embedding
    )
    assert "history unavailable" in warning
    assert not called
    assert not (tmp_path / "missing.db").exists()
