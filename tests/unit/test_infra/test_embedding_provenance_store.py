"""Backends store the embedding model alongside the data it describes.

Vectors from two different models are not comparable, so an index has to
remember which model produced it. Each backend decides *where*: LanceDB hangs
it on the episode table's ``vector`` column as Arrow field metadata, Milvus on
the episode collection as a property. This module pins the LanceDB half
against a real on-disk table — the Milvus half needs a live cluster and lives
in the acceptance run.

The load-bearing property is that attesting does **not** rewrite data: an
existing deployment adopting this field keeps its rows and column types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from everos.core.utils.datetime import get_utc_now
from everos.infra.persistence import lancedb as lance
from everos.infra.persistence.records.episode import Episode
from tests.fakes import TEST_DIM, arrow_schema
from tests.fakes.storage import Storage

if TYPE_CHECKING:
    pass


@pytest.fixture(autouse=True)
def _configured_embedding(monkeypatch):
    from everos.config import load_settings

    monkeypatch.setenv("EVEROS_EMBEDDING__MODEL", "fake-768")
    monkeypatch.setenv("EVEROS_EMBEDDING__API_KEY", "key")
    monkeypatch.setenv("EVEROS_EMBEDDING__BASE_URL", "https://embedding.example/v1")
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()


def _episode_row(entry_id: str) -> dict[str, object]:
    """One valid Episode, built through the model rather than hand-rolled.

    ``model_validate`` is the point: a dict assembled by hand drifts from what
    the product actually writes, and the first version of this helper was
    missing four required fields.
    """
    width = TEST_DIM
    episode = Episode.model_validate(
        {
            "id": f"u1_{entry_id}",
            "entry_id": entry_id,
            "owner_id": "u1",
            "owner_type": "user",
            "timestamp": get_utc_now(),
            "parent_id": "mc_1",
            "sender_ids": ["u1"],
            "episode": "the body",
            "episode_tokens": "the body",
            "md_path": f"users/u1/episodes/{entry_id}.md",
            "content_sha256": "0" * 64,
            "vector": [0.1] * width,
        }
    )
    return episode.model_dump()


async def test_unattested_index_reads_none(storage: Storage) -> None:
    """A fresh index has no record, and that is not an error (C10/P5)."""
    assert await storage.backend.read_embedding_model() is None


async def test_roundtrip_survives_a_new_connection(storage: Storage) -> None:
    await storage.backend.write_embedding_model("fake-768")
    await storage.lance.close()
    assert await storage.backend.read_embedding_model() == "fake-768"


async def test_attesting_does_not_rewrite_data(storage: Storage) -> None:
    """Row count and column type must not move — this is the upgrade path."""
    table = await storage.lance.table(Episode.TABLE_NAME, arrow_schema(Episode))
    await table.add([_episode_row("e0")])
    rows_before = await table.count_rows()
    type_before = (await table.schema()).field("vector").type

    await storage.backend.write_embedding_model("fake-768")

    assert await table.count_rows() == rows_before
    assert (await table.schema()).field("vector").type == type_before


async def test_record_survives_writes_and_optimize(storage: Storage) -> None:
    """Routine maintenance must not drop the attestation (A13)."""
    await storage.backend.write_embedding_model("fake-768")
    table = await storage.lance.table(Episode.TABLE_NAME, arrow_schema(Episode))
    for index in range(3):
        await table.add([_episode_row(f"e{index}")])
    await table.optimize()
    assert await storage.backend.read_embedding_model() == "fake-768"


async def test_record_hangs_on_the_episode_vector_column(storage: Storage) -> None:
    """Pin *which* column carries it, by reading the table instead of the accessor.

    Going back through ``read_embedding_model`` cannot see this: reader and
    writer would agree on any column. Six tables carry a vector and ``Episode``
    carries two, and the choice is load-bearing — ``subject_vector`` exists
    only on episodes, so attaching it there would make the attestation
    invisible to a deployment that never wrote one.
    """
    await storage.backend.write_embedding_model("fake-768")
    table = await storage.lance.table(Episode.TABLE_NAME, arrow_schema(Episode))
    schema = await table.schema()

    on_vector = schema.field("vector").metadata or {}
    assert on_vector.get(lance.EMBEDDING_MODEL_KEY.encode()) == b"fake-768"
    assert not (schema.field("subject_vector").metadata or {})


async def test_rewriting_replaces_the_previous_model(storage: Storage) -> None:
    await storage.backend.write_embedding_model("fake-768")
    await storage.backend.write_embedding_model("fake-1536")
    assert await storage.backend.read_embedding_model() == "fake-1536"


def test_both_backends_use_the_one_key() -> None:
    """One definition, re-exported -- not two copies that can drift.

    An earlier version declared the string in each backend, with a comment
    saying a shared constant would be a cycle. It would not: both backends
    already import ``records``, which imports no sibling persistence package.
    """
    pytest.importorskip("pymilvus")
    from everos.infra.persistence import milvus
    from everos.infra.persistence.records import EMBEDDING_MODEL_KEY

    assert lance.EMBEDDING_MODEL_KEY is EMBEDDING_MODEL_KEY
    assert milvus.EMBEDDING_MODEL_KEY is EMBEDDING_MODEL_KEY


async def test_endpoint_attestation_roundtrips_and_model_only_write_clears_it(
    storage: Storage,
) -> None:
    await storage.backend.write_embedding_attestation("model-a", "endpoint-a")
    await storage.lance.close()
    assert await storage.backend.read_embedding_model() == "model-a"
    assert await storage.backend.read_embedding_endpoint() == "endpoint-a"
    await storage.backend.write_embedding_attestation("model-b", "endpoint-b")
    assert await storage.backend.read_embedding_model() == "model-b"
    assert await storage.backend.read_embedding_endpoint() == "endpoint-b"
    await storage.backend.write_embedding_model("model-c")
    assert await storage.backend.read_embedding_endpoint() is None


async def test_read_only_endpoint_history_does_not_create_missing_root(
    tmp_path,
) -> None:
    from everos.config import load_settings
    from everos.infra.persistence.factories import read_embedding_endpoint_warning
    from everos.infra.persistence.memory_root import MemoryRoot

    root = MemoryRoot(tmp_path / "missing")
    settings = load_settings()
    warning = await read_embedding_endpoint_warning(settings, root, settings.embedding)
    assert "history unavailable" in warning
    assert not root.root.exists()


async def test_read_only_endpoint_warning_repeats_without_changing_table(
    storage: Storage,
) -> None:
    from everos.config import load_settings
    from everos.infra.persistence.factories import read_embedding_endpoint_warning
    from everos.infra.persistence.index import embedding_endpoint_fingerprint

    settings = load_settings()
    embedding = settings.embedding.model_copy(
        update={"base_url": "https://new.example/v1"}
    )
    await storage.backend.write_embedding_attestation(
        "model", embedding_endpoint_fingerprint("https://old.example/v1")
    )
    before = {
        path.relative_to(storage.root.root): path.stat().st_mtime_ns
        for path in storage.root.root.rglob("*")
        if path.is_file()
    }
    first = await read_embedding_endpoint_warning(settings, storage.root, embedding)
    assert "Embedding endpoint changed" in first
    assert (
        await read_embedding_endpoint_warning(settings, storage.root, embedding)
        == first
    )
    after = {
        path.relative_to(storage.root.root): path.stat().st_mtime_ns
        for path in storage.root.root.rglob("*")
        if path.is_file()
    }
    assert after == before


async def test_read_only_lookup_timeout_does_not_expose_errors(
    storage: Storage, monkeypatch
) -> None:
    import asyncio

    from everos.config import load_settings
    from everos.infra.persistence import factories

    settings = load_settings()

    async def unreachable(*args):
        await asyncio.sleep(10)

    monkeypatch.setattr(factories, "_ENDPOINT_LOOKUP_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(factories, "_read_embedding_endpoint", unreachable)
    result = await asyncio.wait_for(
        factories.read_embedding_endpoint_warning(
            settings, storage.root, settings.embedding
        ),
        timeout=0.2,
    )
    assert "history unavailable" in result


async def test_keyword_only_inspection_never_connects(
    storage: Storage, monkeypatch
) -> None:
    from everos.config import load_settings
    from everos.infra.persistence import factories

    settings = load_settings()
    called = False

    async def forbidden(*args):
        nonlocal called
        called = True
        raise AssertionError("keyword-only must never inspect the backend")

    monkeypatch.setattr(factories, "_read_embedding_endpoint", forbidden)
    embedding = settings.embedding.model_copy(update={"api_key": None})
    assert (
        await factories.read_embedding_endpoint_warning(
            settings, storage.root, embedding
        )
        is None
    )
    assert not called


async def test_key_rotation_and_provider_alias_do_not_change_endpoint_history(
    storage: Storage,
) -> None:
    from pydantic import SecretStr

    from everos.config import load_settings
    from everos.infra.persistence.factories import read_embedding_endpoint_warning
    from everos.infra.persistence.index import embedding_endpoint_fingerprint

    settings = load_settings()
    await storage.backend.write_embedding_attestation(
        "fake-768", embedding_endpoint_fingerprint(settings.embedding.base_url)
    )
    rotated = settings.embedding.model_copy(
        update={"api_key": SecretStr("rotated"), "provider_ref": "renamed"}
    )
    assert (
        await read_embedding_endpoint_warning(settings, storage.root, rotated) is None
    )


async def test_named_anonymous_route_inspects_existing_history(
    storage: Storage, monkeypatch
) -> None:
    from everos.component.embedding import resolve_embedding_settings
    from everos.config import Settings
    from everos.infra.persistence.factories import read_embedding_endpoint_warning

    for key in ("MODEL", "API_KEY", "BASE_URL"):
        monkeypatch.delenv(f"EVEROS_EMBEDDING__{key}", raising=False)
    settings = Settings(
        embedding={"provider_ref": "lab", "model": "vectors"},
        providers={
            "lab": {
                "endpoints": {
                    "embed": {"base_url": "https://anonymous.test/v1", "auth": "none"}
                }
            }
        },
    )
    resolved = resolve_embedding_settings(settings)
    await storage.backend.write_embedding_attestation("vectors", "old-endpoint")
    warning = await read_embedding_endpoint_warning(settings, storage.root, resolved)
    assert "Embedding endpoint changed" in warning
