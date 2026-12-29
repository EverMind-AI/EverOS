"""``POST /memory/delete`` through the app over real md, SQLite and LanceDB.

In-process ASGI (an integration test, not a real-server one): the request
goes through validation, the service and the stores; the assertions read
each layer that owns a fact -- the md files, the memcell table, the index
table -- and the user-facing ``/get``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import textwrap
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path

import anyio
import pytest
from everalgo.types import ChatMessage, MemCell
from httpx import ASGITransport, AsyncClient

from everos.config import load_settings
from everos.core.utils.datetime import from_timestamp_ms
from everos.entrypoints.api.app import create_app
from everos.infra.persistence.lancedb import Episode as EpisodeRow
from everos.infra.persistence.markdown import MarkdownEpisodeStore, MarkdownReader
from everos.infra.persistence.sqlite import SqliteMemcellStore
from everos.memory.models import Episode, MemcellRecord
from everos.memory.ports import NO_SOURCE_CHECK, MemoryRef, Scope, SessionKey
from everos.memory.search import SearchRequest, SearchResponse
from everos.service import build_application
from tests.fakes import make_providers
from tests.fakes.storage import StorageView

_TS = 1_747_216_800_000
_REPO = Path(__file__).resolve().parents[2]


def _scope(owner: str) -> Scope:
    return Scope(
        app_id="default", project_id="default", owner_id=owner, owner_type="user"
    )


@pytest.fixture
async def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage_view: StorageView
) -> AsyncIterator[AsyncClient]:
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    load_settings.cache_clear()
    await storage_view.create_schema()
    app = create_app(
        application=build_application(load_settings(), providers=make_providers())
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c
    load_settings.cache_clear()


async def _seed(
    view: StorageView, owner: str, session: str, *, index_text: str = "body"
) -> MemoryRef:
    """One episode of ``owner`` in ``session``: md, memcell and index row."""
    (ref,) = await MarkdownEpisodeStore(view.root).append_many(
        _scope(owner),
        [
            Episode(
                owner_id=owner,
                episode=f"{owner} said something in {session}",
                timestamp=_TS,
                subject="s",
                summary="s",
                session_id=session,
                parent_id=f"mc_{session}",
            )
        ],
        only_if=NO_SOURCE_CHECK,
    )
    await SqliteMemcellStore(view.sqlite.memcell).insert_many(
        SessionKey(app_id="default", project_id="default", session_id=session),
        [
            MemcellRecord(
                memcell_id=f"mc_{session}_{owner}",
                cell=MemCell(
                    items=[
                        ChatMessage(
                            id="m",
                            role="user",
                            content="x",
                            timestamp=_TS,
                            sender_id=owner,
                        )
                    ],
                    timestamp=_TS,
                ),
                raw_type="conversation",
                message_ids=["m"],
                sender_ids=[owner],
            )
        ],
    )
    await view.repos.episode.upsert(
        [
            EpisodeRow(
                id=ref.id,
                entry_id=ref.entry_id,
                owner_id=owner,
                owner_type="user",
                session_id=session,
                timestamp=from_timestamp_ms(_TS),
                parent_id=f"mc_{session}",
                sender_ids=[owner],
                episode=index_text,
                episode_tokens=index_text,
                md_path=ref.md_path,
                content_sha256=hashlib.sha256(ref.id.encode()).hexdigest(),
                vector=[0.1] * load_settings().embedding.dim,
            )
        ]
    )
    return ref


async def _md_ids(view: StorageView, ref: MemoryRef) -> set[str]:
    path = view.root.root / ref.md_path
    if not path.exists():
        return set()
    return {e.id for e in (await MarkdownReader.read(path)).entries}


async def _index_ids(view: StorageView) -> set[str]:
    return {row.id for row in await view.repos.episode.scan()}


async def _read_trace_exports(trace_dir: Path) -> str:
    def read() -> str:
        return "\n".join(
            p.read_text(encoding="utf-8") for p in trace_dir.glob("*.json")
        )

    return await anyio.to_thread.run_sync(read)


async def test_session_delete_reaches_md_sqlite_and_index(
    client: AsyncClient, storage_view: StorageView
) -> None:
    gone = await _seed(storage_view, "u1", "s1")
    kept = await _seed(storage_view, "u1", "s2")

    resp = await client.post("/api/v2/memory/delete", json={"session_id": "s1"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["data"] == {"filters": ["session_id"], "count": 1}
    assert await _md_ids(storage_view, gone) == {kept.entry_id}
    assert await _index_ids(storage_view) == {kept.id}
    assert (
        await SqliteMemcellStore(storage_view.sqlite.memcell).find_by_ids(["mc_s1_u1"])
        == []
    )
    listed = await client.post(
        "/api/v2/memory/get", json={"user_id": "u1", "memory_type": "episode"}
    )
    assert [e["id"] for e in listed.json()["data"]["episodes"]] == [kept.id]


async def test_user_delete_empties_the_owner(
    client: AsyncClient, storage_view: StorageView
) -> None:
    await _seed(storage_view, "u1", "s1")
    other = await _seed(storage_view, "u2", "s1")

    resp = await client.post("/api/v1/memory/delete", json={"user_id": "u1"})

    assert resp.status_code == 200
    assert resp.json()["data"] == {"filters": ["user_id"], "count": 1}
    assert await _index_ids(storage_view) == {other.id}


async def test_session_delete_removes_raw_text_from_memtrace_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage_view: StorageView
) -> None:
    monkeypatch.setenv("EVEROS_MEMTRACE_ENABLED", "1")
    trace_dir = tmp_path / "trace"
    monkeypatch.setenv("EVEROS_MEMTRACE_DIR", str(trace_dir))
    await storage_view.create_schema()
    await _seed(storage_view, "u1", "s1")
    application = build_application(load_settings(), providers=make_providers())
    try:
        app = create_app(application=application)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://t"
        ) as c:
            added = await c.post(
                "/api/v2/memory/add",
                json={
                    "session_id": "s1",
                    "defer_extraction": True,
                    "messages": [
                        {
                            "sender_id": "u1",
                            "role": "user",
                            "timestamp": _TS,
                            "content": "raw message to erase",
                        }
                    ],
                },
            )
            assert added.status_code == 200, added.text
            before = await _read_trace_exports(trace_dir)
            assert "raw message to erase" in before
            assert "u1 said something in s1" in before

            deleted = await c.post("/api/v2/memory/delete", json={"session_id": "s1"})
            assert deleted.status_code == 200, deleted.text
            assert deleted.json()["data"]["count"] == 1
            after = await _read_trace_exports(trace_dir)
            assert "raw message to erase" not in after
            assert "u1 said something in s1" not in after
    finally:
        await application.aclose()


async def test_delete_by_ids_does_not_reexport_a_concurrent_search_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage_view: StorageView
) -> None:
    monkeypatch.setenv("EVEROS_MEMTRACE_ENABLED", "1")
    trace_dir = tmp_path / "trace"
    monkeypatch.setenv("EVEROS_MEMTRACE_DIR", str(trace_dir))
    await storage_view.create_schema()
    private_text = "reviewrace private indexed text"
    ref = await _seed(storage_view, "u1", "s1", index_text=private_text)
    application = build_application(load_settings(), providers=make_providers())
    eraser = application.memory._deleter._eraser
    search_manager = application.memory._search_manager
    erase, search = eraser.erase, search_manager.search
    erase_started, finish_erase = asyncio.Event(), asyncio.Event()
    index_read, finish_search = asyncio.Event(), asyncio.Event()

    async def pause_erase(
        scope: Scope, removed: Mapping[str, Sequence[MemoryRef]]
    ) -> None:
        erase_started.set()
        await finish_erase.wait()
        await erase(scope, removed)

    async def pause_search(req: SearchRequest) -> SearchResponse:
        response = await search(req)
        index_read.set()
        await finish_search.wait()
        return response

    monkeypatch.setattr(eraser, "erase", pause_erase)
    monkeypatch.setattr(search_manager, "search", pause_search)
    try:
        tracker = application._memtrace_tracker
        assert tracker is not None and tracker.enabled
        tracker.start()
        app = create_app(application=application)
        async with (
            AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c,
            asyncio.timeout(10),
            asyncio.TaskGroup() as tasks,
        ):
            deleting = tasks.create_task(
                c.post(
                    "/api/v2/memory/delete_by_ids",
                    json={"memory_type": "episode", "memory_ids": [ref.id]},
                )
            )
            await erase_started.wait()
            searching = tasks.create_task(
                c.post(
                    "/api/v2/memory/search",
                    json={"user_id": "u1", "query": "reviewrace", "method": "keyword"},
                )
            )
            await index_read.wait()
            finish_erase.set()
            deleted = await deleting
            assert deleted.status_code == 200, deleted.text
            assert deleted.json()["data"]["deleted"] == 1
            finish_search.set()
            response = await searching
            assert response.status_code == 200, response.text
            assert [hit["id"] for hit in response.json()["data"]["episodes"]] == [
                ref.id
            ]
    finally:
        finish_erase.set()
        finish_search.set()
        await application.aclose()

    assert private_text not in await _read_trace_exports(trace_dir)


async def test_delete_by_ids_does_not_reexport_text_after_index_erase_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage_view: StorageView
) -> None:
    monkeypatch.setenv("EVEROS_MEMTRACE_ENABLED", "1")
    trace_dir = tmp_path / "trace"
    monkeypatch.setenv("EVEROS_MEMTRACE_DIR", str(trace_dir))
    await storage_view.create_schema()
    deleted_text = "erasefailure private indexed text"
    kept_text = "liveindex retained indexed text"
    gone = await _seed(storage_view, "u1", "s1", index_text=deleted_text)
    kept = await _seed(storage_view, "u1", "s2", index_text=kept_text)
    application = build_application(load_settings(), providers=make_providers())

    async def fail_index_delete(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated episode index erase failure")

    try:
        tracker = application._memtrace_tracker
        assert tracker is not None and tracker.enabled
        tracker.start()
        table = application.memory._deleter._eraser._index.episode
        app = create_app(application=application)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://t"
        ) as c:
            path = "/api/v2/memory/delete_by_ids"
            payload = {"memory_type": "episode", "memory_ids": [gone.id]}
            with monkeypatch.context() as patch:
                patch.setattr(table, "delete", fail_index_delete)
                deleted = await c.post(path, json=payload)
            assert deleted.status_code == 200, deleted.text
            assert deleted.json()["data"]["deleted"] == 1
            assert await _md_ids(storage_view, gone) == {kept.entry_id}

            retried = await c.post(path, json=payload)
            assert retried.status_code == 200, retried.text
            assert retried.json()["data"]["deleted"] == 0

            for query, expected in (("erasefailure", gone.id), ("liveindex", kept.id)):
                response = await c.post(
                    "/api/v2/memory/search",
                    json={"user_id": "u1", "query": query, "method": "keyword"},
                )
                assert response.status_code == 200, response.text
                assert [hit["id"] for hit in response.json()["data"]["episodes"]] == [
                    expected
                ]
    finally:
        await application.aclose()

    exported = await _read_trace_exports(trace_dir)
    assert kept_text in exported
    assert deleted_text not in exported


async def test_unknown_scope_answers_zero(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/v2/memory/delete", json={"user_id": "nobody", "session_id": "none"}
    )
    assert resp.json()["data"] == {"filters": ["user_id", "session_id"], "count": 0}


@pytest.mark.parametrize("user_id", ["a∕b", "a%2Fb", "..", "a/b"])
async def test_path_like_owner_is_refused_before_anything(
    client: AsyncClient, storage_view: StorageView, user_id: str
) -> None:
    """RF4 / C7: such an id never names a directory (the same rule /add's
    sender_id follows, so no such owner can exist)."""
    ref = await _seed(storage_view, "u1", "s1")

    resp = await client.post("/api/v2/memory/delete", json={"user_id": user_id})

    assert resp.status_code == 422
    assert await _md_ids(storage_view, ref) == {ref.entry_id}


async def test_failpoint_exits_137_and_the_resend_finishes(
    client: AsyncClient, storage_view: StorageView, tmp_path: Path
) -> None:
    """A20 / R15: a crash right after the SQLite step leaves md behind; the
    same request sent again removes it (owners found by scanning)."""
    ref = await _seed(storage_view, "u1", "s1")
    script = textwrap.dedent(
        """
        import asyncio
        from everos.config import load_settings
        from everos.service import build_application
        from tests.fakes import make_providers

        async def main():
            app = build_application(load_settings(), providers=make_providers())
            await app.memory.delete(
                app_id="default", project_id="default",
                user_id=None, agent_id=None, session_id="s1",
            )

        asyncio.run(main())
        """
    )
    env = os.environ | {
        "EVEROS_ROOT": str(tmp_path),
        "EVEROS_TEST_FAILPOINTS": "delete.after_sqlite",
        "PYTHONPATH": str(_REPO),
    }
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        env=env,
        cwd=_REPO,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(proc.communicate(), 120)

    assert proc.returncode == 137, stderr.decode()[-2000:]
    assert (
        await SqliteMemcellStore(storage_view.sqlite.memcell).find_by_ids(["mc_s1_u1"])
        == []
    )
    assert await _md_ids(storage_view, ref) == {ref.entry_id}  # not reached yet

    resp = await client.post("/api/v2/memory/delete", json={"session_id": "s1"})

    assert resp.json()["data"]["count"] == 1
    assert await _md_ids(storage_view, ref) == set()
    assert await _index_ids(storage_view) == set()


async def test_crash_after_memory_delete_leaves_no_session_input(
    storage_view: StorageView, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash after deleting the memories must leave no raw session input."""
    monkeypatch.setenv("EVEROS_MEMORIZE__INPUT_LOG__ENABLED", "true")
    await storage_view.create_schema()
    ref = await _seed(storage_view, "u1", "s1")
    script = textwrap.dedent(
        """
        import asyncio
        import os
        from everos.config import load_settings
        from everos.service import build_application
        from everos.service.memory._delete import Deleter
        from tests.fakes import make_providers

        delete = Deleter.delete

        async def crash_after_delete(self, **kwargs):
            await delete(self, **kwargs)
            os._exit(137)

        Deleter.delete = crash_after_delete

        async def main():
            app = build_application(load_settings(), providers=make_providers())
            for session in ("s1", "s2"):
                await app.memory.log_add(
                    {"session_id": session, "messages": [{"content": "raw input"}]},
                    request_id=session,
                )
            await app.memory.delete(
                app_id="default", project_id="default",
                user_id=None, agent_id=None, session_id="s1",
            )

        asyncio.run(main())
        """
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        env=os.environ | {"PYTHONPATH": str(_REPO)},
        cwd=_REPO,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(proc.communicate(), 120)

    assert proc.returncode == 137, stderr.decode()[-2000:]
    assert await _md_ids(storage_view, ref) == set()
    async with build_application(load_settings(), providers=make_providers()):
        log_dir = tmp_path / "default_app" / "default_project" / ".input_log"
        logged_sessions = []
        for path in log_dir.glob("*.jsonl"):
            contents = await asyncio.to_thread(path.read_text, encoding="utf-8")
            logged_sessions.extend(
                json.loads(line)["session_id"] for line in contents.splitlines()
            )
        assert logged_sessions == ["s2"]


async def test_by_ids_deletes_a_merged_episode_and_its_sources(
    client: AsyncClient, storage_view: StorageView
) -> None:
    """B3 / B6 / B10: list a merged episode (no session), delete it by id:
    it and the sources merged into it leave md, the index and /get."""
    source = await _seed(storage_view, "u1", "s1")
    store = MarkdownEpisodeStore(storage_view.root)
    (merged,) = await store.append_many(
        _scope("u1"),
        [
            Episode(
                owner_id="u1",
                episode="what s1 was about",
                timestamp=_TS,
                subject="s",
                summary="s",
                parent_id="cl_1",
                parent_type="cluster",
            )
        ],
        only_if=NO_SOURCE_CHECK,
    )
    await store.deprecate(
        _scope("u1"),
        entries=[(source.md_path, source.entry_id)],
        replaced_by=merged.entry_id,
        only_if=NO_SOURCE_CHECK,
    )
    row = (await storage_view.repos.episode.scan())[0]
    await storage_view.repos.episode.upsert(
        [
            row.model_copy(
                update={
                    "id": merged.id,
                    "entry_id": merged.entry_id,
                    "session_id": None,
                    "parent_type": "cluster",
                }
            )
        ]
    )
    listed = await client.post(
        "/api/v2/memory/get", json={"user_id": "u1", "memory_type": "episode"}
    )
    assert {e["session_id"] for e in listed.json()["data"]["episodes"]} == {None, "s1"}

    resp = await client.post(
        "/api/v2/memory/delete_by_ids",
        json={"memory_type": "episode", "memory_ids": [merged.id]},
    )

    assert resp.status_code == 200
    assert resp.json()["data"] == {
        "memory_type": "episode",
        "success": True,
        "deleted": 1,
    }
    assert await _md_ids(storage_view, source) == set()
    assert await _index_ids(storage_view) == set()


@pytest.mark.parametrize("api_version", ["v1", "v2"])
async def test_by_ids_owner_guard_and_count(
    client: AsyncClient, storage_view: StorageView, api_version: str
) -> None:
    """An owner guard preserves foreign md/index/get; null keeps id-only deletes."""
    own = await _seed(storage_view, "u1", "own")
    foreign = await _seed(storage_view, "u10", "foreign")
    path = f"/api/{api_version}/memory/delete_by_ids"
    body = {
        "memory_type": "episode",
        "memory_ids": [foreign.id, own.id, own.id, "u1_ep_20200101_9999"],
        "user_id": "u1",
    }
    response = await client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["data"] == {
        "memory_type": "episode",
        "success": True,
        "deleted": 1,
    }
    assert await _md_ids(storage_view, own) == set()
    assert await _md_ids(storage_view, foreign) == {foreign.entry_id}
    assert await _index_ids(storage_view) == {foreign.id}
    listed = await client.post(
        f"/api/{api_version}/memory/get",
        json={"user_id": "u10", "memory_type": "episode"},
    )
    assert listed.status_code == 200
    assert {e["id"] for e in listed.json()["data"]["episodes"]} == {foreign.id}
    repeated = await client.post(path, json=body)
    assert repeated.status_code == 200
    assert repeated.json()["data"]["deleted"] == 0
    assert await _md_ids(storage_view, foreign) == {foreign.entry_id}
    assert await _index_ids(storage_view) == {foreign.id}
    unguarded = await client.post(path, json=body | {"user_id": None})
    assert unguarded.status_code == 200
    assert unguarded.json()["data"]["deleted"] == 1
    assert await _md_ids(storage_view, foreign) == set()
    assert await _index_ids(storage_view) == set()
