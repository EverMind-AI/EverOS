"""Unit tests for knowledge CRUD service functions.

White-box surfaces mocked:
    ``documents`` repo (get_by_doc_id, list_documents, upsert_from_handler)
    ``topics`` repo (get_topics_by_doc_id, get_topics_by_ids,
                     count_by_doc_id)
    ``anyio.Path.is_dir`` + ``anyio.to_thread.run_sync`` for delete_document.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from everalgo.types import ParsedContent

from everos.core.errors import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    PathTraversalError,
    TopicNotFoundError,
)
from everos.core.utils.datetime import get_utc_now
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.sqlite._repos.knowledge import DocumentListPage
from everos.infra.persistence.sqlite._tables.knowledge import (
    KnowledgeDocumentRow,
    KnowledgeTopicRow,
)
from everos.service.knowledge import (
    DeleteResult,
    DocumentDetail,
    DocumentListResult,
    PatchResult,
    TopicDetail,
)
from tests.fakes import make_knowledge_service

_MOD = "everos.service.knowledge._documents"
_STORE = "everos.infra.persistence.markdown.knowledge_store"

# ── Helpers ───────────────────────────────────────────────────────────────────


def _doc_row(
    doc_id: str = "d_testdoc00001",
    category_id: str = "Technology",
    title: str = "Test Doc",
    summary: str = "A test document.",
    source_name: str | None = "test.pdf",
    source_type: str | None = "file",
    md_path: str = "/tmp/knowledge/Technology/d_testdoc00001",
) -> KnowledgeDocumentRow:
    now = get_utc_now()
    return KnowledgeDocumentRow(
        doc_id=doc_id,
        app_id="app1",
        project_id="proj1",
        category_id=category_id,
        title=title,
        summary=summary,
        source_name=source_name,
        source_type=source_type,
        md_path=md_path,
        created_at=now,
        updated_at=now,
    )


def _topic_row(
    node_id: str = "n_topic0001",
    doc_id: str = "d_testdoc00001",
    topic_index: int = 1,
    topic_name: str = "Introduction",
    topic_path: str = "Test Doc > Introduction",
    depth: int = 1,
    parent_node_id: str | None = None,
    children_node_ids: str | None = None,
    content_labels: str | None = None,
) -> KnowledgeTopicRow:
    now = get_utc_now()
    return KnowledgeTopicRow(
        node_id=node_id,
        doc_id=doc_id,
        app_id="app1",
        project_id="proj1",
        category_id="Technology",
        topic_index=topic_index,
        topic_name=topic_name,
        topic_path=topic_path,
        depth=depth,
        parent_node_id=parent_node_id,
        children_node_ids=children_node_ids,
        summary="Intro summary.",
        content="Intro content.",
        content_labels=content_labels,
        md_path="/tmp/knowledge/Technology/d_testdoc00001",
        created_at=now,
        updated_at=now,
    )


# ── get_document ──────────────────────────────────────────────────────────────


async def test_get_document_success() -> None:
    """Returns DocumentDetail with topics mapped from node_id → topic_id."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_topic_repo = MagicMock()
    doc = _doc_row()
    topics = [
        _topic_row(node_id="n_001", topic_index=1),
        _topic_row(node_id="n_002", topic_index=2, topic_name="Background"),
    ]

    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=doc)
    mock_topic_repo.get_topics_by_doc_id = AsyncMock(return_value=topics)

    result = await make_knowledge_service(
        documents=mock_doc_repo,
        topics=mock_topic_repo,
    ).get_document("d_testdoc00001", "app1", "proj1")

    assert isinstance(result, DocumentDetail)
    assert result.doc_id == "d_testdoc00001"
    assert result.category_id == "Technology"
    assert result.title == "Test Doc"
    assert len(result.topics) == 2
    assert result.topics[0].topic_id == "n_001"
    assert result.topics[1].topic_id == "n_002"
    assert result.topics[1].topic_name == "Background"
    mock_doc_repo.get_by_doc_id.assert_awaited_once_with("d_testdoc00001")
    mock_topic_repo.get_topics_by_doc_id.assert_awaited_once_with("d_testdoc00001")


async def test_get_document_not_found() -> None:
    """Raises DocumentNotFoundError when the doc_id does not exist."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)

    with pytest.raises(DocumentNotFoundError):
        await make_knowledge_service(
            documents=mock_doc_repo,
        ).get_document("d_missing", "app1", "proj1")


# ── get_topic ─────────────────────────────────────────────────────────────────


async def test_get_topic_success() -> None:
    """Returns TopicDetail with parsed JSON children_node_ids and content_labels."""
    mock_topic_repo = MagicMock()
    children = ["n_child1", "n_child2"]
    labels = ["concept", "definition"]
    topic = _topic_row(
        node_id="n_001",
        parent_node_id="n_root",
        children_node_ids=json.dumps(children),
        content_labels=json.dumps(labels),
    )

    mock_topic_repo.get_topics_by_ids = AsyncMock(return_value=[topic])

    result = await make_knowledge_service(
        topics=mock_topic_repo,
    ).get_topic("n_001", "app1", "proj1")

    assert isinstance(result, TopicDetail)
    assert result.topic_id == "n_001"
    assert result.parent_topic_id == "n_root"
    assert result.children_topic_ids == children
    assert result.content_labels == labels
    mock_topic_repo.get_topics_by_ids.assert_awaited_once_with(["n_001"])


async def test_get_topic_empty_json_fields() -> None:
    """Returns empty lists when children_node_ids and content_labels are None."""
    mock_topic_repo = MagicMock()
    topic = _topic_row(node_id="n_leaf", children_node_ids=None, content_labels=None)

    mock_topic_repo.get_topics_by_ids = AsyncMock(return_value=[topic])

    result = await make_knowledge_service(
        topics=mock_topic_repo,
    ).get_topic("n_leaf", "app1", "proj1")

    assert result.children_topic_ids == []
    assert result.content_labels == []
    assert result.parent_topic_id is None


async def test_get_topic_not_found() -> None:
    """Raises TopicNotFoundError when topic_id does not exist."""
    mock_topic_repo = MagicMock()
    mock_topic_repo.get_topics_by_ids = AsyncMock(return_value=[])

    with pytest.raises(TopicNotFoundError):
        await make_knowledge_service(
            topics=mock_topic_repo,
        ).get_topic("n_missing", "app1", "proj1")


# ── delete_document ───────────────────────────────────────────────────────────


async def test_delete_document_success(tmp_path: Path) -> None:
    """Removes the indexed document's directory; reports the catalog's count."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_topic_repo = MagicMock()
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    doc = _doc_row(md_path=str((doc_dir / "index.md").relative_to(root.root)))
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=doc)
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_topic_repo.count_by_doc_id = AsyncMock(return_value=3)
    mock_topic_repo.delete_by_doc_id = AsyncMock(return_value=2)

    result = await make_knowledge_service(
        documents=mock_doc_repo, topics=mock_topic_repo, root=root
    ).delete_document("d_testdoc00001", "app1", "proj1")

    assert isinstance(result, DeleteResult)
    assert result.doc_id == "d_testdoc00001"
    assert result.deleted_topics == 3
    assert not doc_dir.exists()


async def test_delete_document_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Returns deleted_topics=0 without error when document does not exist."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)

    result = await make_knowledge_service(
        documents=mock_doc_repo,
    ).delete_document("d_missing", "app1", "proj1")

    assert isinstance(result, DeleteResult)
    assert result.doc_id == "d_missing"
    assert result.deleted_topics == 0


async def test_delete_document_removes_dir_before_the_index_has_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document created a moment ago has a directory but no SQLite row yet
    (the cascade trails the markdown by seconds). Delete must still remove the
    directory — and only that directory — and report the topic files it held.
    """
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    kdir = tmp_path / "app1" / "proj1" / "knowledge"
    doc_dir = kdir / "Technology" / "Release_checklist_d_lagging00001"
    doc_dir.mkdir(parents=True)
    (doc_dir / "index.md").write_text("---\ndoc_id: d_lagging00001\n---\n")
    (doc_dir / "1_before.md").write_text("# before\n")
    (doc_dir / "2_after.md").write_text("# after\n")
    sibling = kdir / "Technology" / "Other_notes_d_sibling000001"
    sibling.mkdir()
    (sibling / "index.md").write_text("---\ndoc_id: d_sibling000001\n---\n")
    (kdir / ".taxonomy.md").write_text("# taxonomy\n")

    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)
    result = await make_knowledge_service(
        documents=mock_doc_repo,
    ).delete_document("d_lagging00001", "app1", "proj1")

    assert result.deleted_topics == 2
    assert not doc_dir.exists()
    assert sibling.is_dir()
    assert (kdir / ".taxonomy.md").exists()


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_delete_document_rejects_unreadable_category(tmp_path: Path) -> None:
    """An unreadable category cannot make delete report that the doc is gone."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    category = doc_dir.parent
    category.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            await make_knowledge_service(
                documents=mock_doc_repo, root=root
            ).delete_document("d_testdoc00001", "app1", "proj1")
    finally:
        category.chmod(0o755)

    assert doc_dir.is_dir()
    assert (doc_dir / "index.md").is_file()
    assert (doc_dir / "1_intro.md").is_file()
    mock_doc_repo.forget_document.assert_not_awaited()


async def test_delete_document_does_not_forget_catalog_on_scan_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A category enumeration error aborts before the catalog is cleared."""
    from everos.infra.persistence.markdown import knowledge_store as store_mod

    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    mock_doc_repo.get_by_doc_id = AsyncMock(
        return_value=_doc_row(
            md_path=str((doc_dir / "index.md").relative_to(root.root))
        )
    )
    mock_topic_repo = MagicMock()
    mock_topic_repo.count_by_doc_id = AsyncMock(return_value=2)

    real_scandir = os.scandir

    def deny(path: object):  # type: ignore[no-untyped-def]
        if Path(path) == doc_dir.parent:
            raise PermissionError(13, "Permission denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(store_mod.os, "scandir", deny)

    with pytest.raises(PermissionError):
        await make_knowledge_service(
            documents=mock_doc_repo, topics=mock_topic_repo, root=root
        ).delete_document("d_testdoc00001", "app1", "proj1")

    assert doc_dir.is_dir()
    mock_doc_repo.forget_document.assert_not_awaited()


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_delete_document_retries_after_permissions_recover(
    tmp_path: Path,
) -> None:
    """After read access returns, the same delete call removes the document."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    category = doc_dir.parent
    service = make_knowledge_service(documents=mock_doc_repo, root=root)

    category.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            await service.delete_document("d_testdoc00001", "app1", "proj1")
    finally:
        category.chmod(0o755)

    assert doc_dir.is_dir()
    assert mock_doc_repo.forget_document.await_count == 0

    result = await service.delete_document("d_testdoc00001", "app1", "proj1")

    assert result.deleted_topics == 1
    assert not doc_dir.exists()
    mock_doc_repo.forget_document.assert_awaited_once_with(
        app_id="app1", project_id="proj1", doc_id="d_testdoc00001"
    )


@pytest.mark.parametrize("doc_id", ["d_absent0000001", "*", "*/_original"])
async def test_delete_document_unindexed_id_not_on_disk_removes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, doc_id: str
) -> None:
    """No row and no directory for the id → nothing is touched, including
    when the id looks like a glob pattern or a path: the name match is literal.
    """
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    kdir = tmp_path / "app1" / "proj1" / "knowledge"
    sibling = kdir / "Technology" / "Other_notes_d_sibling000001"
    sibling.mkdir(parents=True)
    (sibling / "index.md").write_text("---\ndoc_id: d_sibling000001\n---\n")
    (sibling / "_original").mkdir()

    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)
    result = await make_knowledge_service(
        documents=mock_doc_repo,
    ).delete_document(doc_id, "app1", "proj1")

    assert result.deleted_topics == 0
    assert (sibling / "index.md").exists()
    assert (sibling / "_original").is_dir()


# ── list_documents ────────────────────────────────────────────────────────────


async def test_list_documents_returns_paginated_result() -> None:
    """Returns DocumentListResult with correct pagination metadata."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_topic_repo = MagicMock()
    rows = [
        _doc_row(doc_id="d_doc1", title="Alpha"),
        _doc_row(doc_id="d_doc2", title="Beta"),
    ]
    page_result = DocumentListPage(rows=rows, total=10)

    mock_doc_repo.list_documents = AsyncMock(return_value=page_result)
    mock_topic_repo.count_by_doc_id = AsyncMock(return_value=4)

    result = await make_knowledge_service(
        documents=mock_doc_repo,
        topics=mock_topic_repo,
    ).list_documents(
        "app1",
        "proj1",
        category_id=None,
        page=2,
        page_size=2,
        sort_by="title",
        sort_order="asc",
    )

    assert isinstance(result, DocumentListResult)
    assert result.total == 10
    assert result.page == 2
    assert result.page_size == 2
    assert len(result.documents) == 2
    assert result.documents[0].doc_id == "d_doc1"
    assert result.documents[0].topic_count == 4
    assert result.documents[1].doc_id == "d_doc2"
    mock_doc_repo.list_documents.assert_awaited_once_with(
        app_id="app1",
        project_id="proj1",
        category_id=None,
        page=2,
        page_size=2,
        sort_by="title",
        sort_order="asc",
    )


# ── patch_document ────────────────────────────────────────────────────────────


async def test_patch_document_title_updates_correctly(tmp_path: Path) -> None:
    """Rewrites the title in the markdown and records it in the catalog."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    md_path = str((doc_dir / "index.md").relative_to(root.root))
    doc = _doc_row(title="Old Title", md_path=md_path)

    with patch(f"{_MOD}.get_utc_now") as mock_now:
        mock_doc_repo.get_by_doc_id = AsyncMock(return_value=doc)
        mock_doc_repo.upsert_from_handler = AsyncMock(return_value=None)
        fixed_now = get_utc_now()
        mock_now.return_value = fixed_now

        result = await make_knowledge_service(
            documents=mock_doc_repo, root=root
        ).patch_document("d_testdoc00001", "app1", "proj1", title="New Title")

    assert isinstance(result, PatchResult)
    assert result.doc_id == "d_testdoc00001"
    assert result.updated_fields == ["title"]
    assert result.updated_at == fixed_now
    assert "title: New Title" in (doc_dir / "index.md").read_text()
    (payload,) = mock_doc_repo.upsert_from_handler.await_args.args
    assert payload.title == "New Title" and payload.md_path == md_path


async def test_patch_document_no_changes_returns_empty_fields() -> None:
    """Returns PatchResult with empty updated_fields when nothing changed."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    doc = _doc_row(title="Same Title", category_id="Technology")

    with (
        patch(f"{_MOD}.get_utc_now") as mock_now,
    ):
        mock_doc_repo.get_by_doc_id = AsyncMock(return_value=doc)
        mock_doc_repo.upsert_from_handler = AsyncMock(return_value=None)
        mock_now.return_value = get_utc_now()

        result = await make_knowledge_service(
            documents=mock_doc_repo,
        ).patch_document(
            "d_testdoc00001",
            "app1",
            "proj1",
            title="Same Title",
            category_id="Technology",
        )

    assert result.updated_fields == []
    mock_doc_repo.upsert_from_handler.assert_not_awaited()


async def test_patch_document_not_found_raises(tmp_path: Path) -> None:
    """Raises DocumentNotFoundError when doc_id does not exist in SQLite or md."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=None)

    with pytest.raises(DocumentNotFoundError):
        await make_knowledge_service(
            documents=mock_doc_repo, root=tmp_path
        ).patch_document("d_missing", "app1", "proj1", title="New")


# ── patch_document: category move containment ────────────────────────────────


def _lay_out_doc(root: MemoryRoot, category: str) -> Path:
    """Create ``knowledge/<category>/Doc_<id>/`` on disk; return the doc dir."""
    doc_dir = root.knowledge_dir("app1", "proj1") / category / "Doc_d_testdoc00001"
    doc_dir.mkdir(parents=True)
    (doc_dir / "index.md").write_text("---\ntitle: Test Doc\n---\n")
    (doc_dir / "1_intro.md").write_text("---\ncategory_id: Technology\n---\n")
    return doc_dir


async def _patch_category(root: MemoryRoot, md_path: str, category_id: str) -> None:
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    doc = _doc_row(md_path=md_path)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=doc)
    mock_doc_repo.upsert_from_handler = AsyncMock(return_value=None)
    await make_knowledge_service(documents=mock_doc_repo, root=root).patch_document(
        "d_testdoc00001", "app1", "proj1", category_id=category_id
    )


@pytest.mark.parametrize(
    ("category_id", "expected_dir"),
    [("Research Notes", "Research_Notes"), ("..", "Others"), (".", "Others")],
)
async def test_patch_document_category_move_stays_in_knowledge(
    tmp_path: Path, category_id: str, expected_dir: str
) -> None:
    """``.``/``..`` fall back to ``Others`` like the create path does."""
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    md_path = str((doc_dir / "index.md").relative_to(root.root))

    await _patch_category(root, md_path, category_id)

    knowledge_dir = root.knowledge_dir("app1", "proj1")
    moved = knowledge_dir / expected_dir / "Doc_d_testdoc00001"
    assert (moved / "index.md").is_file()
    assert (moved / "1_intro.md").is_file()
    assert not doc_dir.exists()
    assert not (knowledge_dir.parent / "Doc_d_testdoc00001").exists()


async def test_patch_document_category_move_repairs_escaped_doc(
    tmp_path: Path,
) -> None:
    """A doc an earlier ``..`` move left outside ``knowledge/`` is moved back."""
    root = MemoryRoot(tmp_path)
    knowledge_dir = root.knowledge_dir("app1", "proj1")
    knowledge_dir.mkdir(parents=True)
    escaped = knowledge_dir.parent / "Doc_d_testdoc00001"
    escaped.mkdir()
    (escaped / "index.md").write_text("---\ntitle: Test Doc\n---\n")
    md_path = str(
        knowledge_dir.relative_to(root.root) / ".." / escaped.name / "index.md"
    )

    await _patch_category(root, md_path, "Science")

    assert (knowledge_dir / "Science" / escaped.name / "index.md").is_file()
    assert not escaped.exists()


async def test_patch_document_category_move_rejects_escaping_target(
    tmp_path: Path,
) -> None:
    """A category dir symlinked out of ``knowledge/`` trips the backstop."""
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    outside = tmp_path / "outside"
    outside.mkdir()
    (root.knowledge_dir("app1", "proj1") / "Others").symlink_to(outside)
    md_path = str((doc_dir / "index.md").relative_to(root.root))

    with pytest.raises(PathTraversalError):
        await _patch_category(root, md_path, "..")

    assert doc_dir.is_dir()
    assert not any(outside.iterdir())


# ── scope: doc_id / topic_id alone do not open another app or project ────────


@pytest.mark.parametrize(("app_id", "project_id"), [("app2", "proj1"), ("app1", "p2")])
async def test_a_document_of_another_scope_is_not_found(
    app_id: str, project_id: str
) -> None:
    """The listings leave it out; the doc_id-keyed reads must too."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=_doc_row())

    with pytest.raises(DocumentNotFoundError):
        await make_knowledge_service(documents=mock_doc_repo).get_document(
            "d_testdoc00001", app_id, project_id
        )


async def test_a_topic_of_another_scope_is_not_found() -> None:
    mock_topic_repo = MagicMock()
    mock_topic_repo.get_topics_by_ids = AsyncMock(return_value=[_topic_row()])

    with pytest.raises(TopicNotFoundError):
        await make_knowledge_service(topics=mock_topic_repo).get_topic(
            "n_topic0001", "app2", "proj1"
        )


async def test_delete_from_another_scope_leaves_the_document(tmp_path: Path) -> None:
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_topic_repo = MagicMock()
    root = MemoryRoot(tmp_path)
    doc_dir = _lay_out_doc(root, "Technology")
    doc = _doc_row(md_path=str((doc_dir / "index.md").relative_to(root.root)))
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=doc)
    mock_topic_repo.count_by_doc_id = AsyncMock(return_value=3)

    result = await make_knowledge_service(
        documents=mock_doc_repo, topics=mock_topic_repo, root=root
    ).delete_document("d_testdoc00001", "app2", "proj1")

    assert result.deleted_topics == 0
    assert doc_dir.exists()


async def test_patch_from_another_scope_is_not_found(tmp_path: Path) -> None:
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=_doc_row())
    mock_doc_repo.upsert_from_handler = AsyncMock(return_value=None)
    root = MemoryRoot(tmp_path)
    _lay_out_doc(root, "Technology")

    with pytest.raises(DocumentNotFoundError):
        await make_knowledge_service(documents=mock_doc_repo, root=root).patch_document(
            "d_testdoc00001", "app2", "proj1", title="Taken"
        )
    mock_doc_repo.upsert_from_handler.assert_not_awaited()


async def test_replace_from_another_scope_is_not_found() -> None:
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=_doc_row())

    with pytest.raises(DocumentNotFoundError):
        await make_knowledge_service(documents=mock_doc_repo).replace_document(
            doc_id="d_testdoc00001",
            parsed=ParsedContent(text="new body"),
            title="Taken",
            app_id="app2",
            project_id="proj1",
        )


@pytest.mark.parametrize(
    ("app_id", "hint"), [("app1", "use PUT"), ("app2", "choose another doc_id")]
)
async def test_a_taken_doc_id_says_whether_put_can_replace_it(
    tmp_path: Path, app_id: str, hint: str
) -> None:
    """doc_id is unique everywhere; PUT would answer 404 from another scope."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.forget_document = AsyncMock(return_value=None)
    mock_doc_repo.doc_id_exists = AsyncMock(return_value=True)
    mock_doc_repo.get_by_doc_id = AsyncMock(return_value=_doc_row())

    with pytest.raises(DuplicateDocumentError, match=hint):
        await make_knowledge_service(
            documents=mock_doc_repo, root=tmp_path
        ).create_document(
            parsed=ParsedContent(text="body"),
            title="Taken",
            doc_id="d_testdoc00001",
            app_id=app_id,
            project_id="proj1",
        )
