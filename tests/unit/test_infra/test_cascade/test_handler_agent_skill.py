"""Tests for :class:`AgentSkillHandler` — whole-file skill reconcile.

Skill is the only kind that doesn't go through ``BaseDailyLogHandler``:
no entries, no per-entry diff. The digest is ``content_sha256`` over
the whole skill (name + description + body + references_content +
confidence + maturity_score); the handler reads ``SKILL.md`` + every
``references/*.md`` sibling and upserts one row per skill. These
tests build the directory layout on disk and verify the resulting
row + the delete path.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest
import yaml

from everos.component.embedding import EmbeddingProvider
from everos.component.tokenizer import Tokenizer
from everos.infra.cascade._projections import AgentSkillHandler
from everos.infra.persistence import MemoryRoot
from everos.infra.persistence.index import All, Comparison, Predicate, all_of, eq, ne
from everos.infra.persistence.markdown import AgentSkillWriter
from everos.infra.persistence.records import AgentSkill
from tests.fakes import Storage, handler_deps, index_repositories


class _StubTokenizer(Tokenizer):
    def tokenize(self, text: str) -> list[str]:
        return [tok for tok in text.split() if tok]

    def tokenize_batch(self, texts):  # type: ignore[no-untyped-def]
        return [self.tokenize(t) for t in texts]


class _StubEmbedder(EmbeddingProvider):
    dim = 1024

    async def embed(self, text: str) -> list[float]:
        return [0.0] * self.dim

    async def embed_batch(self, texts):  # type: ignore[no-untyped-def]
        return [await self.embed(t) for t in texts]


class _CountingEmbedder(_StubEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        return await super().embed(text)


class _FakeSkillRepo:
    def __init__(self) -> None:
        self.rows: dict[str, AgentSkill] = {}
        self.upserts: list[list[AgentSkill]] = []
        self.deletes: list[str] = []
        self.predicate_deletes: list[str] = []

    async def find_one_where(self, where: Any) -> AgentSkill | None:
        wanted = {c.field: c.value for c in where.children}
        row = self.rows.get(wanted["id"])
        if row is None or (row.app_id, row.project_id) != (
            wanted["app_id"],
            wanted["project_id"],
        ):
            return None
        return row

    async def upsert(self, rows: list[AgentSkill]) -> None:
        self.upserts.append(list(rows))
        for row in rows:
            self.rows[row.id] = row

    async def find_by_md_path(self, md_path: str) -> AgentSkill | None:
        return next((row for row in self.rows.values() if row.md_path == md_path), None)

    async def delete_by_md_path(self, md_path: str) -> int:
        self.deletes.append(md_path)
        return 1

    async def find_where(self, predicate: Predicate, *, limit: int) -> list[AgentSkill]:
        """In-memory equivalent for the handler's neutral predicate."""
        if isinstance(predicate, All):
            values = {
                child.field: child.value
                for child in predicate.children
                if isinstance(child, Comparison)
            }
            md_lit = values.get("md_path")
            id_lit = values.get("id")
            return [
                r for r in self.rows.values() if r.md_path == md_lit and r.id != id_lit
            ][:limit]
        raise NotImplementedError(f"fake repo doesn't handle {predicate!r}")

    async def delete(self, predicate: Predicate) -> None:
        self.predicate_deletes.append(predicate)
        if isinstance(predicate, All):
            values = {
                child.field: child.value
                for child in predicate.children
                if isinstance(child, Comparison)
            }
            md_lit = values.get("md_path")
            id_lit = values.get("id")
            self.rows = {
                rid: row
                for rid, row in self.rows.items()
                if not (row.md_path == md_lit and row.id != id_lit)
            }
            return
        raise NotImplementedError(f"fake repo doesn't handle {predicate!r}")


@pytest.fixture
def memory_root(tmp_path: Path) -> MemoryRoot:
    mr = MemoryRoot(tmp_path)
    mr.ensure()
    return mr


@pytest.fixture
def fake_repo(monkeypatch: pytest.MonkeyPatch) -> _FakeSkillRepo:
    """Patch the module-level repo the handler references."""

    repo = _FakeSkillRepo()
    return repo


async def _write_skill(
    memory_root: MemoryRoot, agent_id: str, name: str, *, body: str
) -> str:
    """Create a SKILL.md via the real writer, return the relative md_path."""
    from everos.infra.persistence.markdown import AgentSkillFrontmatter

    writer = AgentSkillWriter(memory_root)
    fm = AgentSkillFrontmatter(
        id=f"skill_{name}",
        agent_id=agent_id,
        name=name,
        description="Scan a contract draft for risk clauses.",
        confidence=0.8,
        maturity_score=0.6,
        source_case_ids=["ac_1", "ac_2"],
    )
    await writer.write_main(agent_id, name, frontmatter=fm, body=body)
    return f"default_app/default_project/agents/{agent_id}/skills/skill_{name}/SKILL.md"


async def test_handle_added_or_modified_upserts_typed_row(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    md_path = await _write_skill(
        memory_root, "a1", "contract_scan", body="step one\nstep two\n"
    )

    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    outcome = await handler.handle_added_or_modified(md_path)

    assert outcome.upserted == 1
    assert outcome.deleted == 0
    row = fake_repo.upserts[0][0]
    assert row.id == "a1_contract_scan"
    assert row.owner_id == "a1"
    assert row.owner_type == "agent"
    assert row.name == "contract_scan"
    assert row.description.startswith("Scan a contract draft")
    assert row.description_tokens.startswith("Scan a contract draft")
    assert row.confidence == pytest.approx(0.8)
    assert row.maturity_score == pytest.approx(0.6)
    assert row.source_case_ids == ["ac_1", "ac_2"]
    assert row.md_path == md_path
    assert len(row.vector) == 1024
    # Body content lands in the ``content`` column.
    assert "step one" in row.content
    assert "step two" in row.content


async def test_references_md_concatenated_into_content(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """references/*.md siblings are appended to ``content`` deterministically."""
    md_path = await _write_skill(memory_root, "a1", "skill_x", body="main body text")
    # Drop two reference files into the skill dir.
    refs_dir = (
        memory_root.root
        / "default_app/default_project/agents/a1/skills/skill_skill_x/references"
    )
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "b.md").write_text("reference B content\n", encoding="utf-8")
    (refs_dir / "a.md").write_text("reference A content\n", encoding="utf-8")

    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    await handler.handle_added_or_modified(md_path)
    content = fake_repo.upserts[0][0].content

    # Body comes first, references sorted by filename (a.md then b.md).
    assert content.index("main body text") < content.index("reference A content")
    assert content.index("reference A content") < content.index("reference B content")


async def test_renaming_skill_via_frontmatter_clears_old_row(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """User edits SKILL.md frontmatter.name; the LanceDB row id changes.

    skill_id is derived from ``frontmatter.name`` (``<owner_id>_<name>``).
    When the user edits the name in place — common when refining a skill
    title without moving the file — the new id differs from the old, so
    a plain ``upsert([new_row])`` would leave the old row behind and a
    subsequent search would return both. The handler must sweep the
    stale row by ``md_path = ? AND id != new_id`` before the upsert.
    """
    # First pass: write the original SKILL.md and let cascade index it.
    md_path = await _write_skill(memory_root, "a1", "old_name", body="step one\n")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    await handler.handle_added_or_modified(md_path)
    assert fake_repo.rows == {"a1_old_name": fake_repo.rows["a1_old_name"]}

    # Second pass: simulate the user editing frontmatter.name in place
    # (md_path unchanged, only the name field flips).
    absolute = memory_root.root / md_path
    text = absolute.read_text(encoding="utf-8")
    absolute.write_text(text.replace("name: old_name", "name: new_name"))

    outcome = await handler.handle_added_or_modified(md_path)

    assert outcome.upserted == 1
    assert outcome.deleted == 1
    # Old id is gone, new id is present, exactly one row survives.
    assert list(fake_repo.rows.keys()) == ["a1_new_name"]
    # The sweep predicate references the *new* id with the same md_path.
    assert fake_repo.predicate_deletes == [
        all_of(eq("md_path", md_path), ne("id", "a1_new_name"))
    ]


@pytest.mark.parametrize(
    "added_first", [True, False], ids=["new-then-old", "old-then-new"]
)
async def test_directory_rename_keeps_the_row_at_the_new_path_in_real_lancedb(
    memory_root: MemoryRoot, storage: Storage, added_first: bool
) -> None:
    """A directory rename moves the row instead of being erased by old-path delete."""
    md_path = await _write_skill(
        memory_root, "a1", "contract_scan", body="step one\nstep two\n"
    )
    embedder = _CountingEmbedder()
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=embedder,
            index=storage.repos,
        )
    )
    assert (await handler.handle_added_or_modified(md_path)).upserted == 1
    assert embedder.calls == 1

    old_dir = memory_root.root / Path(md_path).parent
    new_dir = old_dir.with_name("skill_renamed")
    old_dir.rename(new_dir)
    new_md_path = "default_app/default_project/agents/a1/skills/skill_renamed/SKILL.md"

    if added_first:
        assert (await handler.handle_added_or_modified(new_md_path)).upserted == 1
        assert (await handler.handle_deleted(md_path)).deleted == 0
    else:
        # The old-path delete already sees the surviving new path and moves
        # the row there; the following add then has nothing left to do.
        deleted = await handler.handle_deleted(md_path)
        assert (deleted.upserted, deleted.deleted) == (1, 0)
        assert (await handler.handle_added_or_modified(new_md_path)).skipped == 1

    rows = await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))
    assert len(rows) == 1
    assert rows[0].md_path == new_md_path
    assert embedder.calls == 1


async def test_copy_then_delete_original_preserves_surviving_skill(
    memory_root: MemoryRoot, storage: Storage
) -> None:
    """A staged copy migration must not lose the surviving skill's row."""
    md_path = await _write_skill(
        memory_root, "a1", "contract_scan", body="step one\nstep two\n"
    )
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=storage.repos,
        )
    )
    assert (await handler.handle_added_or_modified(md_path)).upserted == 1

    original_dir = memory_root.root / Path(md_path).parent
    copy_dir = original_dir.with_name("skill_copy")
    shutil.copytree(original_dir, copy_dir)
    copy_md_path = "default_app/default_project/agents/a1/skills/skill_copy/SKILL.md"
    assert (await handler.handle_added_or_modified(copy_md_path)).skipped == 1
    assert (memory_root.root / Path(md_path)).is_file()

    shutil.rmtree(original_dir)
    outcome = await handler.handle_deleted(md_path)

    assert outcome.deleted == 0
    rows = await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))
    assert len(rows) == 1
    assert rows[0].md_path == copy_md_path


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_delete_preserves_row_when_survivor_scan_is_incomplete(
    memory_root: MemoryRoot, storage: Storage
) -> None:
    """An unreadable skills dir must not make the survivor scan look empty."""
    md_path = await _write_skill(
        memory_root, "a1", "contract_scan", body="step one\nstep two\n"
    )
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=storage.repos,
        )
    )
    await handler.handle_added_or_modified(md_path)

    original_dir = memory_root.root / Path(md_path).parent
    copy_dir = original_dir.with_name("skill_copy")
    shutil.copytree(original_dir, copy_dir)
    copy_md_path = "default_app/default_project/agents/a1/skills/skill_copy/SKILL.md"
    assert (await handler.handle_added_or_modified(copy_md_path)).skipped == 1
    shutil.rmtree(original_dir)

    skills_dir = copy_dir.parent
    original_mode = stat.S_IMODE(skills_dir.stat().st_mode)
    skills_dir.chmod(0o300)
    try:
        with pytest.raises(PermissionError):
            await handler.handle_deleted(md_path)
    finally:
        skills_dir.chmod(original_mode)

    rows = await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))
    assert len(rows) == 1
    assert rows[0].md_path == md_path

    outcome = await handler.handle_deleted(md_path)

    assert outcome.deleted == 0
    rows = await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))
    assert len(rows) == 1
    assert rows[0].md_path == copy_md_path


@pytest.mark.parametrize(
    "broken_content",
    [
        "not a skill frontmatter",
        "---\nname: [bad\n---\n",
    ],
    ids=["missing-frontmatter", "invalid-yaml"],
)
async def test_unrelated_malformed_skill_does_not_block_delete(
    memory_root: MemoryRoot, storage: Storage, broken_content: str
) -> None:
    """A provably unrelated broken sibling is skipped, not a delete blocker."""
    md_path = await _write_skill(memory_root, "a1", "contract_scan", body="step one\n")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=storage.repos,
        )
    )
    await handler.handle_added_or_modified(md_path)

    broken = (
        memory_root.root / "default_app/default_project/agents/a1/skills/skill_broken"
    )
    broken.mkdir(parents=True)
    (broken / "SKILL.md").write_text(broken_content, encoding="utf-8")
    shutil.rmtree(memory_root.root / Path(md_path).parent)

    outcome = await handler.handle_deleted(md_path)

    assert outcome.deleted == 1
    assert not await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))


async def test_malformed_same_name_candidate_preserves_the_old_row(
    memory_root: MemoryRoot, storage: Storage
) -> None:
    """A broken candidate that still names this skill is not safe to skip."""
    md_path = await _write_skill(memory_root, "a1", "contract_scan", body="step one\n")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=storage.repos,
        )
    )
    await handler.handle_added_or_modified(md_path)

    broken = (
        memory_root.root / "default_app/default_project/agents/a1/skills/skill_copy"
    )
    broken.mkdir(parents=True)
    (broken / "SKILL.md").write_text(
        "---\nagent_id: a1\nname: contract_scan\nconfidence: [bad\n---\n",
        encoding="utf-8",
    )
    shutil.rmtree(memory_root.root / Path(md_path).parent)

    with pytest.raises(yaml.YAMLError):
        await handler.handle_deleted(md_path)

    rows = await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))
    assert len(rows) == 1
    assert rows[0].md_path == md_path


async def test_same_name_with_different_content_is_not_selected_as_survivor(
    memory_root: MemoryRoot, storage: Storage
) -> None:
    """Conflict resolution for same-name/different-content is not redefined."""
    md_path = await _write_skill(memory_root, "a1", "contract_scan", body="step one\n")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=storage.repos,
        )
    )
    await handler.handle_added_or_modified(md_path)

    original_dir = memory_root.root / Path(md_path).parent
    copy_dir = original_dir.with_name("skill_copy")
    shutil.copytree(original_dir, copy_dir)
    (copy_dir / "SKILL.md").write_text(
        (copy_dir / "SKILL.md")
        .read_text(encoding="utf-8")
        .replace("step one", "different body"),
        encoding="utf-8",
    )
    shutil.rmtree(original_dir)

    outcome = await handler.handle_deleted(md_path)

    assert outcome.deleted == 1
    rows = await storage.repos.agent_skill.find_where(eq("id", "a1_contract_scan"))
    assert rows == []
    assert (copy_dir / "SKILL.md").is_file()


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="POSIX non-root permission check",
)
async def test_unreadable_original_path_is_not_treated_as_a_rename(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """A stat EACCES on the old path must propagate, not move the row."""
    md_path = await _write_skill(
        memory_root, "a1", "contract_scan", body="step one\nstep two\n"
    )
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    await handler.handle_added_or_modified(md_path)

    original_dir = memory_root.root / Path(md_path).parent
    copy_dir = original_dir.with_name("skill_copy")
    shutil.copytree(original_dir, copy_dir)
    copy_md_path = "default_app/default_project/agents/a1/skills/skill_copy/SKILL.md"

    original_mode = stat.S_IMODE(original_dir.stat().st_mode)
    original_dir.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            await handler.handle_added_or_modified(copy_md_path)
    finally:
        original_dir.chmod(original_mode)

    assert fake_repo.rows["a1_contract_scan"].md_path == md_path


async def test_copy_with_the_same_skill_name_does_not_take_over_the_row(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """A copied directory leaves the original path present; keep it canonical."""
    md_path = await _write_skill(
        memory_root, "a1", "contract_scan", body="step one\nstep two\n"
    )
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    await handler.handle_added_or_modified(md_path)

    copy_dir = (memory_root.root / Path(md_path).parent).with_name("skill_copy")
    shutil.copytree(memory_root.root / Path(md_path).parent, copy_dir)
    copy_md_path = "default_app/default_project/agents/a1/skills/skill_copy/SKILL.md"
    outcome = await handler.handle_added_or_modified(copy_md_path)

    assert outcome.skipped == 1
    assert list(fake_repo.rows) == ["a1_contract_scan"]
    assert fake_repo.rows["a1_contract_scan"].md_path == md_path


async def test_unchanged_path_and_digest_still_skip_the_update(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    md_path = await _write_skill(memory_root, "a1", "contract_scan", body="step one\n")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    await handler.handle_added_or_modified(md_path)

    outcome = await handler.handle_added_or_modified(md_path)

    assert (outcome.upserted, outcome.skipped, outcome.deleted) == (0, 1, 0)
    assert len(fake_repo.upserts) == 1


async def test_first_create_does_not_call_orphan_sweep(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """First write of a SKILL.md issues an upsert but no orphan delete.

    The sweep clause only kicks in when there's a prior row at the same
    md_path under a different id (the rename case). For a fresh skill
    we should not bother LanceDB with an empty delete predicate either.
    """
    md_path = await _write_skill(memory_root, "a1", "fresh_skill", body="x")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    outcome = await handler.handle_added_or_modified(md_path)

    assert outcome.upserted == 1
    assert outcome.deleted == 0
    # The handler does call find_where on first-pass (prior is None),
    # but the empty result short-circuits the delete.
    assert fake_repo.predicate_deletes == []


async def test_content_edit_skips_orphan_lookup(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """When the name is unchanged (prior row exists under the same id),
    the handler must not pay for the orphan find — there can't be any.
    """
    md_path = await _write_skill(memory_root, "a1", "stable_name", body="v1\n")
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    await handler.handle_added_or_modified(md_path)

    # Edit the body so digest drifts (forces upsert path, not skip).
    absolute = memory_root.root / md_path
    absolute.write_text(
        absolute.read_text(encoding="utf-8").replace("v1", "v2"),
        encoding="utf-8",
    )
    outcome = await handler.handle_added_or_modified(md_path)

    assert outcome.upserted == 1
    assert outcome.deleted == 0
    # Same id, no orphan sweep issued.
    assert fake_repo.predicate_deletes == []


async def test_handle_deleted_calls_delete_by_md_path(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    outcome = await handler.handle_deleted("agents/a1/skills/skill_x/SKILL.md")
    assert outcome.deleted == 1
    assert outcome.upserted == 0
    assert fake_repo.deletes == ["agents/a1/skills/skill_x/SKILL.md"]


async def test_missing_name_raises(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """A SKILL.md whose frontmatter lacks ``name`` surfaces as ValueError."""
    # Hand-write a malformed SKILL.md (no `name`).
    skill_dir = memory_root.root / "agents/a1/skills/skill_broken"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "id: skill_broken\n"
        "type: agent_skill\n"
        "agent_id: a1\n"
        "track: agent\n"
        "description: x\n"
        "confidence: 0.5\n"
        "maturity_score: 0.5\n"
        "---\nbody\n",
        encoding="utf-8",
    )

    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    with pytest.raises(ValueError, match="name"):
        await handler.handle_added_or_modified("agents/a1/skills/skill_broken/SKILL.md")


async def test_same_name_in_two_projects_is_a_new_row(
    memory_root: MemoryRoot, fake_repo: _FakeSkillRepo
) -> None:
    """The same skill name under another project is its own row.

    Identical content on purpose: a lookup by ``id`` alone would find the
    first project's row with the same digest and report ``skipped``.
    The orphan sweep is keyed by ``md_path`` and must not touch it either.
    """
    from everos.infra.persistence.markdown import AgentSkillFrontmatter

    handler = AgentSkillHandler(
        handler_deps(
            memory_root=memory_root,
            tokenizer=_StubTokenizer(),
            embedding=_StubEmbedder(),
            index=index_repositories(agent_skill=fake_repo),
        )
    )
    first = await _write_skill(memory_root, "agent", "run_the_linter", body="Run it.")
    assert (await handler.handle_added_or_modified(first)).upserted == 1

    writer = AgentSkillWriter(memory_root)
    fm = AgentSkillFrontmatter(
        id="skill_run_the_linter",
        agent_id="agent",
        name="run_the_linter",
        description="Scan a contract draft for risk clauses.",
        confidence=0.8,
        maturity_score=0.6,
        source_case_ids=["ac_1", "ac_2"],
    )
    await writer.write_main(
        "agent", "run_the_linter", frontmatter=fm, body="Run it.", project_id="beta"
    )
    second = "default_app/beta/agents/agent/skills/skill_run_the_linter/SKILL.md"
    assert (memory_root.root / second).exists()

    outcome = await handler.handle_added_or_modified(second)
    assert (outcome.upserted, outcome.skipped, outcome.deleted) == (1, 0, 0)
    assert fake_repo.upserts[-1][0].project_id == "beta"
