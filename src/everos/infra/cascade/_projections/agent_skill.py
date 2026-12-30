"""AgentSkill cascade handler — md → LanceDB ``agent_skill`` table.

Unlike the daily-log kinds, AgentSkill is a *named single-file entity*:

- One ``SKILL.md`` per skill directory, replaced wholesale on edit
  (no entry markers, no per-entry diff).
- Sibling ``references/*.md`` files are concatenated into the
  ``content`` column so the BM25 / vector indices cover the full
  context, not just the main file's body.
- ``scripts/*`` is intentionally excluded — they're runnable
  artifacts, not retrievable text.

Diff strategy: SHA-256 over the **content-bearing fields only** of
the skill (see :attr:`AgentSkillHandler.content_change_keys`) is
stored on the LanceDB row as ``content_sha256``. A re-process call
recomputes the digest from the current md + references. When it matches,
lineage changes in the same file can update the row using its stored vector.
A directory rename keeps the same digest but moves the row's ``md_path``;
a copied duplicate leaves the original path in place and does not take over
the existing row.

md contract:

- ``SKILL.md`` frontmatter: :class:`AgentSkillFrontmatter` fields —
  ``name`` / ``description`` / ``confidence`` / ``maturity_score`` /
  ``source_case_ids`` / ``cluster_id``.
- Body: skill instructions (the "how" text).
- ``references/<anything>.md``: extra context, concatenated in
  filesystem-listing order (sorted by filename for determinism).

Embedding source: ``name + "\\n" + description`` (mirrors opensource
AgentSkillExtractor — name belongs in the retrieval anchor too,
not just description). Embedding is a soft dependency: when
unavailable, ``vector`` is written as ``None`` and the row stays
BM25/scalar-searchable only.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, ClassVar

import anyio
import yaml

from everos.core.observability.logging import get_logger
from everos.infra.persistence.index import (
    VECTOR_PROJECTIONS,
    IndexRepository,
    all_of,
    eq,
    ne,
    primary_key,
)
from everos.infra.persistence.markdown import AgentSkillFrontmatter, MarkdownReader
from everos.infra.persistence.records import AgentSkill

from ..models import HandlerOutcome
from ._common import content_sha256 as compute_content_sha256
from ._common import resolve_scope
from .base import Handler

logger = get_logger(__name__)


class AgentSkillHandler(Handler):
    """Cascade handler for
    ``agents/<a>/skills/skill_<n>/SKILL.md`` + ``references/*.md``."""

    kind = "agent_skill"

    @property
    def index_repo(self) -> IndexRepository[Any]:
        """This kind's repository; the worker optimizes the table through it."""
        return self._deps.index.agent_skill

    content_change_keys: ClassVar[tuple[str, ...]] = (
        "frontmatter:name",
        "frontmatter:description",
        "frontmatter:confidence",
        "frontmatter:maturity_score",
        "body",
        "references_content",
    )
    """Skill identity (name) + retrieval anchor (description) + scores
    + the full content (body + references). Source case IDs are compared
    separately so lineage updates can reuse the stored vector."""

    async def handle_added_or_modified(self, md_path: str) -> HandlerOutcome:
        absolute = self._deps.memory_root.root / md_path
        parsed = await MarkdownReader.read(absolute)
        fm = parsed.frontmatter

        owner_id = str(fm.get("agent_id", ""))
        name = str(fm.get("name", ""))
        if not owner_id or not name:
            raise ValueError(
                f"agent_skill md is missing required frontmatter "
                f"(agent_id / name): {md_path}"
            )
        app_id, project_id = resolve_scope(md_path)

        # Concatenate SKILL.md body with every references/*.md sibling.
        skill_dir = absolute.parent
        references_dir = skill_dir / AgentSkillFrontmatter.SKILL_REFERENCES_DIR_NAME
        references_content = await _concat_references(references_dir)
        content = _join_body_and_references(parsed.body, references_content)

        description = str(fm.get("description", ""))
        confidence = float(fm.get("confidence", 0.0))
        maturity_score = float(fm.get("maturity_score", 0.0))
        source_case_ids = list(fm.get("source_case_ids", []))

        # Content digest — covers what feeds the row's BM25 / vector / scores.
        digest = _skill_content_digest(parsed, references_content)

        # Skip only when the content and the path both still match.
        # A directory rename keeps the content digest but changes md_path;
        # the row must follow the file or the later old-path delete removes
        # the only row. A copied duplicate (old path still present) must not
        # take the existing row over, so it stays skipped as before.
        skill_id = f"{owner_id}_{name}"
        prior = await self.index_repo.find_one_where(
            primary_key(app_id, project_id, skill_id)
        )
        same_content = prior is not None and prior.content_sha256 == digest
        if same_content and prior is not None:
            if prior.md_path == md_path:
                # Search filters use the indexed lineage even when the skill
                # text and vector have not changed.
                if prior.source_case_ids != source_case_ids:
                    await self.index_repo.upsert(
                        [prior.model_copy(update={"source_case_ids": source_case_ids})]
                    )
                    return HandlerOutcome(
                        md_path=md_path,
                        kind=self.kind,
                        upserted=1,
                        deleted=0,
                        skipped=0,
                    )
                return HandlerOutcome(
                    md_path=md_path,
                    kind=self.kind,
                    upserted=0,
                    deleted=0,
                    skipped=1,
                )
            if await self._old_skill_path_exists(prior.md_path):
                # The old directory is still present: this is an identical
                # copy of the same skill, not a rename. Keep the existing
                # canonical row; a later delete of the original re-indexes
                # the survivor. Read errors (EACCES/EIO) propagate rather
                # than being mistaken for a vanished path.
                return HandlerOutcome(
                    md_path=md_path,
                    kind=self.kind,
                    upserted=0,
                    deleted=0,
                    skipped=1,
                )

        # Sweep row-level orphans on this md.
        #
        # ``skill_id`` is derived from ``frontmatter.name``: if the user
        # renames the skill, the new row gets a fresh id and the old row
        # would otherwise linger forever (the path-level reconciler only
        # wipes when the *file* is gone, not when an in-file edit changes
        # the derived id). When ``prior`` is None we don't yet know if
        # this is a first-time create or a rename, so we check the md
        # path explicitly. When ``prior`` is found (name unchanged,
        # content drifted), no other id can match the same md_path under
        # cascade's contract — skip the lookup.
        deleted = 0
        if prior is None:
            orphan_clause = all_of(eq("md_path", md_path), ne("id", skill_id))
            orphans = await self.index_repo.find_where(orphan_clause, limit=1000)
            deleted = len(orphans)
            if deleted:
                await self.index_repo.delete(orphan_clause)

        description_tokens = " ".join(self._deps.tokenizer.tokenize(description))
        content_tokens = " ".join(self._deps.tokenizer.tokenize(content))
        # Embedding source: name + description joined (opensource parity).
        embed_text = VECTOR_PROJECTIONS[self.kind].text_of(
            {"name": name, "description": description}
        )
        embedding = self._deps.embedding
        if same_content and prior is not None and prior.vector is not None:
            # The path moved but the retrieval text did not: keep the stored
            # vector instead of paying for the same embedding again.
            vector = list(prior.vector)
        else:
            vector = (
                None if embedding is None else list(await embedding.embed(embed_text))
            )
        if vector is None:
            logger.debug(
                "cascade_handler_embed_skipped",
                kind=self.kind,
                entry_id=skill_id,
                reason="embedding_capability_unavailable",
            )

        row = AgentSkill(
            id=skill_id,
            owner_id=owner_id,
            owner_type="agent",
            app_id=app_id,
            project_id=project_id,
            name=name,
            description=description,
            description_tokens=description_tokens,
            content=content,
            content_tokens=content_tokens,
            confidence=confidence,
            maturity_score=maturity_score,
            source_case_ids=source_case_ids,
            cluster_id=fm.get("cluster_id"),  # type: ignore[arg-type]
            md_path=md_path,
            content_sha256=digest,
            **VECTOR_PROJECTIONS[self.kind].values([vector]),
        )
        await self.index_repo.upsert([row])
        return HandlerOutcome(
            md_path=md_path,
            kind=self.kind,
            upserted=1,
            deleted=deleted,
            skipped=0,
        )

    async def _old_skill_path_exists(self, md_path: str) -> bool:
        """Whether the prior skill path is still a regular file.

        A missing path is a rename; a permission/I/O error must propagate so
        the copy guard cannot mistake an unreadable original for a moved one.
        """
        old_path = self._deps.memory_root.root / md_path
        try:
            info = await anyio.Path(old_path).stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        return stat.S_ISREG(info.st_mode)

    async def _surviving_skill_path(
        self, row: AgentSkill, deleted_md_path: str
    ) -> str | None:
        """Another SKILL.md for the same owner/name in the deleted skill's directory.

        A copy can be scanned while the original is still indexed; if the
        original is later removed, its row must move to the surviving copy
        instead of dying with the deleted path.
        """
        root = self._deps.memory_root.root
        deleted = root / deleted_md_path
        skills_dir = deleted.parent.parent
        for candidate in _skill_candidates(skills_dir):
            if candidate == deleted:
                continue
            try:
                rel = candidate.relative_to(root).as_posix()
                parsed = await MarkdownReader.read(candidate)
            except FileNotFoundError:
                continue
            except yaml.YAMLError:
                try:
                    raw = await MarkdownReader.read_text(candidate)
                except FileNotFoundError:
                    continue
                if _malformed_skill_is_unrelated(candidate, raw, row.name):
                    logger.warning(
                        "cascade_skill_survivor_malformed_skipped",
                        md_path=candidate.relative_to(root).as_posix(),
                    )
                    continue
                logger.warning(
                    "cascade_skill_survivor_malformed_unresolved",
                    md_path=candidate.relative_to(root).as_posix(),
                )
                raise
            fm = parsed.frontmatter
            if (
                str(fm.get("agent_id", "")) != row.owner_id
                or str(fm.get("name", "")) != row.name
                or resolve_scope(rel) != (row.app_id, row.project_id)
            ):
                continue
            references = await _concat_references(
                candidate.parent / AgentSkillFrontmatter.SKILL_REFERENCES_DIR_NAME
            )
            if _skill_content_digest(parsed, references) != row.content_sha256:
                # Same name but different content is outside the duplicate
                # conflict-resolution scope; do not pick it automatically.
                continue
            return rel
        return None

    async def handle_deleted(self, md_path: str) -> HandlerOutcome:
        row = await self.index_repo.find_by_md_path(md_path)
        if row is not None:
            survivor = await self._surviving_skill_path(row, md_path)
            if survivor is not None:
                outcome = await self.handle_added_or_modified(survivor)
                logger.info(
                    "cascade_skill_deleted_path_remains_at",
                    md_path=md_path,
                    survivor=survivor,
                    skill_id=row.id,
                )
                return HandlerOutcome(
                    md_path=md_path,
                    kind=self.kind,
                    upserted=outcome.upserted,
                    deleted=0,
                    skipped=outcome.skipped,
                )
        deleted = await self.index_repo.delete_by_md_path(md_path)
        return HandlerOutcome(
            md_path=md_path,
            kind=self.kind,
            upserted=0,
            deleted=deleted,
            skipped=0,
        )


def _skill_candidates(skills_dir: Path) -> list[Path]:
    """Every direct skill directory's SKILL.md, with read errors propagated.

    ``Path.glob`` silently skips an unreadable directory, which would make
    the delete-survivor scan look empty and let the old row be removed while
    the surviving copy stayed on disk. Missing/non-directory paths are still
    an empty result; access/I/O errors and directory-classification errors
    must reach the caller.
    """
    try:
        with os.scandir(skills_dir) as entries:
            found = list(entries)
    except (FileNotFoundError, NotADirectoryError):
        return []
    candidates: list[Path] = []
    for entry in found:
        if entry.name.startswith("."):
            continue
        try:
            is_dir = stat.S_ISDIR(entry.stat(follow_symlinks=True).st_mode)
        except FileNotFoundError:
            continue
        if is_dir:
            candidates.append(Path(entry.path) / "SKILL.md")
    return sorted(candidates, key=lambda path: str(path))


def _malformed_skill_is_unrelated(candidate: Path, raw: str, row_name: str) -> bool:
    """Whether an invalid YAML skill is provably a different skill.

    Invalid YAML cannot be parsed into ``name`` reliably. A raw ``name:``
    line that differs from the row's name proves it is unrelated. With no
    name line, only a non-canonical ``skill_<other>`` directory is treated as
    unrelated; anything else is kept unresolved so the old row survives.
    """
    lines = raw.removeprefix("\ufeff").splitlines()
    block: list[str] = []
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            block.append(line)
    for line in block:
        if not line.startswith("name:"):
            continue
        value = line.split(":", 1)[1].strip()
        value = value.split(" #", 1)[0].strip().strip("\"'")
        return value != row_name
    expected_dir = AgentSkillFrontmatter.skill_dir_name(row_name)
    prefix = AgentSkillFrontmatter.SKILL_DIR_PREFIX
    return (
        candidate.parent.name.startswith(prefix)
        and candidate.parent.name != expected_dir
    )


def _skill_content_digest(parsed: Any, references_content: str) -> str:
    """Digest over the content-bearing fields used by the handler skip check."""
    fm = parsed.frontmatter
    return compute_content_sha256(
        {
            "frontmatter:name": str(fm.get("name", "")),
            "frontmatter:description": str(fm.get("description", "")),
            "frontmatter:confidence": str(float(fm.get("confidence", 0.0))),
            "frontmatter:maturity_score": str(float(fm.get("maturity_score", 0.0))),
            "body": parsed.body.rstrip(),
            "references_content": references_content,
        }
    )


async def _concat_references(references_dir: Path) -> str:
    """Read every ``*.md`` under ``references_dir`` and concatenate.

    Returns the empty string when the directory is missing. Files are
    sorted by name for deterministic output so re-runs over the same
    on-disk state produce identical ``content_tokens`` / embedding
    inputs and identical content_sha256 digests.
    """
    apath = anyio.Path(references_dir)
    if not await apath.is_dir():
        return ""
    pieces: list[str] = []
    paths = sorted(
        [p async for p in apath.iterdir() if p.name.endswith(".md")],
        key=lambda p: p.name,
    )
    for path in paths:
        text = await MarkdownReader.read_text(path)
        pieces.append(text.rstrip())
    return "\n\n".join(pieces)


def _join_body_and_references(body: str, references: str) -> str:
    """Glue SKILL.md body + reference concat into a single content blob."""
    body = body.rstrip()
    if not references:
        return body
    if not body:
        return references
    return f"{body}\n\n{references}"
