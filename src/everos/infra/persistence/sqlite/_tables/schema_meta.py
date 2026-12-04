"""``schema_meta`` — the schema version this database is on."""

from __future__ import annotations

from sqlmodel import Field

from everos.infra.persistence.sqlite._base.base import BaseTable


class SchemaMeta(BaseTable, table=True):
    __tablename__ = "schema_meta"  # type: ignore[assignment]

    id: int = Field(primary_key=True)
    version: int
