"""``schema_migration`` — one row per forward-only schema step."""

from __future__ import annotations

from sqlmodel import Field

from everos.core.utils.datetime import UtcDatetime
from everos.infra.persistence.sqlite._base.base import BaseTable, UtcDateTimeColumn


class SchemaMigration(BaseTable, table=True):
    __tablename__ = "schema_migration"  # type: ignore[assignment]

    name: str = Field(primary_key=True)
    started_at: UtcDatetime = Field(sa_type=UtcDateTimeColumn)
    applied_at: UtcDatetime | None = Field(default=None, sa_type=UtcDateTimeColumn)
    error: str | None = None
