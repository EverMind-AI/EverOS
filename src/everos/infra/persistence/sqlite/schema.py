"""System-DB schema creation, including forward-only column additions.

``SQLModel.metadata.create_all`` creates missing tables but never alters an
existing one, so a column added to a table model would be absent from every
``system.db`` created before it. :func:`create_schema` runs ``create_all``
and then adds each column listed in :data:`_ADDED_COLUMNS` that the live
table lacks (``PRAGMA table_info`` → ``ALTER TABLE ... ADD COLUMN``).

Invariants:

* Forward-only and idempotent: columns are only ever added, and a second run
  finds nothing to do.
* Only nullable columns may be listed -- SQLite cannot add a ``NOT NULL``
  column without a default, and existing rows get ``NULL``.
* The column type is compiled from the table model, so the DDL cannot drift
  from what the ORM reads and writes.
"""

from __future__ import annotations

__all__ = ["create_schema"]

from collections.abc import Mapping

from sqlalchemy import Connection, Table, text
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import SQLModel

from everos.core.errors import SchemaMigrationIncompleteError
from everos.core.observability.logging import get_logger
from everos.core.utils.datetime import get_utc_now

logger = get_logger(__name__)

_ADDED_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "memcell": (
        "case_extracted_at",
        "case_skip_reason",
        "case_skip_detail_json",
        "delivery_state",
    ),
}
"""Columns added to a table after its first release, by table name."""


_MIGRATION = "add_missing_columns:" + "|".join(
    f"{table}.{column}"
    for table, columns in sorted(_ADDED_COLUMNS.items())
    for column in columns
)
"""Identifies this exact set of added columns.

A new column changes the name, so its migration runs even when an older set
was already marked applied.
"""


async def create_schema(engine: AsyncEngine) -> int:
    """Create every registered table and add columns older databases lack.

    The migration is recorded before it starts and marked applied after it
    succeeds. SQLite keeps an ``ALTER TABLE`` that ran before a later failure
    in the same transaction, so the started row is what makes a half-applied
    upgrade visible on the next start.

    The ledger is the authority for migration progress. To report which
    steps have completed, read the ledger rows with a non-null applied_at.

    Returns:
        The number of registered tables.
    """
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        previous = (
            await conn.execute(
                text(
                    "SELECT started_at, applied_at, error FROM schema_migration "
                    "WHERE name = :name"
                ),
                {"name": _MIGRATION},
            )
        ).first()
    if previous is not None and previous.applied_at is not None:
        return len(SQLModel.metadata.tables)
    previous_error = previous.error if previous is not None else None
    previous_started = previous.started_at if previous is not None else None

    now = get_utc_now().isoformat()
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO schema_migration "
                "(name, started_at, applied_at, error, created_at, updated_at) "
                "VALUES (:name, :now, NULL, NULL, :now, :now) "
                "ON CONFLICT(name) DO UPDATE SET started_at = :now, "
                "applied_at = NULL, error = NULL, updated_at = :now"
            ),
            {"name": _MIGRATION, "now": now},
        )
    try:
        async with engine.begin() as conn:
            await conn.run_sync(_add_missing_columns)
    except Exception as exc:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE schema_migration SET error = :error, "
                    "updated_at = :now WHERE name = :name"
                ),
                {
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                    "name": _MIGRATION,
                    "now": get_utc_now().isoformat(),
                },
            )
        if previous_error is not None:
            raise SchemaMigrationIncompleteError(
                "schema migration "
                f"{_MIGRATION!r} is incomplete: started_at={previous_started}, "
                f"previous_error={previous_error}. The database was left with "
                "this migration started but not applied; inspect it before "
                "retrying, and do not hand-edit the schema."
            ) from exc
        raise
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE schema_migration SET applied_at = :now, error = NULL, "
                "updated_at = :now WHERE name = :name"
            ),
            {"name": _MIGRATION, "now": get_utc_now().isoformat()},
        )
    return len(SQLModel.metadata.tables)


def _add_missing_columns(conn: Connection) -> None:
    for table_name, column_names in _ADDED_COLUMNS.items():
        table = SQLModel.metadata.tables[table_name]
        present = _existing_columns(conn, table_name)
        added: list[str] = []
        for name in column_names:
            if name not in present:
                conn.execute(text(_add_column_ddl(conn, table, name)))
                added.append(name)
                logger.info("sqlite_column_added", table=table_name, column=name)
        if table_name == "memcell" and "delivery_state" in added:
            # Rows written before the state machine existed completed their
            # extraction; do not replay history at startup.
            conn.execute(
                text(
                    "UPDATE memcell SET delivery_state = 'done' "
                    "WHERE delivery_state IS NULL"
                )
            )


def _existing_columns(conn: Connection, table_name: str) -> set[str]:
    rows = conn.execute(text(f'PRAGMA table_info("{table_name}")')).fetchall()
    return {row[1] for row in rows}


def _add_column_ddl(conn: Connection, table: Table, name: str) -> str:
    column = table.columns[name]
    if not column.nullable:
        raise ValueError(f"{table.name}.{name} must be nullable to be added")
    column_type = column.type.compile(dialect=conn.dialect)
    return f'ALTER TABLE "{table.name}" ADD COLUMN "{name}" {column_type}'
