"""``GET /tasks`` -- progress of asynchronous memorize work, Cloud-shaped.

The EverOS Cloud gateway answers ``GET /api/v2/tasks/{task_id}`` and
``GET /api/v2/tasks`` from its message bus; here the same paths read the
``memorize_inbox`` table, so one client polls both the same way. ``task_id``
is the ``request_id`` a ``202`` carried.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from everos.core.errors import NotFoundError
from everos.entrypoints.api.dependencies import ApplicationDep, RequestIdDep
from everos.entrypoints.api.schemas import AppScopeId, ProjectScopeId, SuccessEnvelope
from everos.entrypoints.api.schemas.ids import PATH_SAFE_CHARSET, SessionId
from everos.service import TaskItem, TaskPage

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.get("")
async def task_list(
    app: ApplicationDep,
    request_id: RequestIdDep,
    session_id: str | None = None,
    status: str | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1)] = 20,
    app_id: str = "default",
    project_id: str = "default",
) -> SuccessEnvelope[TaskPage]:
    """Accepted requests, newest first; ``session_id`` / ``status`` narrow it.

    Drain a session before exiting by polling with ``status=queued`` and
    ``status=processing`` until both ``total`` are 0. ``page_size`` is capped
    at 100.
    """
    page_data = await app.ops.list_tasks(
        session_id=session_id,
        status=status,
        page=page,
        page_size=page_size,
        app_id=app_id,
        project_id=project_id,
    )
    return SuccessEnvelope(request_id=request_id, data=page_data)


@router.get("/{task_id}")
async def task_status(
    task_id: str,
    app: ApplicationDep,
    request_id: RequestIdDep,
    app_id: Annotated[
        AppScopeId | None,
        Query(min_length=1, max_length=128, pattern=PATH_SAFE_CHARSET),
    ] = None,
    project_id: Annotated[
        ProjectScopeId | None,
        Query(min_length=1, max_length=128, pattern=PATH_SAFE_CHARSET),
    ] = None,
    session_id: Annotated[SessionId | None, Query(min_length=1, max_length=128)] = None,
) -> SuccessEnvelope[TaskItem]:
    """One accepted request's outcome.

    Pass all three scope fields to check the original session. A mismatch
    returns the same ``404`` as an unknown task; partial scopes return ``422``.
    ``404`` once it has aged out of ``memorize.async_queue.row_retention_hours``
    (or never existed).
    """
    item = await app.ops.get_task(
        task_id, app_id=app_id, project_id=project_id, session_id=session_id
    )
    if item is None:
        raise NotFoundError(f"task {task_id} not found or expired")
    return SuccessEnvelope(request_id=request_id, data=item)
