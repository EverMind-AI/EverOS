"""Response model for ``GET /health``: liveness, capabilities and readiness."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthCapabilities(BaseModel):
    """Availability flags for the four capability probes.

    Field order matches the health-endpoint payload contract; clients
    key off these names to decide whether to expose optional features.
    """

    embed: bool = Field(
        description=(
            "Whether the embedding service answered the startup dimension "
            "probe. A snapshot taken when the process started, not a "
            "liveness check: a service that recovers later still reads false "
            "until the next restart."
        )
    )
    """Whether the embedding service answered the dimension probe **at startup**.

    A snapshot, not a liveness check: a service that recovers after the
    process started still reads ``false`` until the next restart, because
    re-probing here would put a network call behind an endpoint meant to be
    polled. Before, this reported whether a provider could be *constructed*,
    which never touches the network -- so an unreachable embedding service
    read ``true`` while every write failed (issue #434).
    """
    rerank: bool
    multimodal_llm: bool
    parser: bool


class CascadeHealthBlock(BaseModel):
    """Readiness of the md → LanceDB projection (cascade) subsystem.

    ``healthy`` reflects **operational** health only — drain loop alive,
    optimize not stuck, version cleanup (prune) not stalled — and is what
    alerting should watch. ``failed_permanent`` (md files awaiting
    ``cascade fix``) is a normal data-quality backlog reported as an
    informational count; it does **not** flip ``healthy``, otherwise the
    signal would sit red forever.
    """

    healthy: bool
    reasons: list[str]
    pending: int
    failed_permanent: int
    failed_retryable: int
    drain_consecutive_failures: int
    unrecoverable_total: int
    optimize_failure_streak: int
    prune_stale_seconds: float
    index_rows: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Rows per business index table, counted once when the process "
            "started. A snapshot, not a live count: counting costs a round "
            "trip per collection on a remote backend and this endpoint is "
            "polled. `everos cascade status` counts live."
        ),
    )
    index_emptied: bool = Field(
        default=False,
        description=(
            "True when the cascade ledger says every file is indexed, "
            "nothing is pending, and every index table is empty -- the "
            "state left behind by deleting the index directory, which the "
            "ledger in .index/sqlite survives. Searches return nothing "
            "while every other signal here reads healthy. Recover with "
            "`everos cascade rebuild`; markdown is untouched. Informational "
            "like failed_permanent: it does not flip `healthy`, because it "
            "is a startup snapshot that could not clear until a restart."
        ),
    )


class MemorizeQueueHealthBlock(BaseModel):
    """Readiness of the ``async_mode`` memorize queue.

    ``healthy`` is the delivery loop being alive. The probe only observes;
    the loop relaunches itself (and on the next ``/add``), and
    ``loop_restarts`` counts how often that happened. ``pending`` and
    ``oldest_pending_age_s`` are the backlog: growing with a live loop means
    delivery is slower than arrival (or the LLM is down), which is a
    capacity signal, not a liveness one. Alert on ``healthy`` and on
    ``loop_restarts`` changing.
    """

    healthy: bool
    reasons: list[str]
    loop_alive: bool
    accepting: bool
    pending: int
    oldest_pending_age_s: float | None
    failed: int
    loop_restarts: int
    last_loop_error_at: datetime | None


class ResumeHealthBlock(BaseModel):
    status: Literal["complete", "incomplete"]
    timed_out_sessions: int
    failed_sessions: int
    budget_exhausted: bool
    pending_memcells: int | None
    """Null when the end-of-run count was not collected."""
    failed_memcells: int | None
    """Null when the end-of-run count was not collected."""
    last_started_at: datetime
    last_finished_at: datetime
    last_error: str | None


class InputLogHealthBlock(BaseModel):
    """Historical best-effort raw input-log write failures."""

    failed_writes: int
    last_failure_at: datetime | None
    last_failure_request_id: str | None


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``.

    Declared as a Pydantic model (not ``dict``) so the generated
    OpenAPI schema carries the full field shape — ``capabilities``,
    ``disabled_features`` and ``cascade`` are typed. A bare ``-> dict``
    return type degrades the OpenAPI response to
    ``additionalProperties: true``, which robs clients (and codegen) of
    any structure to lean on.
    """

    status: str
    version: str
    pid: int
    """Id of the operating-system process that answered. A launcher that started
    the server compares it with its child's id to know the answer came from that
    server and not from another one on the same port."""
    capabilities: HealthCapabilities
    disabled_features: list[str]
    cascade: CascadeHealthBlock | None = None
    """Present while the started application runs the cascade; ``None``
    otherwise (disabled, or the application was never started)."""
    memorize_queue: MemorizeQueueHealthBlock | None = None
    """Present while the started application runs the memorize queue."""
    resume: ResumeHealthBlock | None = None
    """Latest startup resume result; ``None`` before the service starts."""
    input_log: InputLogHealthBlock | None = None
    """Historical input-log write failures since process start."""
