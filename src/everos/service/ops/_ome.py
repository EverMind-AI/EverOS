"""The OME use case: a manual strategy trigger, waited on (bounded)."""

from __future__ import annotations

__all__ = ["trigger"]

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from everos.core.errors import InvalidInputError, NotFoundError
from everos.core.observability.logging import get_logger

from ._models import OmeRun, OmeTriggerResult

if TYPE_CHECKING:
    from everos.infra.ome import OfflineEngine

logger = get_logger("everos.service.ops")


def _event_from_topic(
    engine: OfflineEngine, name: str, topic: str, payload: Mapping[str, Any]
) -> Any:
    """Build the event a manual trigger dispatches from its request body."""
    try:
        return engine.build_event(name, topic, payload)
    except KeyError:
        raise NotFoundError(f"strategy '{name}' not found") from None
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", ())) or "payload"
        raise InvalidInputError(
            f"invalid payload for event topic {topic!r}: "
            f"{loc}: {first.get('msg', 'validation error')}"
        ) from exc
    except ValueError as exc:
        raise InvalidInputError(
            f"event topic {topic!r} is not declared by strategy '{name}'"
        ) from exc


async def trigger(
    engine: OfflineEngine,
    name: str,
    *,
    force: bool,
    wait_seconds: float,
    event_topic: str | None = None,
    event_payload: Mapping[str, Any] | None = None,
) -> OmeTriggerResult:
    """Trigger a registered strategy and wait (bounded) for its runs.

    With ``event_topic`` the strategy runs on that event instead of the
    engine-emitted ``ManualTick``, which is how a strategy that listens to a
    domain event (``Immediate(on=[EpisodeExtracted])``) is dispatched by hand.

    Raises:
        NotFoundError: No strategy is registered under ``name``.
        InvalidInputError: ``event_topic`` does not name an event class, or
            the payload does not validate against it.
    """
    event: Any = None
    if event_topic is not None:
        event = _event_from_topic(engine, name, event_topic, event_payload or {})
    try:
        event, routes = await engine.trigger_manual(name, event=event, force=force)
    except KeyError:
        raise NotFoundError(f"strategy '{name}' not found") from None

    if not routes:
        logger.info("ome_trigger_manual_not_dispatched", strategy=name)
        return OmeTriggerResult(status="not_dispatched", dispatched=0, runs=[])

    logger.info("ome_trigger_manual", strategy=name, dispatched=len(routes))
    idle = await engine.wait_idle(timeout=wait_seconds)
    records = await engine.list_runs_by_event_id(event.event_id)
    runs = [
        OmeRun(run_id=r.run_id, status=r.status.value, error=r.error) for r in records
    ]
    if not idle:
        logger.warning("ome_trigger_timeout", strategy=name, timeout=wait_seconds)
        return OmeTriggerResult(status="timeout", dispatched=len(routes), runs=runs)
    return OmeTriggerResult(status="ok", dispatched=len(routes), runs=runs)
