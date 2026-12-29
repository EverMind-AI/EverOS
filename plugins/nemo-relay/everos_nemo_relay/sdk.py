# SPDX-License-Identifier: Apache-2.0

"""Optional in-process Python SDK integration for applications using ``nemo_relay`` directly.

Allows LangChain, LangGraph, Deep Agents, Google ADK, and custom Python apps to
attach EverOS memory middleware without running a separate worker process.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .bridge import EverOSMemoryBridge
from .config import PLUGIN_ID, resolve_settings, validate_config

logger = logging.getLogger("everos_nemo_relay.sdk")

_INTERCEPT_NAME = "evermind.everos.memory_recall"
_SUBSCRIBER_NAME = "evermind.everos.memory_capture"


def _event_to_dict(event: Any) -> dict[str, Any]:
    if isinstance(event, dict):
        return event
    fields = (
        "kind",
        "scope_category",
        "category",
        "name",
        "uuid",
        "parent_uuid",
        "metadata",
        "data",
        "category_profile",
    )
    return {field: getattr(event, field, None) for field in fields}


def _annotated_to_dict(annotated: Any) -> dict[str, Any] | None:
    if annotated is None:
        return None
    if isinstance(annotated, dict):
        return annotated
    return {
        "messages": list(getattr(annotated, "messages", []) or []),
        "instructions": getattr(annotated, "instructions", None),
        "user": getattr(annotated, "user", None),
        "metadata": getattr(annotated, "metadata", None),
        "api_specific": getattr(annotated, "api_specific", None),
    }


class _OrderedEventPump:
    """Thread-safe FIFO queue bridging Relay's subscriber thread to an asyncio loop.

    Preserves strict ATOF delivery order so ``llm.start`` -> ``llm.end`` (``/add``)
    -> ``agent.end`` (``/flush``) never race across threads or tasks.
    """

    def __init__(self, bridge: EverOSMemoryBridge, loop: asyncio.AbstractEventLoop) -> None:
        self._bridge = bridge
        self._loop = loop
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] = loop.create_task(self._run())

    def enqueue_threadsafe(self, event_dict: dict[str, Any]) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, event_dict)

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                if item is None:
                    return
                await self._bridge.handle_event(item)
            except Exception as exc:  # noqa: BLE001 - never crash background capture worker
                logger.warning("EverOS SDK capture worker error: %s", exc)
            finally:
                self._queue.task_done()

    async def drain(self) -> None:
        await self._queue.join()

    async def aclose(self) -> None:
        await self.drain()
        self._queue.put_nowait(None)
        await self._worker


class EverOSRelayHandle:
    """Lifecycle handle returned by :func:`attach_everos_memory`."""

    def __init__(
        self,
        bridge: EverOSMemoryBridge,
        *,
        registered_intercept: bool,
        registered_subscriber: bool,
        pump: _OrderedEventPump | None,
    ) -> None:
        self.bridge = bridge
        self._registered_intercept = registered_intercept
        self._registered_subscriber = registered_subscriber
        self._pump = pump
        self._closed = False

    async def drain(self) -> None:
        """Flush Relay's subscriber queue and await all in-flight EverOS writes in FIFO order."""
        import nemo_relay

        await nemo_relay.subscribers.flush_async()
        if self._pump is not None:
            await self._pump.drain()

    async def aclose(self) -> None:
        """Drain pending writes, deregister Relay callbacks, and close HTTP resources."""
        if self._closed:
            return
        self._closed = True
        import nemo_relay

        try:
            await self.drain()
        finally:
            if self._registered_intercept:
                nemo_relay.intercepts.deregister_llm_request(_INTERCEPT_NAME)
            if self._registered_subscriber:
                nemo_relay.subscribers.deregister(_SUBSCRIBER_NAME)
            if self._pump is not None:
                await self._pump.aclose()
            await self.bridge.aclose()


def attach_everos_memory(
    config: dict[str, Any] | None = None,
    *,
    bridge: EverOSMemoryBridge | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
) -> EverOSRelayHandle:
    """Attach EverOS automatic recall & ATOF capture to the in-process ``nemo_relay`` runtime.

    Must be called from a running asyncio event loop (or passed ``loop`` explicitly) when
    ``capture.enabled`` is true so events emitted on Relay's background subscriber thread
    are processed in strict FIFO order.
    """
    import nemo_relay

    settings = resolve_settings(config)
    active_bridge = bridge or EverOSMemoryBridge(settings)
    registered_intercept = False
    registered_subscriber = False
    pump: _OrderedEventPump | None = None

    if settings.recall.enabled:
        async def _llm_recall_intercept(
            _name: str,
            request: Any,
            annotated: Any,
        ) -> Any:
            req_dict = {
                "content": getattr(request, "content", None),
                "headers": dict(getattr(request, "headers", None) or {}),
            }
            ann_dict = _annotated_to_dict(annotated)
            result = await active_bridge.recall_and_inject(req_dict, ann_dict)
            if not result.injected:
                return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

            if annotated is not None and isinstance(result.annotated_request, dict):
                if result.annotated_request.get("messages") is not None:
                    annotated.messages = result.annotated_request["messages"]
                if (
                    "instructions" in result.annotated_request
                    and result.annotated_request["instructions"]
                    != getattr(annotated, "instructions", None)
                ):
                    annotated.instructions = result.annotated_request["instructions"]
                return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

            updated_req = nemo_relay.LLMRequest(
                content=result.request.get("content"),
                headers=result.request.get("headers") or {},
            )
            return nemo_relay.LLMRequestInterceptOutcome(updated_req, annotated)

        nemo_relay.intercepts.register_llm_request(
            _INTERCEPT_NAME,
            settings.recall.priority,
            False,
            _llm_recall_intercept,
        )
        registered_intercept = True

    if settings.capture.enabled:
        target_loop = loop or asyncio.get_running_loop()
        pump = _OrderedEventPump(active_bridge, target_loop)
        active_pump = pump

        def _atof_subscriber(event: Any) -> None:
            active_pump.enqueue_threadsafe(_event_to_dict(event))

        nemo_relay.subscribers.register(_SUBSCRIBER_NAME, _atof_subscriber)
        registered_subscriber = True

    return EverOSRelayHandle(
        active_bridge,
        registered_intercept=registered_intercept,
        registered_subscriber=registered_subscriber,
        pump=pump,
    )


class EverOSRelayPlugin:
    """In-process ``nemo_relay.plugin.Plugin`` implementation for ``nemo_relay.plugin.register``."""

    kind = PLUGIN_ID

    def __init__(
        self,
        *,
        bridge_factory: Any | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._bridge_factory = bridge_factory
        self._loop = loop
        self._pumps: list[_OrderedEventPump] = []

    def validate(self, plugin_config: dict[str, Any]) -> list[Any]:
        import nemo_relay

        worker_diags = validate_config(plugin_config)
        return [
            nemo_relay.plugin.ConfigDiagnostic(
                level="error" if d.level.value == "error" else "warning",
                code=d.code,
                component=d.component or PLUGIN_ID,
                field=d.field,
                message=d.message,
            )
            for d in worker_diags
        ]

    def register(self, plugin_config: dict[str, Any], context: Any) -> None:
        import nemo_relay

        settings = resolve_settings(plugin_config)
        bridge = (
            self._bridge_factory(settings)
            if self._bridge_factory is not None
            else EverOSMemoryBridge(settings)
        )

        if settings.recall.enabled:
            async def _llm_recall(_name: str, request: Any, annotated: Any) -> Any:
                req_dict = {
                    "content": getattr(request, "content", None),
                    "headers": dict(getattr(request, "headers", None) or {}),
                }
                ann_dict = _annotated_to_dict(annotated)
                result = await bridge.recall_and_inject(req_dict, ann_dict)
                if not result.injected:
                    return nemo_relay.LLMRequestInterceptOutcome(request, annotated)
                if annotated is not None and isinstance(result.annotated_request, dict):
                    if result.annotated_request.get("messages") is not None:
                        annotated.messages = result.annotated_request["messages"]
                    if (
                        "instructions" in result.annotated_request
                        and result.annotated_request["instructions"]
                        != getattr(annotated, "instructions", None)
                    ):
                        annotated.instructions = result.annotated_request["instructions"]
                    return nemo_relay.LLMRequestInterceptOutcome(request, annotated)
                updated_req = nemo_relay.LLMRequest(
                    content=result.request.get("content"),
                    headers=result.request.get("headers") or {},
                )
                return nemo_relay.LLMRequestInterceptOutcome(updated_req, annotated)

            context.register_llm_request_intercept(
                "everos_memory_recall",
                settings.recall.priority,
                False,
                _llm_recall,
            )

        if settings.capture.enabled:
            target_loop = self._loop
            if target_loop is None:
                try:
                    target_loop = asyncio.get_running_loop()
                except RuntimeError:
                    target_loop = None

            if target_loop is not None:
                pump = _OrderedEventPump(bridge, target_loop)
                self._pumps.append(pump)
                context.register_subscriber(
                    "everos_memory_capture",
                    lambda ev: pump.enqueue_threadsafe(_event_to_dict(ev)),
                )
            else:
                def _capture_lazy(event: Any) -> None:
                    try:
                        running = asyncio.get_running_loop()
                    except RuntimeError:
                        return
                    running.create_task(bridge.handle_event(_event_to_dict(event)))

                context.register_subscriber("everos_memory_capture", _capture_lazy)
