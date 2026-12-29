# SPDX-License-Identifier: Apache-2.0

"""NVIDIA NeMo Relay gRPC worker plugin entrypoint for EverOS (`evermind.everos`)."""

from __future__ import annotations

import asyncio
from typing import Any

from nemo_relay_plugin import (
    ConfigDiagnostic,
    Json,
    LlmOptimizationContribution,
    LlmRequestInterceptOutcome,
    PendingMarkSpec,
    PluginContext,
    WorkerPlugin,
    serve_plugin,
)

from .bridge import EverOSMemoryBridge
from .config import PLUGIN_ID, resolve_settings, validate_config


class EverOSRelayWorker(WorkerPlugin):
    """Discoverable NeMo Relay Python gRPC worker plugin backed by EverOS API v2."""

    plugin_id = PLUGIN_ID
    allows_multiple_components = False

    def __init__(self, *, bridge_factory: Any | None = None) -> None:
        self._bridge_factory = bridge_factory
        self._bridge: EverOSMemoryBridge | None = None

    def validate(self, config: Json) -> list[ConfigDiagnostic | dict[str, Any]]:
        return list(validate_config(config))

    def register(self, ctx: PluginContext, config: Json) -> None:
        settings = resolve_settings(config)
        bridge = (
            self._bridge_factory(settings)
            if self._bridge_factory is not None
            else EverOSMemoryBridge(settings)
        )
        self._bridge = bridge

        if settings.recall.enabled:
            async def everos_llm_recall(
                _name: str,
                request: dict[str, Any],
                annotated: dict[str, Any] | None,
            ) -> LlmRequestInterceptOutcome:
                result = await bridge.recall_and_inject(request, annotated)
                marks: list[PendingMarkSpec] = []
                contributions: list[LlmOptimizationContribution] = []
                if settings.recall.emit_marks:
                    marks.append(
                        PendingMarkSpec(
                            name=(
                                "evermind.everos.recall_injected"
                                if result.injected
                                else "evermind.everos.recall_skipped"
                            ),
                            data={
                                "injected": result.injected,
                                "episodes": result.episode_count,
                                "reason": result.reason,
                            },
                        )
                    )
                if result.injected:
                    contributions.append(
                        LlmOptimizationContribution(
                            producer=PLUGIN_ID,
                            kind="memory_injection",
                            applied=True,
                        )
                    )
                return LlmRequestInterceptOutcome(
                    request=result.request,
                    annotated_request=result.annotated_request,
                    pending_marks=marks,
                    optimization_contributions=contributions,
                )

            ctx.register_llm_request_intercept(
                "everos_memory_recall",
                everos_llm_recall,
                priority=settings.recall.priority,
                break_chain=False,
            )

        if settings.capture.enabled:
            async def everos_atof_capture(event: dict[str, Any]) -> None:
                await bridge.handle_event(event)

            ctx.register_subscriber("everos_memory_capture", everos_atof_capture)


async def main() -> None:
    """Serve the worker entrypoint referenced by relay-plugin.toml."""
    await serve_plugin(EverOSRelayWorker())


def cli_main() -> None:
    """Synchronous console-script entrypoint."""
    asyncio.run(main())


if __name__ == "__main__":
    cli_main()
