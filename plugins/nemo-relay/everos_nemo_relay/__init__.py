# SPDX-License-Identifier: Apache-2.0

"""Official EverOS long-term memory plugin for NVIDIA NeMo Relay."""

from .bridge import EverOSMemoryBridge, RecallResult
from .client import EverOSClient, EverOSClientError
from .config import (
    DEFAULT_CONFIG,
    PLUGIN_ID,
    EverOSRelaySettings,
    resolve_settings,
    validate_config,
)
from .worker import EverOSRelayWorker, cli_main, main

__all__ = [
    "DEFAULT_CONFIG",
    "PLUGIN_ID",
    "EverOSClient",
    "EverOSClientError",
    "EverOSMemoryBridge",
    "EverOSRelaySettings",
    "EverOSRelayWorker",
    "RecallResult",
    "cli_main",
    "main",
    "resolve_settings",
    "validate_config",
]
