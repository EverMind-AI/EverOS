# SPDX-License-Identifier: Apache-2.0

"""Configuration parsing and strict validation for the EverOS NeMo Relay plugin."""

from __future__ import annotations

import os
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from nemo_relay_plugin import ConfigDiagnostic, DiagnosticLevel, Json

PLUGIN_ID = "evermind.everos"

SCOPE_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+$")
ALLOWED_RECALL_METHODS = frozenset({"hybrid", "keyword", "vector", "agentic"})
ALLOWED_INJECT_MODES = frozenset({"per_turn", "first_turn"})
ALLOWED_INJECT_POSITIONS = frozenset({"before_last_user", "instructions"})

DEFAULT_CONFIG: dict[str, Json] = {
    "base_url": "http://127.0.0.1:8000",
    "api_key_env": "EVEROS_API_KEY",
    "app_id": "default",
    "project_id": "default",
    "user_id": "default",
    "assistant_sender_id": "assistant",
    "recall": {
        "enabled": True,
        "method": "hybrid",
        "top_k": 5,
        "include_profile": True,
        "inject_mode": "per_turn",
        "inject_position": "before_last_user",
        "min_query_chars": 4,
        "max_context_chars": 4000,
        "timeout_ms": 2500,
        "priority": 40,
        "emit_marks": True,
    },
    "capture": {
        "enabled": True,
        "flush_on_session_end": True,
        "flush_every_n_turns": 0,
        "timeout_ms": 30000,
    },
}

TOP_SCALAR_FIELDS = frozenset(
    {"base_url", "api_key_env", "app_id", "project_id", "user_id", "assistant_sender_id"}
)
GROUP_FIELDS: dict[str, frozenset[str]] = {
    "recall": frozenset(
        {
            "enabled",
            "method",
            "top_k",
            "include_profile",
            "inject_mode",
            "inject_position",
            "min_query_chars",
            "max_context_chars",
            "timeout_ms",
            "priority",
            "emit_marks",
        }
    ),
    "capture": frozenset(
        {
            "enabled",
            "flush_on_session_end",
            "flush_every_n_turns",
            "timeout_ms",
        }
    ),
}


@dataclass(frozen=True, slots=True)
class RecallSettings:
    enabled: bool
    method: str
    top_k: int
    include_profile: bool
    inject_mode: str
    inject_position: str
    min_query_chars: int
    max_context_chars: int
    timeout_ms: int
    priority: int
    emit_marks: bool


@dataclass(frozen=True, slots=True)
class CaptureSettings:
    enabled: bool
    flush_on_session_end: bool
    flush_every_n_turns: int
    timeout_ms: int


@dataclass(frozen=True, slots=True)
class EverOSRelaySettings:
    base_url: str
    api_key: str | None
    app_id: str
    project_id: str
    user_id: str
    assistant_sender_id: str
    recall: RecallSettings
    capture: CaptureSettings


def is_valid_scope_id(value: str) -> bool:
    return bool(value) and value not in (".", "..") and bool(SCOPE_ID_RE.match(value))


def sanitize_scope_id(raw: str | None, fallback: str) -> str:
    """Coerce an external host session/user identifier into a safe EverOS PathSafeId."""
    if not raw or not isinstance(raw, str):
        return fallback
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw.strip()).strip(".")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:128]


def _diagnostic(
    level: DiagnosticLevel,
    suffix: str,
    field: str | None,
    message: str,
) -> ConfigDiagnostic:
    return ConfigDiagnostic(
        level=level,
        code=f"{PLUGIN_ID}.{suffix}",
        component=PLUGIN_ID,
        field=field,
        message=message,
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalized_config(config: Json) -> dict[str, Json]:
    settings = deepcopy(DEFAULT_CONFIG)
    if not isinstance(config, dict):
        return settings
    for key in TOP_SCALAR_FIELDS:
        if key in config:
            settings[key] = config[key]
    for group in GROUP_FIELDS:
        supplied = config.get(group)
        if isinstance(supplied, dict):
            group_dict = settings[group]
            assert isinstance(group_dict, dict)
            group_dict.update(supplied)
        elif supplied is not None:
            settings[group] = supplied
    return settings


def validate_config(config: Json) -> list[ConfigDiagnostic]:
    """Validate a component config object and return Relay diagnostics."""
    if config is None:
        return []
    if not isinstance(config, dict):
        return [
            _diagnostic(
                DiagnosticLevel.ERROR,
                "invalid_config",
                None,
                "plugin config must be a JSON object or null",
            )
        ]

    diagnostics: list[ConfigDiagnostic] = []
    allowed_top = TOP_SCALAR_FIELDS | set(GROUP_FIELDS)
    for key in sorted(config.keys() - allowed_top):
        diagnostics.append(
            _diagnostic(DiagnosticLevel.ERROR, "unknown_field", key, f"unknown field '{key}'")
        )

    for group, fields in GROUP_FIELDS.items():
        value = config.get(group)
        if value is not None and not isinstance(value, dict):
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR, "invalid_group", group, f"{group} must be an object"
                )
            )
            continue
        if isinstance(value, dict):
            for key in sorted(value.keys() - fields):
                path = f"{group}.{key}"
                diagnostics.append(
                    _diagnostic(
                        DiagnosticLevel.ERROR, "unknown_field", path, f"unknown field '{path}'"
                    )
                )

    merged = normalized_config(config)

    base_url = merged["base_url"]
    if (
        not isinstance(base_url, str)
        or not base_url.strip()
        or not base_url.startswith(("http://", "https://"))
    ):
        diagnostics.append(
            _diagnostic(
                DiagnosticLevel.ERROR,
                "invalid_base_url",
                "base_url",
                "base_url must be a non-empty http:// or https:// URL",
            )
        )

    api_key_env = merged["api_key_env"]
    if not isinstance(api_key_env, str) or not api_key_env.strip():
        diagnostics.append(
            _diagnostic(
                DiagnosticLevel.ERROR,
                "invalid_type",
                "api_key_env",
                "api_key_env must be a non-empty environment variable name",
            )
        )

    for scope_field in ("app_id", "project_id", "user_id", "assistant_sender_id"):
        val = merged[scope_field]
        if not isinstance(val, str) or not is_valid_scope_id(val):
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "invalid_scope_id",
                    scope_field,
                    f"{scope_field} must match {SCOPE_ID_RE.pattern} and not be '.' or '..'",
                )
            )

    recall = merged["recall"]
    if isinstance(recall, dict):
        for bkey in ("enabled", "include_profile", "emit_marks"):
            if not isinstance(recall[bkey], bool):
                diagnostics.append(
                    _diagnostic(
                        DiagnosticLevel.ERROR,
                        "invalid_type",
                        f"recall.{bkey}",
                        f"recall.{bkey} must be a boolean",
                    )
                )
        if recall["method"] not in ALLOWED_RECALL_METHODS:
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "unsupported_method",
                    "recall.method",
                    f"recall.method must be one of {sorted(ALLOWED_RECALL_METHODS)}",
                )
            )
        if recall["inject_mode"] not in ALLOWED_INJECT_MODES:
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "unsupported_inject_mode",
                    "recall.inject_mode",
                    f"recall.inject_mode must be one of {sorted(ALLOWED_INJECT_MODES)}",
                )
            )
        if recall["inject_position"] not in ALLOWED_INJECT_POSITIONS:
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "unsupported_inject_position",
                    "recall.inject_position",
                    f"recall.inject_position must be one of {sorted(ALLOWED_INJECT_POSITIONS)}",
                )
            )
        int_bounds = {
            "top_k": (1, 20),
            "min_query_chars": (1, 500),
            "max_context_chars": (200, 32000),
            "timeout_ms": (100, 30000),
        }
        for ikey, (lo, hi) in int_bounds.items():
            val = recall[ikey]
            if not _is_int(val) or not (lo <= val <= hi):
                diagnostics.append(
                    _diagnostic(
                        DiagnosticLevel.ERROR,
                        "out_of_range",
                        f"recall.{ikey}",
                        f"recall.{ikey} must be an integer between {lo} and {hi}",
                    )
                )
        if not _is_int(recall["priority"]):
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "invalid_type",
                    "recall.priority",
                    "recall.priority must be an integer",
                )
            )

    capture = merged["capture"]
    if isinstance(capture, dict):
        for bkey in ("enabled", "flush_on_session_end"):
            if not isinstance(capture[bkey], bool):
                diagnostics.append(
                    _diagnostic(
                        DiagnosticLevel.ERROR,
                        "invalid_type",
                        f"capture.{bkey}",
                        f"capture.{bkey} must be a boolean",
                    )
                )
        if not _is_int(capture["flush_every_n_turns"]) or not (
            0 <= capture["flush_every_n_turns"] <= 100
        ):
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "out_of_range",
                    "capture.flush_every_n_turns",
                    "capture.flush_every_n_turns must be an integer between 0 and 100",
                )
            )
        if not _is_int(capture["timeout_ms"]) or not (500 <= capture["timeout_ms"] <= 180000):
            diagnostics.append(
                _diagnostic(
                    DiagnosticLevel.ERROR,
                    "out_of_range",
                    "capture.timeout_ms",
                    "capture.timeout_ms must be an integer between 500 and 180000",
                )
            )

    return diagnostics


def resolve_settings(config: Json) -> EverOSRelaySettings:
    """Validate and resolve component config + environment overrides into typed settings."""
    diagnostics = validate_config(config)
    errors = [d for d in diagnostics if d.level == DiagnosticLevel.ERROR]
    if errors:
        raise ValueError(errors[0].message)

    raw_dict = config if isinstance(config, dict) else {}
    merged = normalized_config(config)

    # Environment overrides apply only when the corresponding key was not set explicitly in config.
    base_url = str(
        raw_dict.get("base_url") or os.environ.get("EVEROS_BASE_URL") or merged["base_url"]
    ).rstrip("/")
    app_id = sanitize_scope_id(
        raw_dict.get("app_id") or os.environ.get("EVEROS_APP_ID") or str(merged["app_id"]),
        "default",
    )
    project_id = sanitize_scope_id(
        raw_dict.get("project_id")
        or os.environ.get("EVEROS_PROJECT_ID")
        or str(merged["project_id"]),
        "default",
    )
    user_id = sanitize_scope_id(
        raw_dict.get("user_id") or os.environ.get("EVEROS_USER_ID") or str(merged["user_id"]),
        "default",
    )
    assistant_sender_id = str(merged["assistant_sender_id"])
    api_key_env = str(merged["api_key_env"])
    api_key = os.environ.get(api_key_env) or None

    r = merged["recall"]
    c = merged["capture"]
    assert isinstance(r, dict) and isinstance(c, dict)

    return EverOSRelaySettings(
        base_url=base_url,
        api_key=api_key,
        app_id=app_id,
        project_id=project_id,
        user_id=user_id,
        assistant_sender_id=assistant_sender_id,
        recall=RecallSettings(
            enabled=bool(r["enabled"]),
            method=str(r["method"]),
            top_k=int(r["top_k"]),
            include_profile=bool(r["include_profile"]),
            inject_mode=str(r["inject_mode"]),
            inject_position=str(r["inject_position"]),
            min_query_chars=int(r["min_query_chars"]),
            max_context_chars=int(r["max_context_chars"]),
            timeout_ms=int(r["timeout_ms"]),
            priority=int(r["priority"]),
            emit_marks=bool(r["emit_marks"]),
        ),
        capture=CaptureSettings(
            enabled=bool(c["enabled"]),
            flush_on_session_end=bool(c["flush_on_session_end"]),
            flush_every_n_turns=int(c["flush_every_n_turns"]),
            timeout_ms=int(c["timeout_ms"]),
        ),
    )
