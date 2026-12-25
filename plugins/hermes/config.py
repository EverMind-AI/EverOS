"""Plugin configuration: ``$HERMES_HOME/everos.json``.

Kept apart from ``__init__`` because Hermes imports ``cli.py`` on its own,
without running the package ``__init__``; ``cli.py`` can only reach what
lives in sibling modules.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SCOPE_MAX = 128  # EverOS caps scope/session ids at 128 chars (422 above)

DEFAULTS: dict[str, Any] = {
    "base_url": "http://127.0.0.1:8000",
    "agent_id": "hermes",
    "query_max_units": 500,
}

_SCHEME_RE = re.compile(r"^https?://", re.I)
_OWNER_ID_RE = re.compile(r"^[a-zA-Z0-9_.@+-]+$")


def normalize_owner_id(raw: str, fallback: str) -> str:
    """Return one stable EverOS-safe owner id for capture *and* recall.

    EverOS writes ``sender_id`` into a directory segment, so ``/add`` accepts
    only ``[a-zA-Z0-9_.@+-]``, rejects ``.``/``..``, and caps the value at 128
    characters.  Preserve already-valid ids.  Invalid/overlong ids get a
    readable stem plus a short hash so distinct OS/user names do not collapse
    onto the same owner after sanitization.
    """
    value = raw.strip() or fallback
    if value not in (".", "..") and len(value) <= SCOPE_MAX and _OWNER_ID_RE.fullmatch(value):
        return value

    stem = re.sub(r"[^a-zA-Z0-9_.@+-]+", "-", value).strip("-.")
    if not stem:
        stem = fallback
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    stem = stem[: SCOPE_MAX - len(digest) - 1].rstrip("-.") or fallback
    return f"{stem}-{digest}"


def normalize_base_url(raw: str | None) -> str:
    """Scheme-less values (``localhost:8000``) get ``http://``; a value that
    still doesn't parse falls back to the default (a broken URL would silently
    disable recall, capture AND provisioning at once)."""
    v = raw.strip() if isinstance(raw, str) else ""
    v = v or DEFAULTS["base_url"]
    if not _SCHEME_RE.match(v):
        v = f"http://{v}"
    from urllib.parse import urlparse

    try:
        parsed = urlparse(v)
        if not parsed.netloc:
            v = DEFAULTS["base_url"]
    except Exception:
        v = DEFAULTS["base_url"]
    return v.rstrip("/")


def split_command(raw: str) -> list[str]:
    """argv splitting honoring quotes (a path with spaces stays one token).
    No escapes, no expansion — not a shell."""
    out: list[str] = []
    prev_end = -1
    for m in re.finditer(r'"([^"]*)"|\'([^\']*)\'|([^\s"\']+)', raw):
        piece = next(g for g in m.groups() if g is not None)
        if m.start() == prev_end and out:
            out[-1] += piece  # adjacent quoted/unquoted pieces join into one token
        else:
            out.append(piece)
        prev_end = m.end()
    return [t for t in out if t]


class Config:
    """Plugin-side knobs only — extraction, storage and models stay in
    EverOS's own config (mirror principle)."""

    def __init__(self, values: dict[str, Any]) -> None:
        def s(key: str) -> str | None:  # wrong-typed values must not crash startup
            v = values.get(key)
            return v.strip() if isinstance(v, str) and v.strip() else None

        self.base_url: str = normalize_base_url(s("base_url"))
        raw_user_id = s("user_id") or _os_user()
        self.user_id: str | None = (
            normalize_owner_id(raw_user_id, "user") if raw_user_id else None
        )
        self.agent_id: str = normalize_owner_id(
            s("agent_id") or DEFAULTS["agent_id"], DEFAULTS["agent_id"]
        )
        self.query_max_units: int = _int_or(
            values.get("query_max_units"), DEFAULTS["query_max_units"]
        )
        self.everos_dir: str | None = s("everos_dir")
        raw_cmd = s("start_cmd")
        self.start_cmd: list[str] | None = split_command(raw_cmd) if raw_cmd else None


def _os_user() -> str | None:
    try:
        return getpass.getuser() or None
    except Exception:
        return None


def _int_or(raw: Any, fallback: int) -> int:
    if isinstance(raw, bool):
        return fallback
    try:
        n = int(raw)
        return n if n > 0 else fallback
    except (TypeError, ValueError):
        return fallback


def config_path(hermes_home: str | None) -> Path | None:
    return Path(hermes_home) / "everos.json" if hermes_home else None


def load_config(hermes_home: str | None) -> Config:
    values: dict[str, Any] = {}
    path = config_path(hermes_home)
    if path is not None:
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            values = {}  # missing/corrupt config -> defaults (fail-open)
    return Config(values if isinstance(values, dict) else {})
