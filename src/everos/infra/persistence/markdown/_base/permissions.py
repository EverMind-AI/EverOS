"""Owner-only mode bits for files written outside :class:`MarkdownWriter`."""

from __future__ import annotations

import os
from pathlib import Path

_PRIVATE_DIR = 0o700
_PRIVATE_FILE = 0o600
_POSIX = os.name == "posix"


def secure_dir(path: Path) -> None:
    """Make one directory owner-only on POSIX; no-op elsewhere."""
    if _POSIX and path.is_dir():
        os.chmod(path, _PRIVATE_DIR)


def secure_file(path: Path) -> None:
    """Make one file owner-only on POSIX; no-op elsewhere."""
    if _POSIX and path.is_file():
        os.chmod(path, _PRIVATE_FILE)
