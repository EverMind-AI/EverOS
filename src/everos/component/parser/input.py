"""ContentItem dict -> everalgo ``RawFile``.

``RawFile`` ships in everalgo-core (always installed), so this module is safe
to import without the ``everos[multimodal]`` extra.

everalgo deliberately never reads the host filesystem (``http(s)`` fetch or
caller-hydrated bytes only). EverOS — the trust boundary that legitimately
touches local files — owns ``file://`` support: :func:`build_raw_file` reads
the file locally (with guardrails) and hands everalgo a *hydrated* RawFile
(``content`` bytes), so the library stays filesystem-stateless.
"""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

import anyio
from everalgo.types import RawFile

from everos.config import Settings
from everos.core.observability.logging import get_logger

from ._fetch import fetch_http_uri, is_http_uri

logger = get_logger(__name__)

type RawFileBuilder = Callable[[dict[str, Any]], Awaitable[RawFile]]


def to_raw_file(item: dict[str, Any]) -> RawFile:
    """Build an :class:`everalgo.types.RawFile` from a ContentItem dict.

    ``uri``-backed items are returned as a bare uri RawFile; ``base64``-backed
    items are decoded and keyed by the item's ``ext`` (everalgo dispatches by
    extension).

    Note: ``file://`` and ``http(s)`` uris are **not** fetched here — they
    are hydrated upstream by :func:`build_raw_file`, which applies the file
    and address policies. Parse a RawFile from this function only after that.

    Raises:
        ValueError: When the item carries neither ``uri`` nor ``base64``.
    """
    uri = item.get("uri")
    if uri:
        return RawFile(uri=uri)
    encoded = item.get("base64")
    if encoded:
        return RawFile(
            content=base64.b64decode(encoded),
            extension=(item.get("ext") or "").lstrip(".").lower(),
            mime=item.get("mime") or "",
        )
    raise ValueError(
        f"content item has neither uri nor base64 (type={item.get('type')!r})"
    )


def _is_file_uri(uri: str) -> bool:
    return urlparse(uri).scheme == "file"


def _file_uri_path(uri: str) -> Path:
    """Parse a ``file://`` uri into a local path with its symlinks resolved.

    ``url2pathname`` does the percent-decoding and, on Windows, turns the
    URI's leading-slash drive form (``/C:/x``) into a real path — a plain
    ``unquote`` leaves ``/C:/x``, which is not the same file.

    The resolve is non-strict: a missing path is not an error here, so the
    allowlist can be checked before the caller learns whether the file exists.

    Raises ``ValueError`` for a remote host component or a path that cannot be
    canonicalised (a symlink loop). Messages name the caller's ``uri``, never
    the resolved path, which would reveal where a symlink points or the
    server's working directory.
    """
    parsed = urlparse(uri)
    if parsed.netloc and parsed.netloc not in ("", "localhost"):
        raise ValueError(f"file uri with remote host not supported: {parsed.netloc!r}")
    try:
        return Path(url2pathname(parsed.path)).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        logger.debug("file_uri_unresolvable", uri=uri, error=str(exc))
        raise ValueError(f"cannot resolve file uri {uri!r}") from exc


def _validated_file_path(uri: str, settings_source: Callable[[], Settings]) -> Path:
    """Resolve + guardrail-check a ``file://`` uri (synchronous fs ops).

    This is the host-filesystem access everalgo refuses by design, so the
    guardrails live here (the application trust boundary):

    * refused outright unless ``settings.multimodal.file_uri_allow_dirs`` names
      at least one directory (default-deny: an API caller must not be able to
      read arbitrary host files, such as ``~/.ssh``), before the path is
      touched at all;
    * the symlink-resolved path must lie inside one of those directories, and
      that is checked before the file is looked at, so a refused path does not
      reveal whether it exists;
    * the path that is read is checked again, so a directory swapped for a
      symlink between the two resolves cannot lead outside the roots;
    * the path must be an existing regular file;
    * size-capped by ``settings.multimodal.file_uri_max_bytes``.

    Error messages name the caller's ``uri`` only, never a resolved path.

    Raises:
        ValueError: disabled / out-of-allowlist / missing / non-regular /
            oversized file.
    """
    cfg = settings_source().multimodal
    if not cfg.file_uri_allow_dirs:
        raise ValueError(
            "file uri reading is disabled; set EVEROS_MULTIMODAL__FILE_URI_ALLOW_DIRS "
            "to the directories EverOS may read"
        )
    allow = [Path(d).expanduser().resolve() for d in cfg.file_uri_allow_dirs]
    outside = ValueError(
        f"file uri {uri!r} is outside the allowed roots "
        "(set EVEROS_MULTIMODAL__FILE_URI_ALLOW_DIRS to permit it)"
    )
    path = _file_uri_path(uri)
    if not any(path.is_relative_to(r) for r in allow):
        raise outside

    try:
        path = path.resolve(strict=True)
    except OSError as exc:
        logger.debug("file_uri_unresolvable", uri=uri, error=str(exc))
        raise ValueError(f"cannot resolve file uri {uri!r}") from exc
    if not any(path.is_relative_to(r) for r in allow):
        raise outside
    if not path.is_file():
        raise ValueError(f"file uri {uri!r} is not a regular file")

    size = path.stat().st_size
    if size > cfg.file_uri_max_bytes:
        raise ValueError(
            f"file uri target too large: {size} bytes "
            f"(cap {cfg.file_uri_max_bytes}; raise "
            "EVEROS_MULTIMODAL__FILE_URI_MAX_BYTES)"
        )
    return path


async def read_file_uri(
    uri: str,
    *,
    settings_source: Callable[[], Settings],
    ext_hint: str | None = None,
) -> tuple[bytes, str]:
    """Read a guardrail-checked ``file://`` asset into ``(bytes, extension)``.

    Args:
        uri: The ``file://`` uri to read.
        settings_source: Reads the ``[multimodal]`` file guardrails, once per file.
        ext_hint: Extension to report instead of the file's own suffix.

    Raises:
        ValueError: missing / non-regular / oversized / out-of-allowlist file.
    """
    path = _validated_file_path(uri, settings_source)
    content = await anyio.Path(path).read_bytes()
    ext = (ext_hint or path.suffix).lstrip(".").lower()
    logger.debug("file_uri_hydrated", path=str(path), ext=ext)
    return content, ext


async def build_raw_file(
    item: dict[str, Any], *, settings_source: Callable[[], Settings]
) -> RawFile:
    """Build a RawFile for the parser, hydrating ``file://`` and ``http(s)`` uris.

    A ``file://`` uri is read here into a hydrated RawFile (``content`` bytes
    + ``extension``) so everalgo never touches the filesystem. An ``http(s)``
    uri is fetched here under the private-address policy of
    :func:`~everos.component.parser._fetch.fetch_http_uri`; the RawFile keeps
    the uri, so the parser still treats it as a web page. ``base64`` payloads
    route through the synchronous :func:`to_raw_file`. The original item dict
    is left unchanged (the buffer keeps the uri, not the inlined bytes).
    """
    uri = item.get("uri")
    if uri and is_http_uri(uri):
        cfg = settings_source().multimodal
        body, mime = await fetch_http_uri(
            uri,
            allow_hosts=cfg.uri_allow_hosts,
            max_bytes=cfg.uri_max_bytes,
            proxy=cfg.uri_proxy.get_secret_value() if cfg.uri_proxy else None,
        )
        return RawFile(uri=uri, content=body, mime=mime)
    if uri and _is_file_uri(uri):
        content, ext = await read_file_uri(
            uri, ext_hint=item.get("ext"), settings_source=settings_source
        )
        return RawFile(content=content, extension=ext, mime=item.get("mime") or "")
    return to_raw_file(item)
