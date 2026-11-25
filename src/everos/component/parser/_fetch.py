"""Fetch ``http(s)`` content items for the parser, refusing private addresses.

everalgo's own fetch follows redirects and filters no address: its docs leave
that policy to the caller. EverOS takes ``uri`` items from API callers, so it
fetches them itself and hands everalgo the bytes. Every hop of the fetch:

* resolves the host and refuses it unless every address it resolves to is
  public (globally routable, not multicast). Loopback, private, link-local
  (cloud metadata at ``169.254.169.254``), shared and reserved ranges are
  refused, including IPv4 addresses mapped into IPv6;
* connects to the address it checked, not to a second lookup, so a DNS answer
  that changes between check and connect (rebinding) cannot reach a private
  address. HTTPS keeps the host name for SNI and certificate checks;
* follows at most :data:`MAX_REDIRECTS` redirects, each checked the same way;
* stops reading past ``[multimodal] uri_max_bytes``.

``[multimodal] uri_allow_hosts`` lists host names and networks (CIDR) that may
be private, such as an intranet document server. Proxy environment variables
are ignored: the fetch connects directly to the address it checked.
"""

from __future__ import annotations

__all__ = ["MAX_REDIRECTS", "fetch_http_uri", "is_http_uri"]

import ipaddress
import socket
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import urlsplit

import anyio
import httpx

from everos.core.observability.logging import get_logger

logger = get_logger(__name__)

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
type Resolver = Callable[[str, int], Awaitable[Sequence[str]]]

MAX_REDIRECTS = 5
_TIMEOUT_SECONDS = 30.0
_USER_AGENT = "Mozilla/5.0 (compatible; everos)"


def is_http_uri(uri: str) -> bool:
    """Whether ``uri`` is an ``http`` / ``https`` URL."""
    return urlsplit(uri).scheme in ("http", "https")


async def _resolve(host: str, port: int) -> list[str]:
    infos = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


async def fetch_http_uri(
    uri: str,
    *,
    allow_hosts: Sequence[str],
    max_bytes: int,
    resolve: Resolver = _resolve,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bytes, str]:
    """Fetch ``uri`` under the address policy in the module docstring.

    Args:
        uri: The ``http`` / ``https`` URL a content item names.
        allow_hosts: ``[multimodal] uri_allow_hosts``: host names and CIDR
            networks that may be private.
        max_bytes: ``[multimodal] uri_max_bytes``.
        resolve: Host name lookup (tests inject one).
        transport: The HTTP transport (tests inject one).

    Returns:
        The body and its media type, lower-cased without parameters (empty
        when the response has no ``Content-Type``).

    Raises:
        ValueError: A refused address, too many redirects, an error status,
            a body over ``max_bytes`` or a failed request. Messages name the
            caller's ``uri`` and never the resolved address.
    """
    names, networks = _parse_allow(allow_hosts)
    url = httpx.URL(uri)
    async with httpx.AsyncClient(
        transport=transport,
        follow_redirects=False,
        trust_env=False,
        timeout=_TIMEOUT_SECONDS,
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            if url.scheme not in ("http", "https") or not url.host:
                raise ValueError(f"uri {uri!r} redirects to a non-http(s) location")
            address = await _checked_address(uri, url, names, networks, resolve)
            location = await _get(client, uri, url, address, max_bytes)
            if isinstance(location, tuple):
                return location
            url = url.join(location)
    raise ValueError(f"uri {uri!r} redirects more than {MAX_REDIRECTS} times")


async def _get(
    client: httpx.AsyncClient,
    uri: str,
    url: httpx.URL,
    address: IPAddress,
    max_bytes: int,
) -> tuple[bytes, str] | str:
    """One request pinned to ``address``: the body, or a redirect target."""
    extensions = {"sni_hostname": url.host} if url.scheme == "https" else {}
    headers = {"Host": url.netloc.decode("ascii"), "User-Agent": _USER_AGENT}
    request = client.build_request(
        "GET",
        url.copy_with(host=str(address)),
        headers=headers,
        extensions=extensions,
    )
    try:
        response = await client.send(request, stream=True)
    except httpx.HTTPError as exc:
        logger.info("uri_fetch_failed", uri=uri, error=type(exc).__name__)
        raise ValueError(f"fetching uri {uri!r} failed: {type(exc).__name__}") from exc
    try:
        if response.is_redirect:
            return response.headers["location"]
        if response.is_error:
            raise ValueError(
                f"uri {uri!r} answered HTTP {response.status_code}; nothing to parse"
            )
        declared = int(response.headers.get("content-length") or 0)
        if declared > max_bytes:
            raise _too_large(uri, max_bytes)
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body.extend(chunk)
            if len(body) > max_bytes:
                raise _too_large(uri, max_bytes)
    except httpx.HTTPError as exc:
        raise ValueError(f"fetching uri {uri!r} failed: {type(exc).__name__}") from exc
    finally:
        await response.aclose()
    media_type = response.headers.get("content-type", "").split(";")[0]
    return bytes(body), media_type.strip().lower()


def _too_large(uri: str, max_bytes: int) -> ValueError:
    return ValueError(
        f"uri {uri!r} is larger than {max_bytes} bytes "
        "(raise EVEROS_MULTIMODAL__URI_MAX_BYTES)"
    )


async def _checked_address(
    uri: str,
    url: httpx.URL,
    names: frozenset[str],
    networks: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network],
    resolve: Resolver,
) -> IPAddress:
    """The address to connect to, once every address of the host passes."""
    host = url.host.lower()
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        port = url.port or (443 if url.scheme == "https" else 80)
        try:
            found = await resolve(host, port)
        except OSError as exc:
            raise ValueError(f"cannot resolve the host of uri {uri!r}") from exc
        addresses = [ipaddress.ip_address(a.split("%", 1)[0]) for a in found]
    if not addresses:
        raise ValueError(f"cannot resolve the host of uri {uri!r}")
    if host not in names:
        for address in addresses:
            if not _is_public(address) and not any(address in n for n in networks):
                logger.warning("uri_fetch_refused", uri=uri, address=str(address))
                raise ValueError(
                    f"uri {uri!r} points to a private or reserved address; "
                    "list its host in EVEROS_MULTIMODAL__URI_ALLOW_HOSTS to permit it"
                )
    return addresses[0]


def _is_public(address: IPAddress) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_global and not address.is_multicast


def _parse_allow(
    entries: Sequence[str],
) -> tuple[frozenset[str], list[ipaddress.IPv4Network | ipaddress.IPv6Network]]:
    names: set[str] = set()
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for entry in entries:
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            names.add(entry.lower())
    return frozenset(names), networks
