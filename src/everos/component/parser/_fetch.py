"""Fetch ``http(s)`` content items for the parser, refusing private addresses.

everalgo's own fetch follows redirects and filters no address: its docs leave
that policy to the caller. EverOS takes ``uri`` items from API callers, so it
fetches them itself and hands everalgo the bytes. Every hop of the fetch:

* resolves the host and refuses it unless every address it resolves to is
  public (globally routable, not multicast). Loopback, private, link-local
  (cloud metadata at ``169.254.169.254``), shared and reserved ranges are
  refused. An IPv6 address that carries an IPv4 address (mapped, NAT64
  ``64:ff9b::/96``, translated, compatible, 6to4) is judged by that IPv4
  address, which a NAT64 gateway, a relay or the stack connects to, and the
  local-use NAT64 prefix ``64:ff9b:1::/48`` is never public. These are spelt
  out rather than left to ``ipaddress``, whose ranges differ by Python patch
  release (3.12.3 reports 6to4 and local-use NAT64 as global);
* connects to the addresses it checked, not to a second lookup, so a DNS
  answer that changes between check and connect (rebinding) cannot reach a
  private address. They are tried in resolver order until one connects, and
  HTTPS keeps the host name for SNI and certificate checks;
* follows at most :data:`MAX_REDIRECTS` redirects, each checked the same way;
* refuses an empty body: everalgo fetches a uri RawFile without content
  itself, past this policy, so a fetched RawFile always carries bytes;
* stops reading past ``[multimodal] uri_max_bytes``, and gives up after
  :data:`DEADLINE_SECONDS` in all, so a server that trickles bytes cannot hold
  a parse open.

Logs name the host only: a presigned URL carries its signature in the query.

``[multimodal] uri_allow_hosts`` lists host names and networks (CIDR) that may
be private, such as an intranet document server.

Proxy environment variables are ignored: the fetch connects directly to the
address it checked. ``SSL_CERT_FILE`` / ``SSL_CERT_DIR`` still apply, so a
private CA keeps working. A network with no direct way out sets ``[multimodal]
uri_proxy`` instead. Through a proxy, the proxy resolves and connects, so the
fetch can no longer pin the address: a host that resolves locally is still
checked, one that does not is left to the proxy, and what the proxy can reach
decides what a uri can reach.
"""

from __future__ import annotations

__all__ = ["DEADLINE_SECONDS", "MAX_REDIRECTS", "fetch_http_uri", "is_http_uri"]

import ipaddress
import socket
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import urlsplit
from urllib.request import getproxies_environment

import anyio
import httpx

from everos.core.observability.logging import get_logger

logger = get_logger(__name__)

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
type Resolver = Callable[[str, int], Awaitable[Sequence[str]]]

MAX_REDIRECTS = 5
DEADLINE_SECONDS = 120.0
_TIMEOUT_SECONDS = 30.0
# Proxy tools in fake-ip mode (Clash, Surge with TUN) answer every name here.
_FAKE_IP = ipaddress.ip_network("198.18.0.0/15")
_USER_AGENT = "Mozilla/5.0 (compatible; everos)"
# IPv6 prefixes whose last 32 bits are an IPv4 address that a translator or
# the stack connects to: NAT64 (RFC 6052), IPv4-translated (RFC 2765) and
# IPv4-compatible (RFC 4291). IPv4-mapped is read through ``ipv4_mapped``.
_EMBEDS_IPV4 = tuple(
    ipaddress.IPv6Network(n) for n in ("64:ff9b::/96", "::ffff:0:0:0/96", "::/96")
)
# RFC 8215 local-use NAT64: translates into the operator's own networks, and
# where the IPv4 address sits depends on the prefix length the operator chose.
_LOCAL_NAT64 = ipaddress.IPv6Network("64:ff9b:1::/48")
# Site-local, deprecated by RFC 3879; Python still reports it as global.
_SITE_LOCAL = ipaddress.IPv6Network("fec0::/10")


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
    proxy: str | None = None,
    resolve: Resolver = _resolve,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bytes, str]:
    """Fetch ``uri`` under the address policy in the module docstring.

    Args:
        uri: The ``http`` / ``https`` URL a content item names.
        allow_hosts: ``[multimodal] uri_allow_hosts``: host names and CIDR
            networks that may be private.
        max_bytes: ``[multimodal] uri_max_bytes``.
        proxy: ``[multimodal] uri_proxy``; ``None`` connects directly.
        resolve: Host name lookup (tests inject one).
        transport: The HTTP transport (tests inject one); it replaces the
            network, the proxy included.

    Returns:
        The body and its media type, lower-cased without parameters (empty
        when the response has no ``Content-Type``).

    Raises:
        ValueError: A refused address, too many redirects, an error status,
            a body over ``max_bytes``, a fetch past :data:`DEADLINE_SECONDS`
            or a failed request. Messages name the caller's ``uri`` (and a
            redirect's host) and never a resolved address.
    """
    try:
        with anyio.fail_after(DEADLINE_SECONDS):
            return await _follow(uri, allow_hosts, max_bytes, proxy, resolve, transport)
    except TimeoutError as exc:
        logger.info("uri_fetch_timed_out", host=httpx.URL(uri).host)
        raise ValueError(
            f"fetching uri {uri!r} took longer than {DEADLINE_SECONDS:g} s"
        ) from exc


async def _follow(
    uri: str,
    allow_hosts: Sequence[str],
    max_bytes: int,
    proxy: str | None,
    resolve: Resolver,
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[bytes, str]:
    """Fetch ``uri``, following and checking each redirect."""
    names, networks = _parse_allow(allow_hosts)
    try:
        url = httpx.URL(uri)
    except httpx.InvalidURL as exc:
        raise ValueError(f"uri {uri!r} is not a valid URL: {exc}") from exc
    async with httpx.AsyncClient(
        transport=transport,
        proxy=proxy if transport is None else None,
        follow_redirects=False,
        trust_env=False,
        # trust_env=False also drops SSL_CERT_FILE / SSL_CERT_DIR; read them
        # here so a private CA still verifies while proxy variables stay off.
        verify=httpx.create_ssl_context(),
        timeout=_TIMEOUT_SECONDS,
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            if url.scheme not in ("http", "https") or not url.host:
                raise ValueError(f"uri {uri!r} redirects to a non-http(s) location")
            addresses = await _checked_addresses(
                uri, url, names, networks, resolve, via_proxy=proxy is not None
            )
            pins = [None] if proxy is not None or addresses is None else addresses
            location = await _get_any(client, uri, url, pins, max_bytes)
            if isinstance(location, tuple):
                return location
            url = url.join(location)
    raise ValueError(f"uri {uri!r} redirects more than {MAX_REDIRECTS} times")


class _UnreachableError(Exception):
    """One address did not connect; the next may."""


async def _get_any(
    client: httpx.AsyncClient,
    uri: str,
    url: httpx.URL,
    pins: Sequence[IPAddress | None],
    max_bytes: int,
) -> tuple[bytes, str] | str:
    """:func:`_get` on each checked address in turn until one connects."""
    for pin in pins:
        try:
            return await _get(client, uri, url, pin, max_bytes)
        except _UnreachableError as exc:
            failure = exc.__cause__
    error = type(failure).__name__
    logger.info("uri_fetch_failed", host=url.host, error=error)
    hint = _proxy_hint() if pins[-1] is not None else ""
    raise ValueError(f"fetching uri {uri!r} failed: {error}{hint}") from failure


async def _get(
    client: httpx.AsyncClient,
    uri: str,
    url: httpx.URL,
    pin: IPAddress | None,
    max_bytes: int,
) -> tuple[bytes, str] | str:
    """One request, pinned to ``pin`` unless it goes through the proxy.

    Returns the body and media type, or the redirect target. Raises
    :class:`_UnreachableError` when the connection cannot be made.
    """
    if pin is None:
        request = client.build_request("GET", url, headers={"User-Agent": _USER_AGENT})
    else:
        request = client.build_request(
            "GET",
            url.copy_with(host=str(pin)),
            headers={"Host": url.netloc.decode("ascii"), "User-Agent": _USER_AGENT},
            extensions={"sni_hostname": url.host} if url.scheme == "https" else {},
        )
    try:
        response = await client.send(request, stream=True)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise _UnreachableError from exc
    except httpx.HTTPError as exc:
        logger.info("uri_fetch_failed", host=url.host, error=type(exc).__name__)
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
    if not body:
        raise ValueError(f"uri {uri!r} answered an empty body; nothing to parse")
    media_type = response.headers.get("content-type", "").split(";")[0]
    return bytes(body), media_type.strip().lower()


def _proxy_hint() -> str:
    """Point a direct fetch that cannot connect at ``uri_proxy``.

    Only when the environment names a proxy, which suggests the network needs
    one: the fetch ignores those variables by design.
    """
    found = getproxies_environment()
    if not any(found.get(k) for k in ("http", "https", "all")):
        return ""
    return (
        "; the environment sets a proxy, which this fetch does not use. If the "
        "network has no direct way out, set EVEROS_MULTIMODAL__URI_PROXY"
    )


def _too_large(uri: str, max_bytes: int) -> ValueError:
    return ValueError(
        f"uri {uri!r} is larger than {max_bytes} bytes "
        "(raise EVEROS_MULTIMODAL__URI_MAX_BYTES)"
    )


async def _checked_addresses(
    uri: str,
    url: httpx.URL,
    names: frozenset[str],
    networks: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network],
    resolve: Resolver,
    *,
    via_proxy: bool,
) -> list[IPAddress] | None:
    """The addresses to connect to, once every address of the host passes.

    Through a proxy, a host that does not resolve here is left to the proxy
    (an intranet name only its DNS knows), and ``None`` is returned.
    """
    host = url.host.lower()
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        port = url.port or (443 if url.scheme == "https" else 80)
        try:
            found = await resolve(host, port)
        except OSError as exc:
            if via_proxy:
                return None
            raise ValueError(f"cannot resolve the host of uri {uri!r}") from exc
        addresses = [ipaddress.ip_address(a.split("%", 1)[0]) for a in found]
    if not addresses:
        if via_proxy:
            return None
        raise ValueError(f"cannot resolve the host of uri {uri!r}")
    if host not in names:
        for address in addresses:
            target = _ipv4_inside(address) or address
            if not _is_public(target) and not any(
                address in n or target in n for n in networks
            ):
                logger.warning("uri_fetch_refused", host=host, address=str(address))
                raise _refused(uri, host, address)
    return list(dict.fromkeys(addresses))


def _refused(uri: str, host: str, address: IPAddress) -> ValueError:
    """Say which host to list; never the address it resolved to."""
    via = ""
    if host != httpx.URL(uri).host.lower():
        via = f" through a redirect to {host!r}"
    hint = ""
    if address in _FAKE_IP:
        hint = (
            " (a proxy tool in fake-ip mode answers every name from "
            "198.18.0.0/15; see docs/multimodal.md)"
        )
    return ValueError(
        f"uri {uri!r} points{via} to a private or reserved address; list "
        f"{host!r} in EVEROS_MULTIMODAL__URI_ALLOW_HOSTS to permit it{hint}"
    )


def _ipv4_inside(address: IPAddress) -> ipaddress.IPv4Address | None:
    """The IPv4 address an IPv6 address carries and connects to, if any."""
    if not isinstance(address, ipaddress.IPv6Address):
        return None
    if address.ipv4_mapped:
        return address.ipv4_mapped
    if address.sixtofour:  # 2002::/16 (RFC 3056)
        return address.sixtofour
    if any(address in n for n in _EMBEDS_IPV4):
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return None


def _is_public(address: IPAddress) -> bool:
    if address in _LOCAL_NAT64 or address in _SITE_LOCAL:
        return False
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
