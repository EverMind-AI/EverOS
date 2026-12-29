"""fetch_http_uri: http(s) content items cannot reach private addresses.

Every test injects the resolver and the HTTP transport, so nothing leaves the
process: the resolver maps host names to addresses, and the transport records
which address each request was sent to.
"""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import Mapping, Sequence

import certifi
import httpx
import pytest

from everos.component.parser import _fetch as fetch_module
from everos.component.parser._fetch import MAX_REDIRECTS, fetch_http_uri

_PUBLIC = "93.184.215.14"


def _resolver(table: Mapping[str, Sequence[str]]):
    async def resolve(host: str, port: int) -> Sequence[str]:
        if host not in table:
            raise OSError(f"unknown host {host}")
        return table[host]

    return resolve


class _Server:
    """A MockTransport that records requests and answers from ``routes``."""

    def __init__(self, routes: Mapping[str, httpx.Response]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = f"{request.headers['host']}{request.url.path}"
        return self.routes.get(key, httpx.Response(404))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


async def _fetch(
    uri: str,
    server: _Server,
    table: Mapping[str, Sequence[str]],
    *,
    allow: Sequence[str] = (),
    max_bytes: int = 1024,
) -> tuple[bytes, str]:
    return await fetch_http_uri(
        uri,
        allow_hosts=allow,
        max_bytes=max_bytes,
        resolve=_resolver(table),
        transport=server.transport,
    )


def _host(uri: str) -> str:
    return httpx.URL(uri).host


async def test_a_public_page_is_fetched_from_the_checked_address() -> None:
    server = _Server(
        {
            "docs.example/page": httpx.Response(
                200,
                content=b"<html>hi</html>",
                headers={"content-type": "Text/HTML; charset=utf-8"},
            )
        }
    )
    body, mime = await _fetch(
        "https://docs.example/page", server, {"docs.example": [_PUBLIC]}
    )
    assert (body, mime) == (b"<html>hi</html>", "text/html")
    sent = server.requests[0]
    assert sent.url.host == _PUBLIC  # pinned: no second lookup at connect
    assert sent.headers["host"] == "docs.example"
    assert sent.extensions["sni_hostname"] == "docs.example"


@pytest.mark.parametrize(
    ("uri", "table"),
    [
        ("http://127.0.0.1:8000/api/v2/memory/search", {}),
        ("http://[::1]/", {}),
        ("http://[::ffff:127.0.0.1]/", {}),  # IPv4 mapped into IPv6
        # IPv6 forms a NAT64 gateway or the stack turns into the IPv4 inside
        ("http://[64:ff9b::a00:5]/", {}),  # NAT64 for 10.0.0.5
        ("http://[::ffff:0:7f00:1]/", {}),  # IPv4-translated 127.0.0.1
        ("http://[::7f00:1]/", {}),  # IPv4-compatible 127.0.0.1
        ("http://[2002:a00:5::1]/", {}),  # 6to4 for 10.0.0.5
        ("http://[64:ff9b:1::a00:5]/", {}),  # local-use NAT64 (RFC 8215)
        ("http://[fec0::1]/", {}),  # deprecated site-local (RFC 3879)
        ("http://nat64.example/", {"nat64.example": ["64:ff9b::a9fe:a9fe"]}),
        ("http://169.254.169.254/latest/meta-data/", {}),  # cloud metadata
        ("http://10.0.0.5/", {}),
        ("http://100.64.0.1/", {}),  # carrier-grade NAT
        ("http://0.0.0.0/", {}),
        ("http://localhost:8000/", {"localhost": ["127.0.0.1"]}),
        ("http://intranet.example/", {"intranet.example": ["192.168.1.10"]}),
        # one private answer is enough: the connection could pick it
        ("http://mixed.example/", {"mixed.example": [_PUBLIC, "10.0.0.1"]}),
    ],
)
async def test_a_private_or_reserved_address_is_refused(
    uri: str, table: Mapping[str, Sequence[str]]
) -> None:
    server = _Server({})
    with pytest.raises(ValueError, match="private or reserved address") as caught:
        await _fetch(uri, server, table)
    assert server.requests == []  # refused before any connection
    for address in table.get(_host(uri), []):
        assert address not in str(caught.value)  # the message names the uri only


async def test_a_redirect_to_a_private_address_is_refused() -> None:
    server = _Server(
        {
            "evil.example/": httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            )
        }
    )
    with pytest.raises(ValueError, match="private or reserved address"):
        await _fetch("http://evil.example/", server, {"evil.example": [_PUBLIC]})
    assert len(server.requests) == 1


async def test_a_relative_redirect_is_followed_and_checked_again() -> None:
    server = _Server(
        {
            "docs.example/old": httpx.Response(301, headers={"location": "/new"}),
            "docs.example/new": httpx.Response(200, content=b"moved"),
        }
    )
    body, _ = await _fetch(
        "http://docs.example/old", server, {"docs.example": [_PUBLIC]}
    )
    assert body == b"moved"
    assert [r.url.path for r in server.requests] == ["/old", "/new"]


async def test_redirects_are_capped() -> None:
    loop = {
        "docs.example/": httpx.Response(
            302, headers={"location": "http://docs.example/"}
        )
    }
    server = _Server(loop)
    with pytest.raises(ValueError, match="redirects more than"):
        await _fetch("http://docs.example/", server, {"docs.example": [_PUBLIC]})
    assert len(server.requests) == MAX_REDIRECTS + 1


async def test_a_redirect_to_another_scheme_is_refused() -> None:
    server = _Server(
        {
            "docs.example/": httpx.Response(
                302, headers={"location": "file:///etc/hosts"}
            )
        }
    )
    with pytest.raises(ValueError, match="non-http"):
        await _fetch("http://docs.example/", server, {"docs.example": [_PUBLIC]})


@pytest.mark.parametrize("allow", [["intranet.example"], ["192.168.0.0/16"]])
async def test_a_listed_host_or_network_may_be_private(allow: list[str]) -> None:
    server = _Server({"intranet.example/doc": httpx.Response(200, content=b"ok")})
    body, _ = await _fetch(
        "http://intranet.example/doc",
        server,
        {"intranet.example": ["192.168.1.10"]},
        allow=allow,
    )
    assert body == b"ok"


async def test_a_nat64_address_of_a_public_ipv4_is_fetched() -> None:
    server = _Server({"v6only.example/doc": httpx.Response(200, content=b"ok")})
    body, _ = await _fetch(
        "http://v6only.example/doc",
        server,
        {"v6only.example": ["64:ff9b::5db8:d70e"]},  # 93.184.215.14
    )
    assert body == b"ok"
    assert server.requests[0].url.host == "64:ff9b::5db8:d70e"


async def test_a_listed_ipv4_network_covers_its_nat64_form() -> None:
    server = _Server({"intranet.example/doc": httpx.Response(200, content=b"ok")})
    body, _ = await _fetch(
        "http://intranet.example/doc",
        server,
        {"intranet.example": ["64:ff9b::a00:5"]},
        allow=["10.0.0.0/8"],
    )
    assert body == b"ok"


async def test_the_tls_context_reads_ssl_cert_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proxy variables are ignored, but a private CA in SSL_CERT_FILE applies."""
    cafiles: list[str | None] = []
    real = ssl.create_default_context

    def spy(*args, **kwargs):
        cafiles.append(kwargs.get("cafile"))
        return real(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", spy)
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    server = _Server({"docs.example/doc": httpx.Response(200, content=b"ok")})
    await _fetch("https://docs.example/doc", server, {"docs.example": [_PUBLIC]})
    assert certifi.where() in cafiles


async def test_a_listed_network_does_not_open_other_private_ranges() -> None:
    server = _Server({})
    with pytest.raises(ValueError, match="private or reserved address"):
        await _fetch("http://127.0.0.1/", server, {}, allow=["192.168.0.0/16"])


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"x" * 11),  # streamed past the cap
        httpx.Response(200, content=b"x", headers={"content-length": "999"}),
    ],
)
async def test_a_body_over_the_cap_is_refused(response: httpx.Response) -> None:
    server = _Server({"docs.example/big": response})
    with pytest.raises(ValueError, match="larger than 10 bytes"):
        await _fetch(
            "http://docs.example/big", server, {"docs.example": [_PUBLIC]}, max_bytes=10
        )


async def test_an_error_status_is_refused() -> None:
    server = _Server({})
    with pytest.raises(ValueError, match="answered HTTP 404"):
        await _fetch("http://docs.example/missing", server, {"docs.example": [_PUBLIC]})


@pytest.mark.parametrize(
    "uri",
    [
        "https://docs.example:port/page",
        "http://999.1.1.1/page",
        "https://docs.example/page\n",
    ],
)
async def test_a_malformed_uri_is_refused(uri: str) -> None:
    """httpx.InvalidURL is not a ValueError, which is what callers map to 415."""
    server = _Server({})
    with pytest.raises(ValueError, match="is not a valid URL"):
        await _fetch(uri, server, {"docs.example": [_PUBLIC]})
    assert server.requests == []


async def test_an_unresolvable_host_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot resolve the host"):
        await _fetch("http://nowhere.example/", _Server({}), {})


async def test_a_connection_error_is_reported_without_the_address() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ValueError, match="failed: ConnectError") as caught:
        await fetch_http_uri(
            "http://docs.example/",
            allow_hosts=[],
            max_bytes=10,
            resolve=_resolver({"docs.example": [_PUBLIC]}),
            transport=httpx.MockTransport(refuse),
        )
    assert _PUBLIC not in str(caught.value)


_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy")


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


def _refusing_transport() -> httpx.MockTransport:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(refuse)


async def test_a_connection_error_points_at_uri_proxy_when_the_env_sets_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fetch ignores HTTPS_PROXY by design; the error says what to set."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp:3128")
    with pytest.raises(ValueError, match="EVEROS_MULTIMODAL__URI_PROXY"):
        await fetch_http_uri(
            "https://docs.example/",
            allow_hosts=[],
            max_bytes=10,
            resolve=_resolver({"docs.example": [_PUBLIC]}),
            transport=_refusing_transport(),
        )


async def test_a_connection_error_has_no_proxy_hint_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    with pytest.raises(ValueError, match=r"failed: ConnectError$"):
        await fetch_http_uri(
            "https://docs.example/",
            allow_hosts=[],
            max_bytes=10,
            resolve=_resolver({"docs.example": [_PUBLIC]}),
            transport=_refusing_transport(),
        )


async def _proxied(
    uri: str, server: _Server, table: Mapping[str, Sequence[str]]
) -> tuple[bytes, str]:
    return await fetch_http_uri(
        uri,
        allow_hosts=[],
        max_bytes=1024,
        proxy="http://proxy.corp:3128",
        resolve=_resolver(table),
        transport=server.transport,
    )


async def test_through_the_proxy_the_request_names_the_host_not_an_address() -> None:
    """The proxy resolves and connects; a host only its DNS knows is left to it."""
    server = _Server({"intranet-only.example/doc": httpx.Response(200, content=b"ok")})
    body, _ = await _proxied("https://intranet-only.example/doc", server, {})
    assert body == b"ok"
    sent = server.requests[0]
    assert sent.url.host == "intranet-only.example"
    assert "sni_hostname" not in sent.extensions


@pytest.mark.parametrize(
    ("uri", "table"),
    [
        ("http://169.254.169.254/latest/meta-data/", {}),
        ("http://localhost:8000/", {"localhost": ["127.0.0.1"]}),
    ],
)
async def test_through_the_proxy_a_locally_private_host_is_still_refused(
    uri: str, table: Mapping[str, Sequence[str]]
) -> None:
    server = _Server({})
    with pytest.raises(ValueError, match="private or reserved address"):
        await _proxied(uri, server, table)
    assert server.requests == []


async def test_through_the_proxy_a_redirect_to_a_private_address_is_refused() -> None:
    server = _Server(
        {
            "evil.example/": httpx.Response(
                302, headers={"location": "http://169.254.169.254/"}
            )
        }
    )
    with pytest.raises(ValueError, match="private or reserved address"):
        await _proxied("http://evil.example/", server, {"evil.example": [_PUBLIC]})


async def test_a_real_proxy_receives_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No injected transport: httpx sends the request to the configured proxy."""
    _clear_proxy_env(monkeypatch)
    seen: list[bytes] = []

    async def proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append(await reader.readline())
        while (await reader.readline()) not in (b"\r\n", b""):
            pass
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nvia proxy")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(proxy, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        body, _ = await fetch_http_uri(
            "http://nowhere.example/page",
            allow_hosts=[],
            max_bytes=1024,
            proxy=f"http://127.0.0.1:{port}",
            resolve=_resolver({}),
        )
    assert body == b"via proxy"
    assert seen == [b"GET http://nowhere.example/page HTTP/1.1\r\n"]


async def test_a_refused_redirect_names_the_host_to_list() -> None:
    """Listing the uri's own host would not help: the message names the hop."""
    server = _Server(
        {
            "docs.example/": httpx.Response(
                302, headers={"location": "http://files.corp/doc"}
            )
        }
    )
    table = {"docs.example": [_PUBLIC], "files.corp": ["10.0.0.7"]}
    with pytest.raises(
        ValueError, match=r"through a redirect to 'files.corp'.*list 'files.corp'"
    ) as caught:
        await _fetch("http://docs.example/", server, table)
    assert "10.0.0.7" not in str(caught.value)


async def test_a_fake_ip_answer_points_at_the_proxy_tool() -> None:
    with pytest.raises(ValueError, match="fake-ip mode"):
        await _fetch(
            "https://docs.example/", _Server({}), {"docs.example": ["198.18.0.9"]}
        )


async def test_a_fetch_past_the_deadline_is_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The per-read timeout alone lets a server trickle bytes for ever."""
    monkeypatch.setattr(fetch_module, "DEADLINE_SECONDS", 0.05)

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    with pytest.raises(ValueError, match=r"took longer than 0\.05 s"):
        await fetch_http_uri(
            "http://docs.example/",
            allow_hosts=[],
            max_bytes=10,
            resolve=_resolver({"docs.example": [_PUBLIC]}),
            transport=httpx.MockTransport(slow),
        )


@pytest.mark.parametrize("status", [200, 204])
async def test_an_empty_body_is_refused(status: int) -> None:
    """Empty content would make everalgo fetch the uri again, unchecked."""
    server = _Server({"docs.example/": httpx.Response(status)})
    with pytest.raises(ValueError, match="empty body"):
        await _fetch("http://docs.example/", server, {"docs.example": [_PUBLIC]})


_OTHER_PUBLIC = "93.184.215.15"


async def test_the_next_checked_address_is_tried_when_one_does_not_connect() -> None:
    """Pinning must not lose the fallback a plain connect has across addresses."""
    tried: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tried.append(request.url.host)
        if request.url.host == _PUBLIC:
            raise httpx.ConnectError("unreachable", request=request)
        return httpx.Response(200, content=b"ok")

    body, _ = await fetch_http_uri(
        "https://docs.example/",
        allow_hosts=[],
        max_bytes=10,
        resolve=_resolver({"docs.example": [_PUBLIC, _OTHER_PUBLIC, _PUBLIC]}),
        transport=httpx.MockTransport(handler),
    )
    assert body == b"ok"
    assert tried == [_PUBLIC, _OTHER_PUBLIC]


async def test_no_address_connecting_reports_the_uri_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    with pytest.raises(ValueError, match=r"failed: ConnectError$") as caught:
        await fetch_http_uri(
            "https://docs.example/",
            allow_hosts=[],
            max_bytes=10,
            resolve=_resolver({"docs.example": [_PUBLIC, _OTHER_PUBLIC]}),
            transport=_refusing_transport(),
        )
    assert _PUBLIC not in str(caught.value)
    assert _OTHER_PUBLIC not in str(caught.value)


async def test_a_6to4_address_is_judged_by_the_ipv4_it_carries() -> None:
    """ipaddress calls all of 2002::/16 non-global on 3.13 but global on
    3.12.3; judging the embedded IPv4 gives the same answer on both."""
    server = _Server({"sixtofour.example/doc": httpx.Response(200, content=b"ok")})
    body, _ = await _fetch(
        "http://sixtofour.example/doc",
        server,
        {"sixtofour.example": ["2002:5db8:d70e::1"]},  # 93.184.215.14
    )
    assert body == b"ok"
