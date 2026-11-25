"""fetch_http_uri: http(s) content items cannot reach private addresses.

Every test injects the resolver and the HTTP transport, so nothing leaves the
process: the resolver maps host names to addresses, and the transport records
which address each request was sent to.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import httpx
import pytest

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
