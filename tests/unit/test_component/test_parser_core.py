"""aparse_file: a page EverOS fetched is still parsed as a web page.

build_raw_file hands everalgo the fetched bytes together with the uri. Without
the routing in aparse_file, everalgo would treat them as an anonymous file
(routing by extension, no HTML fallback for an unknown Content-Type).
"""

from __future__ import annotations

from typing import Any

import pytest
from everalgo.types import Modality, ParsedContent, RawFile

from everos.component.parser import aparse_file

pytest.importorskip("everalgo.parser")


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def url_aparse(raw_file: RawFile, *, llm: Any) -> ParsedContent:
        calls.append("url")
        return ParsedContent(text="page", modality=Modality.URL)

    async def aparse(raw_file: RawFile, *, llm: Any) -> ParsedContent:
        calls.append("file")
        return ParsedContent(text="file", modality=Modality.DIRECT)

    monkeypatch.setattr("everalgo.parser.url.aparse", url_aparse)
    monkeypatch.setattr("everalgo.parser.aparse", aparse)
    return calls


async def test_a_fetched_page_goes_to_the_url_parser(routed: list[str]) -> None:
    raw = RawFile(uri="https://docs.example/a", content=b"<html/>", mime="text/html")
    assert (await aparse_file(raw, llm=object())).text == "page"
    assert routed == ["url"]


@pytest.mark.parametrize(
    "raw",
    [
        RawFile(content=b"abc", extension="txt"),
        RawFile(uri="file:///srv/a.txt", content=b"abc", extension="txt"),
    ],
)
async def test_other_hydrated_files_go_to_the_file_parser(
    routed: list[str], raw: RawFile
) -> None:
    await aparse_file(raw, llm=object())
    assert routed == ["file"]
