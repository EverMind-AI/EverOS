"""Route hydrated files through the actual optional parser and a stub HTTP API."""

from __future__ import annotations

import asyncio
import base64
import json
from functools import partial
from io import BytesIO
from typing import Any

import httpx
import pytest
from everalgo.types import RawFile
from starlette.datastructures import UploadFile

from everos.component.llm import resolve_multimodal_tasks
from everos.component.parser import aparse_file, build_raw_file
from everos.config import Settings
from everos.core.errors import LLMNotConfiguredError, LLMServiceError
from everos.memory.extract.parser import enrich_content_items
from everos.service import build_application, build_providers

pytest.importorskip("everalgo.parser")

_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
    "AAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
)


async def test_mixed_add_and_knowledge_use_their_own_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        llm={"api_key": "text-only"},
        providers={
            "media": {
                "api_key": "media-only",
                "endpoints": {
                    "images": {
                        "base_url": "https://images.test/v1",
                        "capabilities": ["vision"],
                    },
                    "speech": {
                        "base_url": "https://speech.test/v1",
                        "capabilities": ["audio"],
                        "auth": "none",
                    },
                },
            }
        },
        multimodal={
            "provider_ref": "media",
            "vision": {
                key: {"model": key}
                for key in ("add_image", "add_pdf", "knowledge_image", "knowledge_pdf")
            },
            "audio": {key: {"model": key + "_audio"} for key in ("add", "knowledge")},
        },
    )
    requests = {}
    active = peak = 0
    pair_ready = asyncio.Event()

    async def send(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        nonlocal active, peak
        body = json.loads(request.content)
        model = body["model"]
        part = body["messages"][-1]["content"][0]
        assert part["type"] == "image_url"
        requests[model] = (
            request.url.host,
            request.headers.get("authorization"),
            part["image_url"]["url"].split(";")[0],
        )
        active += 1
        peak = max(peak, active)
        if active == 2:
            pair_ready.set()
        await asyncio.wait_for(pair_ready.wait(), timeout=5)
        active -= 1
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chat-test",
                "model": model,
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"text": model}),
                        },
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    client = build_providers(settings).multimodal_llm
    items = [
        {"type": "image", "ext": "png", "base64": _PNG},
        {"type": "file", "ext": "pdf", "mime": "audio/wav", "base64": "YWJj"},
        {"type": "audio", "mime": "audio/wav", "base64": "YWJj"},
    ]
    await enrich_content_items(
        items,
        llm=client,
        raw_file_builder=partial(build_raw_file, settings_source=lambda: settings),
        max_concurrency=2,
    )
    assert [item["parsed_content"] for item in items] == [
        "add_image",
        "add_pdf",
        "add_audio",
    ]
    assert peak == 2
    for ext, data in [
        ("png", base64.b64decode(_PNG)),
        ("pdf", b"pdf"),
        ("wav", b"audio"),
    ]:
        await aparse_file(
            RawFile(content=data, extension=ext), llm=client, ingress="knowledge"
        )
    for source in ("add", "knowledge"):
        assert requests[source + "_image"] == (
            "images.test",
            "Bearer media-only",
            "data:image/png",
        )
        assert requests[source + "_pdf"] == (
            "images.test",
            "Bearer media-only",
            "data:application/pdf",
        )
        assert requests[source + "_audio"] == ("speech.test", None, "data:audio/wav")


async def test_url_uses_fetched_mime_and_only_configured_modalities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        llm={"api_key": "text"},
        multimodal={
            "audio": {
                "add": {
                    "api_key": "url-key",
                    "base_url": "https://audio.test/v1",
                    "sdk_max_retries": 0,
                }
            }
        },
    )
    client = build_providers(settings).multimodal_llm
    requests = []

    async def fail(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        requests.append(request.url.host)
        return httpx.Response(
            400, request=request, json={"error": {"message": "stub failure"}}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", fail)
    url = RawFile(
        content=b"sound",
        uri="https://files.test/as.pdf",
        extension="pdf",
        mime="audio/wav",
    )
    with pytest.raises(LLMServiceError):
        await aparse_file(url, llm=client)
    with pytest.raises(LLMNotConfiguredError):
        await aparse_file(url, llm=client, ingress="knowledge")
    assert requests == ["audio.test"]


async def test_knowledge_upload_uses_knowledge_route_at_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        llm={"api_key": "text"},
        multimodal={
            "api_key": "media",
            "model": "parent",
            "extra": {"top_p": 0.9},
            "sdk_max_retries": 0,
            "vision": {
                "knowledge_pdf": {
                    "base_url": "https://reader.test/v1",
                    "model": "reader",
                }
            },
        },
    )
    application = build_application(settings)
    calls = []

    async def fail(
        _client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        calls.append((request.url.host, json.loads(request.content)["model"]))
        return httpx.Response(
            400, request=request, json={"error": {"message": "invalid PDF"}}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", fail)
    with pytest.raises(LLMServiceError):
        await application.knowledge.create_from_upload(
            UploadFile(BytesIO(b"pdf"), filename="a.pdf"), title="Upload"
        )
    selected = resolve_multimodal_tasks(settings)["vision.knowledge_pdf"].settings.model
    assert selected == "reader"
    assert calls == [("reader.test", selected)]
