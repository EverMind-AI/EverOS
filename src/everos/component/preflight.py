"""Validate model routes and explicitly probe the configured destinations.

Finish resolution and client construction before sending a request. Equal
calls share a probe, but image, PDF and audio use distinct parser payloads.
Only fixed scenario names and outcomes leave this module. No index is opened.
"""

from __future__ import annotations

import asyncio
import base64
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO

import httpx
from everalgo.llm import (
    LLMMessage,
    StrictOutputModel,
    TextPart,
    image_url_part_from_bytes,
)

from everos.component.embedding import (
    build_embedding_provider,
    resolve_embedding_settings,
)
from everos.component.llm import (
    build_llm_provider,
    llm_client_config,
    resolve_llm_tasks,
    resolve_multimodal_tasks,
)
from everos.component.rerank import (
    RERANK_SCENARIOS,
    build_rerank_provider,
    resolve_rerank_settings,
)
from everos.config import Settings
from everos.core.errors import LLMNotConfiguredError

_TIMEOUT = 10
_PROMPT = 'Reply with JSON {"ok": true}.'
_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
    "AAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


class _Reply(StrictOutputModel):
    ok: bool


@dataclass(repr=False)
class _Probe:
    key: tuple[str, object]
    labels: list[str]
    send: Callable[[], Awaitable[object]]


def _sample(mime: str) -> bytes:
    if mime == "image/png":
        return base64.b64decode(_PNG)
    if mime == "audio/wav":
        buffer = BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", ""))
            audio.writeframes(bytes(16000))
        return buffer.getvalue()
    # One blank page. Compute the cross-reference offsets from the actual bytes.
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, entry in enumerate(
        (
            b"/Type /Catalog /Pages 2 0 R",
            b"/Type /Pages /Kids [3 0 R] /Count 1",
            b"/Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Resources <<>>",
        ),
        1,
    ):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n<< ".encode() + entry + b" >>\nendobj\n"
    start = len(pdf)
    pdf += b"xref\n0 4\n0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    return (
        pdf
        + f"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    )


def _message(mime: str) -> LLMMessage:
    if not mime:
        return LLMMessage(role="user", content=_PROMPT)
    return LLMMessage(
        role="user",
        content=[
            image_url_part_from_bytes(_sample(mime), mime),
            TextPart(text=_PROMPT),
        ],
    )


def _validate_destination(model: str | None, url: str | None) -> None:
    if not model or not model.strip():
        raise ValueError("Missing model")
    parsed = httpx.URL(url or "")
    if parsed.scheme not in {"http", "https"} or not parsed.host or parsed.userinfo:
        raise ValueError("Invalid model destination")


def _media_type(task: str) -> str:
    if task.startswith("audio."):
        return "audio/wav"
    if task.endswith("_image"):
        return "image/png"
    return "application/pdf"


async def check_model_routes(
    settings: Settings, *, remote: bool, timeout_seconds: float = _TIMEOUT
) -> list[tuple[str, str]]:
    """Return safe status and route names for each distinct request."""
    probes: list[_Probe] = []

    def duplicate(label: str, kind: str, config: object) -> bool:
        key = (kind, config)
        for probe in probes:
            if probe.key == key:
                probe.labels.append(label)
                return True
        return False

    section = "llm"
    try:
        chat = resolve_llm_tasks(settings)
        section = "multimodal"
        media = resolve_multimodal_tasks(settings)
        for task, route in [*chat.items(), *media.items()]:
            is_chat = task in chat
            section = f"llm.{task}" if is_chat else f"multimodal.{task}"
            try:
                config = llm_client_config(route)
            except LLMNotConfiguredError:
                if is_chat or route.headers is not None or route.settings.api_key:
                    raise
                continue
            _validate_destination(config.model, config.base_url)
            mime = "" if is_chat else _media_type(task)
            config = replace(
                config,
                max_retries=0,
                invalid_reply_retries=0,
                truncated_reply_retries=0,
            )
            if duplicate(section, mime, config):
                continue
            client = build_llm_provider(config)
            probes.append(
                _Probe(
                    (mime, config),
                    [section],
                    partial(client.achat, [_message(mime)], response_format=_Reply),
                )
            )

        section = "embedding"
        embedding = resolve_embedding_settings(settings)
        if embedding.provider_ref or embedding.api_key:
            _validate_destination(embedding.model, embedding.base_url)
            embedder = build_embedding_provider(
                embedding.model_copy(update={"max_retries": 0})
            )

            async def embed() -> None:
                if len(await embedder.embed_query("test")) != embedding.dim:
                    raise ValueError("Embedding too short")

            probes.append(_Probe((section, embedding), [section], embed))

        section = "rerank"
        resolve_rerank_settings(settings)
        shared = asyncio.Semaphore(settings.rerank.max_concurrent)
        for kind in RERANK_SCENARIOS:
            section = f"rerank.{kind}"
            rank = resolve_rerank_settings(settings, kind)
            if not (rank.provider_ref or rank.api_key or rank.provider == "vllm"):
                continue
            _validate_destination(rank.model, rank.base_url)
            rank = rank.model_copy(update={"sources": {}, "max_retries": 0})
            key = rank.model_dump(exclude={"provider_ref", "endpoint"})
            if duplicate(section, "rerank", key):
                continue
            provider = build_rerank_provider(rank, shared_limit=shared)
            probes.append(
                _Probe(
                    ("rerank", key),
                    [section],
                    partial(provider.rerank, "test", ["test"]),
                )
            )
    except (ValueError, httpx.InvalidURL, LLMNotConfiguredError):
        return [("invalid", section)]
    if not remote:
        return [("offline", "Model configuration valid")]

    limit = asyncio.Semaphore(4)

    async def run(probe: _Probe) -> tuple[str, str]:
        labels = ", ".join(probe.labels)
        try:
            async with limit, asyncio.timeout(timeout_seconds):
                await probe.send()
        except TimeoutError:
            return "timeout", labels
        except Exception:
            # Transports may include request URLs or response bodies in errors.
            return "failed", labels
        return "ok", labels

    return list(await asyncio.gather(*(run(probe) for probe in probes)))
