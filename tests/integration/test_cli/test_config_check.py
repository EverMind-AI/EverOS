"""Exercise preflight through the CLI and real model adapters with stub HTTP."""

from __future__ import annotations

import asyncio
import base64
import json
import zlib
from pathlib import Path

import httpx
import pytest
from click.testing import Result
from typer.testing import CliRunner

from everos.entrypoints.cli.main import app


def _check(root: Path, *args: str) -> Result:
    return CliRunner().invoke(app, ["config", "check", "--root", str(root), *args])


def test_local_validation_and_show_never_send_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        calls.append(request.url.host)
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    path = tmp_path / "everos.toml"
    path.write_text('[llm]\napi_key = "test-only"\n')
    result = _check(tmp_path)
    assert result.exit_code == 0, result.output
    assert "offline" in result.output
    shown = CliRunner().invoke(app, ["config", "show", "--root", str(tmp_path)])
    assert shown.exit_code == 0
    path.write_text(
        '[llm]\napi_key = "test-only"\n[rerank.agent_case]\nprovider_ref = "missing"\n'
    )
    bad = _check(tmp_path, "--remote")
    assert bad.exit_code == 2
    assert "rerank.agent_case" in bad.output
    assert "test-only" not in bad.output
    assert not calls


def test_remote_checks_each_payload_and_effective_destination_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "everos.toml").write_text("""
[llm]
api_key = "chat-key"
base_url = "https://chat.test/v1"
model = "chat"
max_tokens = 64
temperature = 0.0
timeout_seconds = 60
[llm.language]
timeout_seconds = 60
max_tokens = 64
temperature = 0.0
[llm.episode]
model = "writer"
[multimodal]
api_key = "media-key"
base_url = "https://media.test/v1"
model = "media"
[embedding]
api_key = "embedding-key"
base_url = "https://embed.test/v1"
dim = 2
[rerank]
provider = "vllm"
base_url = "https://rank.test/v1"
model = "rank"
[rerank.knowledge_topic]
model = "topics"
""")
    calls = set()
    active = peak = 0

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        body = json.loads(request.content)
        host = request.url.host
        if host == "embed.test":
            key = (host, "embedding")
            data = {
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.4]}],
            }
        elif host == "rank.test":
            key = (host, body["model"])
            data = {"results": [{"index": 0, "relevance_score": 0.8}]}
        else:
            content = body["messages"][0]["content"]
            label = body["model"]
            if isinstance(content, list):
                url = next(
                    part["image_url"]["url"]
                    for part in content
                    if part["type"] == "image_url"
                )
                label, encoded = url.split(";base64,")
                sample = base64.b64decode(encoded)
                if label == "data:image/png":
                    start = sample.index(b"IDAT")
                    size = int.from_bytes(sample[start - 4 : start], "big")
                    end = start + 4 + size
                    assert zlib.crc32(sample[start:end]) == int.from_bytes(
                        sample[end : end + 4], "big"
                    )
                elif label == "data:application/pdf":
                    assert sample.startswith(b"%PDF-") and sample.endswith(b"%%EOF\n")
                else:
                    assert sample.startswith(b"RIFF") and sample[8:12] == b"WAVE"
            key = (host, label)
            data = {
                "id": "check",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"ok":true}'},
                    }
                ],
            }
        assert key not in calls
        calls.add(key)
        return httpx.Response(200, request=request, json=data)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = _check(tmp_path, "--remote")
    assert result.exit_code == 0, result.output
    assert calls == {
        ("chat.test", "chat"),
        ("chat.test", "writer"),
        ("media.test", "data:image/png"),
        ("media.test", "data:application/pdf"),
        ("media.test", "data:audio/wav"),
        ("embed.test", "embedding"),
        ("rank.test", "rank"),
        ("rank.test", "topics"),
    }
    assert 1 < peak <= 4
    assert "rerank.knowledge_topic" in result.output
    assert "media-key" not in result.output
    assert [p.name for p in tmp_path.iterdir()] == ["everos.toml"]


def test_remote_failure_is_nonzero_and_does_not_echo_credentials_or_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "everos.toml").write_text("""
[providers.sandbox]
api_key = "private-key"
headers = { X-Tenant = "private-header" }
base_url = "https://host.test/private-path?token=private-query"
[llm]
provider_ref = "sandbox"
[embedding]
api_key = "private-key"
base_url = "https://embed.test"
dim = 2
""")
    calls = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "embed.test":
            return httpx.Response(
                200, request=request, json={"data": [{"index": 0, "embedding": [1.0]}]}
            )
        return httpx.Response(
            401,
            request=request,
            json={"error": {"message": "private-upstream private-key private-header"}},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = CliRunner().invoke(
        app, ["config", "--verbose", "check", "--root", str(tmp_path), "--remote"]
    )
    assert result.exit_code == 1
    assert "failed" in result.output
    assert "llm.episode" in result.output
    assert "embedding" in result.output
    assert "private-" not in result.output
    assert "host.test" not in result.output
    assert calls.count("embed.test") == 1


def test_invalid_inline_url_aborts_before_sending_any_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "everos.toml").write_text("""
[llm]
api_key = "chat-key"
base_url = "https://chat.test"
[rerank.agent_skill]
provider = "vllm"
base_url = "private-invalid-url"
""")
    calls = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        calls.append(request.url.host)
        raise AssertionError("no request expected")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = _check(tmp_path, "--remote")
    assert result.exit_code == 2
    assert "rerank.agent_skill" in result.output
    assert "private-invalid-url" not in result.output
    assert not calls


@pytest.mark.slow
def test_remote_deadline_cancels_stalled_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "everos.toml").write_text('[llm]\napi_key = "dummy"\n')
    pending = 0

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        nonlocal pending
        pending += 1
        try:
            await asyncio.sleep(20)
            raise AssertionError("request outlived the preflight deadline")
        finally:
            pending -= 1

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = _check(tmp_path, "--remote")
    assert result.exit_code == 1
    assert "timeout" in result.output
    assert pending == 0


def test_invalid_environment_fails_without_printing_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVEROS_PROVIDERS", "secret-invalid-json")
    result = _check(tmp_path, "--remote")
    assert result.exit_code == 2
    assert "secret-invalid-json" not in result.output


@pytest.mark.parametrize("section", ["llm", "multimodal"])
def test_blank_model_rejected_before_remote_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str
) -> None:
    config = '[llm]\napi_key = "test"\n'
    if section == "multimodal":
        config += '[multimodal]\napi_key = "media"\n'
    (tmp_path / "everos.toml").write_text(config + 'model = "   "\n')
    calls = []

    async def send(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        calls.append(request.url.host)
        raise AssertionError("no request expected")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = _check(tmp_path, "--remote")
    assert result.exit_code == 2
    assert section in result.output
    assert not calls
