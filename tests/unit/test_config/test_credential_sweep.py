"""Credential inventory drives real SDK/HTTP failures and every diagnostic boundary.

The registry is checked independently against Settings' schema. Upstream receipt
and positive observations on each channel prevent an empty capture from passing.
Only external transports/clients are replaced; application redactors are real.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import traceback
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, get_args, get_origin
from urllib.parse import quote, unquote, urlsplit

import httpx
import pytest
from everalgo.llm import LLMMessage
from fastapi import FastAPI
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, SecretStr, create_model
from typer.testing import CliRunner

from everos.component.embedding.openai_provider import OpenAIEmbeddingProvider
from everos.component.llm import OpenAIProvider
from everos.component.llm.factory import (
    llm_client_config,
    resolve_llm_task,
    resolve_multimodal_config,
)
from everos.component.rerank.dashscope_provider import DashScopeRerankProvider
from everos.component.rerank.deepinfra_provider import DeepInfraRerankProvider
from everos.component.rerank.vllm_provider import VllmRerankProvider
from everos.config import LLMTask, Settings
from everos.core.observability.logging import configure_logging, get_logger
from everos.core.observability.tracing import (
    force_flush,
    init_tracing,
    memory_span,
    shutdown_tracing,
)
from everos.entrypoints.api.exception_handlers import register_handlers
from everos.entrypoints.cli.main import app as cli_app

PREFIX = "CRED_SWEEP__"
# Stand-in key for dict-keyed sections such as [providers.<name>].
NAMED = "sweep"
LLM_SECTIONS = ("llm", *(f"llm.{t.value}" for t in LLMTask), "decider")


RERANK_SECTIONS = (
    "rerank",
    "rerank.episode",
    "rerank.agent_case",
    "rerank.agent_skill",
    "rerank.knowledge_topic",
)

MEDIA_SECTIONS = (
    "multimodal",
    "multimodal.vision",
    "multimodal.audio",
    "multimodal.vision.add_image",
    "multimodal.vision.add_pdf",
    "multimodal.vision.knowledge_image",
    "multimodal.vision.knowledge_pdf",
    "multimodal.audio.add",
    "multimodal.audio.knowledge",
)


def credential(path: str) -> str:
    return PREFIX + path.replace(".", "_") + "/+%:=end"


def b64(value: str) -> str:
    return base64.b64encode(value.encode()).decode()


def variants(value: str) -> set[str]:
    return {value, quote(value, safe=""), b64(value), quote(b64(value), safe="")}


@dataclass(frozen=True)
class Location:
    path: str
    kind: str

    def value(self) -> Any:
        secret = credential(self.path)
        if self.kind == "url":
            return (
                f"https://{quote(secret + '-user', safe='')}:"
                f"{quote(secret + '-pass', safe='')}@upstream.invalid"
                + (":3128" if self.path == "multimodal.uri_proxy" else "/v1")
            )
        if self.kind == "headers":
            return {"X-Routing": secret}
        if self.kind == "extra":
            return {
                "extra_headers": {"X-Routing": credential(self.path + ".header")},
                "extra_query": {"access_token": credential(self.path + ".query")},
                "extra_body": {
                    "options": [{"clientSecret": credential(self.path + ".body")}]
                },
            }
        return secret


REGISTRY = tuple(
    [
        Location(f"{s}.api_key", "secret")
        for s in (*LLM_SECTIONS, "embedding", *RERANK_SECTIONS, *MEDIA_SECTIONS)
    ]
    + [
        Location(f"{s}.base_url", "url")
        for s in (*LLM_SECTIONS, "embedding", *RERANK_SECTIONS, *MEDIA_SECTIONS)
    ]
    + [Location(f"{s}.extra", "extra") for s in (*LLM_SECTIONS, *MEDIA_SECTIONS)]
    + [
        Location("multimodal.uri_proxy", "url"),
        Location("milvus.token", "secret"),
        Location("milvus.uri", "url"),
        Location("observability.headers", "headers"),
        Location("observability.endpoint", "url"),
        Location("observability.langfuse_public_key", "secret"),
        Location("observability.langfuse_secret_key", "secret"),
        Location("observability.langfuse_host", "url"),
        Location(f"providers.{NAMED}.api_key", "secret"),
        Location(f"providers.{NAMED}.headers", "headers"),
        Location(f"providers.{NAMED}.base_url", "url"),
        Location(f"providers.{NAMED}_ep.endpoints.{NAMED}.base_url", "url"),
    ]
)


def put(data: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        data = data.setdefault(part, {})
    data[parts[-1]] = value


def configured_data() -> dict:
    data: dict = {}
    for location in REGISTRY:
        put(data, location.path, location.value())
    return data


def annotation_types(annotation: Any) -> set[Any]:
    return {annotation} | {
        t for arg in get_args(annotation) for t in annotation_types(arg)
    }


def required_locations(model: type[BaseModel], prefix: str = "") -> set[str]:
    """Schema inventory is independent of both the registry and the redactor."""
    found = set()
    for name, field in model.model_fields.items():
        path = f"{prefix}.{name}" if prefix else name
        types = annotation_types(field.annotation)
        child = f"{path}.{NAMED}" if get_origin(field.annotation) is dict else path
        for subtype in types:
            if isinstance(subtype, type) and issubclass(subtype, BaseModel):
                found |= required_locations(subtype, child)
        segments = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower().split("_")
        looks_secret = bool(
            set(segments)
            & {
                "key",
                "apikey",
                "token",
                "secret",
                "password",
                "passwd",
                "pwd",
                "auth",
                "authorization",
                "credential",
                "credentials",
                "signature",
                "sig",
                "cookie",
                "session",
                "bearer",
                "private",
            }
        ) or any(
            s in name.lower()
            for s in (
                "secret",
                "password",
                "credential",
                "apikey",
                "authorization",
                "cookie",
            )
        )
        if (
            SecretStr in types
            or (str in types and looks_secret)
            or "headers" in name.lower()
            or "extra" in name.lower()
        ):
            found.add(path)
    return found


def check_inventory(model: type[BaseModel], registry: tuple[Location, ...]) -> None:
    paths = [location.path for location in registry]
    assert len(paths) == len(set(paths)), "duplicate registry location"
    missing = required_locations(model) - set(paths)
    assert not missing, f"uncovered Settings credential locations: {sorted(missing)}"


def assert_clean(text: str, received: list[str] = ()) -> None:
    for value in received:
        for encoded in variants(value):
            assert encoded not in text, value
    assert PREFIX not in text, text
    # The shared prefix also detects a truncated base64 credential.
    assert b64(PREFIX).rstrip("=") not in text, text
    for location in REGISTRY:
        for value in leaves(location.value()):
            if PREFIX in value:
                for encoded in variants(value):
                    assert encoded not in text, location.path


def leaves(value: Any) -> Iterator[str]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from leaves(item)
    elif isinstance(value, str):
        yield value


def test_registry_covers_settings_and_rejects_new_or_missing_locations() -> None:
    check_inventory(Settings, REGISTRY)
    with pytest.raises(AssertionError, match=r"llm\.api_key"):
        check_inventory(Settings, REGISTRY[1:])
    expanded = create_model(
        "ExpandedSettings", __base__=Settings, new_password=(str, "")
    )
    with pytest.raises(AssertionError, match="new_password"):
        check_inventory(expanded, REGISTRY)


@pytest.fixture
def channels(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> Iterator[InMemorySpanExporter]:
    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)
    exporter = InMemorySpanExporter()
    settings = Settings().observability.model_copy(update={"enabled": True})
    assert init_tracing(settings, span_processor=SimpleSpanProcessor(exporter))
    try:
        yield exporter
    finally:
        shutdown_tracing()


class Reply(BaseModel):
    answer: int


PROVIDERS = (
    *((s, OpenAIProvider) for s in (*LLM_SECTIONS, "multimodal")),
    ("embedding", OpenAIEmbeddingProvider),
    ("rerank", DeepInfraRerankProvider),
    ("rerank", VllmRerankProvider),
    ("rerank", DashScopeRerankProvider),
    (f"providers.{NAMED}", OpenAIProvider),
)


def provider_options(section: str, url_auth: bool) -> dict:
    data: dict = {}
    for location in REGISTRY:
        if location.path.rsplit(".", 1)[0] == section:
            put(data, location.path, location.value())
    named = section.startswith("providers.")
    if named:
        data["llm"] = {"provider_ref": NAMED, "model": "gte-rerank-v2"}
    else:
        put(data, section + ".model", "gte-rerank-v2")
    if not url_auth:
        put(data, section + ".base_url", "https://upstream.invalid/v1")
    settings = Settings(**data)
    if named:
        return asdict(llm_client_config(resolve_llm_task(settings, LLMTask.EPISODE)))
    if section == "multimodal":
        return asdict(resolve_multimodal_config(settings))
    if section in LLM_SECTIONS:
        task = LLMTask(section.split(".")[1]) if "." in section else LLMTask.DECIDER
        return asdict(llm_client_config(resolve_llm_task(settings, task)))
    cfg = getattr(settings, section)
    return {
        "model": cfg.model,
        "api_key": cfg.api_key.get_secret_value(),
        "base_url": cfg.base_url,
    }


@pytest.mark.parametrize(
    "section,provider_type", PROVIDERS, ids=[f"{s}-{p.__name__}" for s, p in PROVIDERS]
)
@pytest.mark.parametrize("url_auth", [False, True], ids=["bearer", "url-basic"])
@pytest.mark.parametrize("status", [401, 422, 429, 500, 200])
async def test_provider_sweep(
    section: str,
    provider_type: type,
    url_auth: bool,
    status: int,
    channels: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)
    options = provider_options(section, url_auth)
    options["max_retries"] = 1
    if provider_type is OpenAIProvider:
        options.update(invalid_reply_retries=0, truncated_reply_retries=0)
    original_options = deepcopy(options)
    header = credential(section + ".client-header")
    calls: list[httpx.Request] = []
    echoes: list[str] = []
    received: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        values = list(request.headers.values()) + list(request.url.params.values())
        values += list(leaves(json.loads(request.content)))
        values += [request.url.username, request.url.password]
        # Echo credential-bearing leaves, including the SDK's actual Basic token.
        secrets = [v for v in values if PREFIX in v or b64(PREFIX).rstrip("=") in v]
        auth = request.headers.get("Authorization", "")
        if auth:
            secrets.extend([auth, auth.split(" ", 1)[-1]])
        received.extend(secrets)
        echoed = " ".join(v for secret in secrets for v in sorted(variants(secret)))
        echoes.append(echoed)
        headers = {"x-request-id": "sweep-request-id", "retry-after-ms": "1"}
        if status != 200:
            return httpx.Response(
                status, headers=headers, json={"error": {"message": echoed}}
            )
        if provider_type is OpenAIProvider:
            body = {
                "id": "sweep-reply",
                "model": "model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"answer": echoed}),
                        },
                    }
                ],
            }
        else:
            body = {"error": echoed}
        return httpx.Response(200, headers=headers, json=body)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), headers={"X-Route": header}
    ) as upstream:
        provider = provider_type(**options, http_client=upstream)
        with (
            pytest.raises(Exception) as caught,
            memory_span("credential-sweep", observation_type="span"),
        ):
            if provider_type is OpenAIProvider:
                await provider.achat(
                    [LLMMessage(role="user", content="hello")], response_format=Reply
                )
            elif provider_type is OpenAIEmbeddingProvider:
                await provider.embed("hello")
            else:
                await provider.rerank("query", ["document"])

    # Check receipt outside SDK callbacks: SDK retries may swallow callback assertions.
    assert options == original_options, "provider mutated its input configuration"
    assert len(calls) == (2 if status in (429, 500) else 1)
    assert echoes and all(PREFIX in echo for echo in echoes)
    for request in calls:
        assert request.headers["X-Route"] == header
        if url_auth:
            parts = urlsplit(original_options["base_url"])
            assert request.url.username == unquote(parts.username)
            assert request.url.password == unquote(parts.password)
            assert request.headers["Authorization"] == "Basic " + b64(
                f"{unquote(parts.username)}:{unquote(parts.password)}"
            )
        else:
            assert request.headers["Authorization"] == "Bearer " + credential(
                section + ".api_key"
            )
        if original_options.get("extra"):
            extra = original_options["extra"]
            assert request.headers["X-Routing"] == extra["extra_headers"]["X-Routing"]
            assert (
                request.url.params["access_token"]
                == extra["extra_query"]["access_token"]
            )
            assert (
                json.loads(request.content)["options"] == extra["extra_body"]["options"]
            )

    error = caught.value
    rendered = str(error) + repr(error) + "".join(traceback.format_exception(error))
    assert rendered and type(error).__name__ in rendered
    assert_clean(rendered, received)
    if status != 200 and provider_type in (OpenAIProvider, OpenAIEmbeddingProvider):
        assert f"status_code={status}" in str(error)
        assert "request_id=sweep-request-id" in str(error)
        assert {
            401: "AuthenticationError",
            422: "UnprocessableEntityError",
            429: "RateLimitError",
            500: "InternalServerError",
        }[status] in str(error)

    api = FastAPI()
    register_handlers(api)

    @api.get("/failure")
    async def fail() -> None:
        raise error

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api, raise_app_exceptions=False),
        base_url="https://api.invalid",
    ) as client:
        response = await client.get("/failure")
    assert response.status_code >= 400
    assert response.json()["error"]["message"]
    assert_clean(response.text, received)
    force_flush()
    spans = channels.get_finished_spans()
    events = [
        event for span in spans for event in span.events if event.name == "exception"
    ]
    assert events, "no exception span was exported"
    assert_clean("".join(span.to_json() for span in spans), received)
    get_logger("everos.sweep").warning(
        "provider_sweep_error",
        error=str(error),
        exc_info=(type(error), error, error.__traceback__),
    )
    assert caplog.records, "caplog did not observe the failure"
    assert_clean(caplog.text, received)
    stdout = capsys.readouterr().out
    assert "provider_sweep_error" in stdout
    assert_clean(stdout, received)
    if status == 429 and provider_type in (OpenAIProvider, OpenAIEmbeddingProvider):
        assert "Retrying request" in stdout
        assert "Retrying request" in caplog.text
    assert_clean(repr(provider))


def toml_value(value: Any) -> str:
    if isinstance(value, dict):
        return (
            "{ "
            + ", ".join(f"{json.dumps(k)} = {toml_value(v)}" for k, v in value.items())
            + " }"
        )
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    return json.dumps(value)


def toml_config(data: dict) -> str:
    return "\n".join(f"{name} = {toml_value(value)}" for name, value in data.items())


def test_inventory_display_channels(tmp_path: Path) -> None:
    from everos.infra.persistence import MemoryRoot
    from everos.infra.persistence.archive import export_archive

    data = configured_data()
    original = deepcopy(data)
    settings = Settings(**data)
    assert_clean(repr(settings))
    for task in LLMTask:
        cfg = llm_client_config(resolve_llm_task(settings, task))
        assert_clean(repr(cfg))
    assert_clean(repr(resolve_multimodal_config(settings)))
    root = tmp_path / "root"
    root.mkdir()
    (root / "everos.toml").write_text(toml_config(data), encoding="utf-8")
    cli = CliRunner().invoke(cli_app, ["config", "show", "--root", str(root)])
    assert cli.exit_code == 0, cli.output
    assert "[llm tasks]" in cli.output
    assert "foreign_keys = True" in cli.output
    assert "max_tokens=" in cli.output
    assert_clean(cli.output)
    exported = export_archive(
        MemoryRoot(root), tmp_path / "snapshot.tar.gz", everos_version="test"
    )
    assert exported.warnings, "archive credential warnings were not observed"
    warnings = "\n".join(exported.warnings)
    assert "llm.api_key" in warnings
    assert_clean(warnings)
    assert data == original


@pytest.mark.parametrize("location", REGISTRY, ids=[v.path for v in REGISTRY])
def test_archive_inventory_paths(location: Location, tmp_path: Path) -> None:
    from everos.infra.persistence import MemoryRoot
    from everos.infra.persistence.archive import export_archive

    data: dict = {}
    put(data, location.path, location.value())
    root = tmp_path / "root"
    root.mkdir()
    content = toml_config(data)
    (root / "everos.toml").write_text(content, encoding="utf-8")
    result = export_archive(
        MemoryRoot(root), tmp_path / "archive.tar.gz", everos_version="test"
    )
    warnings = "\n".join(result.warnings)
    assert location.path in warnings
    assert_clean(warnings)
    assert (root / "everos.toml").read_text(encoding="utf-8") == content


async def test_milvus_inventory_receipt_and_logs(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    from everos.infra.persistence.milvus import MilvusConnection

    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)
    settings = Settings(**configured_data()).milvus
    before = settings.model_dump()
    received: list[dict] = []

    class Client:
        def __init__(self, **kwargs: Any) -> None:
            received.append(kwargs)

        def close(self) -> None:
            pass

    connection = MilvusConnection(settings, client_factory=Client)
    try:
        await connection.client()
    finally:
        await connection.close()
    assert received == [
        {"uri": before["uri"], "token": credential("milvus.token"), "db_name": ""}
    ]
    assert settings.model_dump() == before
    assert "milvus_connection_opened" in caplog.text
    assert_clean(caplog.text)
    stdout = capsys.readouterr().out
    assert "milvus_connection_opened" in stdout
    assert_clean(stdout)
    assert_clean(repr(connection) + repr(settings))


@pytest.mark.parametrize("status", [401, 422, 429, 500, 200])
@pytest.mark.parametrize("url_auth", [False, True])
async def test_langfuse_inventory_receipt_and_failure_logs(
    status: int,
    url_auth: bool,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from everos.core.observability.tracing import (
        emit_recall_scores,
        init_score_sink,
        shutdown_score_sink,
    )

    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)
    data = configured_data()
    data["observability"]["enabled"] = True
    if not url_auth:
        data["observability"]["langfuse_host"] = "https://upstream.invalid"
    settings = Settings(**data).observability
    before = settings.model_dump()
    calls: list[httpx.Request] = []
    echoed: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        auth = request.headers["Authorization"]
        echoed.extend(variants(auth))
        echoed.extend(variants(request.url.password))
        return httpx.Response(status, text="malformed: " + " ".join(echoed))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        try:
            assert await init_score_sink(settings, http_client=client)
            emit_recall_scores(
                trace_id="trace",
                observation_id="obs",
                top_score=1.0,
                hit=None,
                method="sweep",
            )
        finally:
            await shutdown_score_sink()
    assert len(calls) == 1
    assert settings.model_dump() == before
    parts = urlsplit(before["langfuse_host"])
    if url_auth:
        pair = f"{unquote(parts.username)}:{unquote(parts.password)}"
        assert calls[0].url.password == unquote(parts.password)
    else:
        pair = (
            credential("observability.langfuse_public_key")
            + ":"
            + credential("observability.langfuse_secret_key")
        )
    assert calls[0].headers["Authorization"] == "Basic " + b64(pair)
    assert str(calls[0].url) == str(
        httpx.URL(before["langfuse_host"].rstrip("/") + "/api/public/scores")
    )
    assert echoed
    assert "recall_score_sink_started" in caplog.text
    if status != 200:
        assert "recall_score_send_failed" in caplog.text
        assert "HTTPStatusError" in caplog.text
        assert str(status) in caplog.text
    else:
        # The score API has no response-body contract; a 200 is acknowledged.
        assert "recall_score_send_failed" not in caplog.text
    assert_clean(caplog.text)
    stdout = capsys.readouterr().out
    assert "recall_score_sink_started" in stdout
    assert_clean(stdout)


@pytest.mark.parametrize("status", [401, 422, 429, 500, 200])
def test_otlp_inventory_receipt_and_logs(
    status: int, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    import requests
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from requests.adapters import BaseAdapter

    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)
    settings = Settings(**configured_data()).observability
    settings.enabled = True
    before = settings.model_dump()
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        values = [request.headers["X-Routing"], request.headers["Authorization"]]
        echo = " ".join(v for value in values for v in variants(value))
        return httpx.Response(status, text="malformed: " + echo)

    class Adapter(BaseAdapter):
        def send(
            self, request: requests.PreparedRequest, **kwargs: Any
        ) -> requests.Response:
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                response = client.post(
                    request.url, headers=dict(request.headers), content=request.body
                )
            result = requests.Response()
            result.status_code = response.status_code
            result.reason = response.reason_phrase
            result._content = response.content
            result.request = request
            return result

        def close(self) -> None:
            pass

    session = requests.Session()
    session.trust_env = False
    session.mount("https://", Adapter())
    exporter = OTLPSpanExporter(
        endpoint=settings.endpoint,
        headers=settings.headers,
        session=session,
        timeout=0.01,
    )
    try:
        assert init_tracing(settings, span_processor=SimpleSpanProcessor(exporter))
        with memory_span("otlp-inventory", observation_type="span"):
            pass
        force_flush()
    finally:
        shutdown_tracing()
    assert len(calls) == 1
    assert calls[0].headers["X-Routing"] == credential("observability.headers")
    assert settings.model_dump() == before
    parts = urlsplit(before["endpoint"])
    assert calls[0].url.password == unquote(parts.password)
    assert calls[0].headers["Authorization"] == "Basic " + b64(
        f"{unquote(parts.username)}:{unquote(parts.password)}"
    )
    assert calls[0].content, "no actual span was serialized"
    assert "tracing_initialized" in caplog.text
    if status != 200:
        assert "Failed to export span batch" in caplog.text
    assert_clean(caplog.text)
    stdout = capsys.readouterr().out
    assert "tracing_initialized" in stdout
    assert_clean(stdout)
