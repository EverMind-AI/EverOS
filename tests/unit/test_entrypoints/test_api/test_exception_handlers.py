"""Unit tests for per-type exception handlers registered via register_handlers().

Tests use a minimal FastAPI app with synthetic routes that raise specific
exceptions. The full handler suite is wired in via ``register_handlers()``.

White-box surfaces: none — assertions are purely on HTTP response shape.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from structlog.testing import capture_logs

from everos.core.errors import (
    AppError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmbeddingInputError,
    EmbeddingServiceError,
    ErrorCode,
    ExternalServiceError,
    ExtractionEmptyError,
    FilterError,
    LLMNotConfiguredError,
    LLMServiceError,
    MultimodalNotEnabledError,
    PathTraversalError,
    PayloadTooLargeError,
    PurgeNonceInvalidError,
    QueueSaturatedError,
    RerankServiceError,
    StorageError,
    UnsupportedModalityError,
    UpstreamErrorDetail,
)
from everos.entrypoints.api.exception_handlers import error_response, register_handlers

# ---------------------------------------------------------------------------
# Fixture: minimal app with one route per exception type
# ---------------------------------------------------------------------------


_LLM_NOT_CONFIGURED_MESSAGE = "LLM api_key is not set. Edit everos.toml section [llm]."


def _make_app() -> FastAPI:
    """Build a minimal FastAPI app with synthetic routes that raise each error."""
    app = FastAPI()
    register_handlers(app)

    @app.get("/raise/not-found")
    async def _not_found() -> None:
        raise DocumentNotFoundError("doc_abc123")

    @app.get("/raise/purge-nonce-invalid")
    async def _purge_nonce_invalid() -> None:
        raise PurgeNonceInvalidError("unknown nonce")

    @app.get("/raise/conflict")
    async def _conflict() -> None:
        raise DuplicateDocumentError("doc_abc123 already exists")

    @app.get("/raise/extraction-empty")
    async def _extraction_empty() -> None:
        raise ExtractionEmptyError("extraction produced no output")

    @app.get("/raise/filter-error")
    async def _filter_error() -> None:
        raise FilterError("unknown field: foo")

    @app.get("/raise/path-traversal")
    async def _path_traversal() -> None:
        raise PathTraversalError("../etc/passwd")

    @app.get("/raise/unsupported-modality")
    async def _unsupported_modality() -> None:
        raise UnsupportedModalityError("video not supported")

    @app.get("/raise/multimodal-not-enabled")
    async def _multimodal_not_enabled() -> None:
        raise MultimodalNotEnabledError("multimodal extra not installed")

    @app.get("/raise/storage")
    async def _storage() -> None:
        raise StorageError("disk full")

    @app.get("/raise/embedding")
    async def _embedding() -> None:
        raise EmbeddingServiceError("embedding provider timeout")

    @app.get("/raise/llm")
    async def _llm() -> None:
        raise LLMServiceError("LLM rate limit exceeded")

    @app.get("/raise/payload-too-large")
    async def _payload_too_large() -> None:
        raise PayloadTooLargeError("payload is 5 MiB, limit is 4 MiB")

    @app.get("/raise/queue-saturated")
    async def _queue_saturated() -> None:
        raise QueueSaturatedError("memorize queue saturated for session s1")

    @app.get("/raise/llm-not-configured")
    async def _llm_not_configured() -> None:
        raise LLMNotConfiguredError(_LLM_NOT_CONFIGURED_MESSAGE)

    @app.get("/raise/runtime")
    async def _runtime() -> None:
        raise RuntimeError("oops")

    @app.post("/raise/request-validation")
    async def _request_validation(body: dict) -> None:
        # Starlette raises RequestValidationError automatically when
        # a JSON body is expected but not provided.
        pass  # pragma: no cover

    return app


@pytest.fixture
async def client() -> AsyncClient:
    """Async test client against the minimal exception-handler app.

    ``raise_app_exceptions=False`` lets ServerErrorMiddleware send the 500
    response before re-raising, so the test sees the JSON body rather than
    the raw exception.  In production an ASGI server (uvicorn) absorbs the
    re-raise for its own logging; the client already received the response.
    """
    app = _make_app()
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_envelope(data: dict, *, path: str) -> None:
    """Assert the canonical envelope shape is present."""
    assert "request_id" in data, "envelope must have request_id"
    assert len(data["request_id"]) == 32, "request_id must be 32 hex chars"
    error = data.get("error", {})
    assert "code" in error
    assert "message" in error
    assert "timestamp" in error
    assert "path" in error
    assert error["path"] == path


# ---------------------------------------------------------------------------
# Status code + error.code tests
# ---------------------------------------------------------------------------


async def test_not_found_returns_404(client: AsyncClient) -> None:
    """DocumentNotFoundError → HTTP 404, code=NOT_FOUND."""
    resp = await client.get("/raise/not-found")
    assert resp.status_code == 404
    data = resp.json()
    assert data["error"]["code"] == "NOT_FOUND"
    _assert_envelope(data, path="/raise/not-found")


async def test_payload_too_large_returns_413(client: AsyncClient) -> None:
    """PayloadTooLargeError → HTTP 413, code=PAYLOAD_TOO_LARGE."""
    resp = await client.get("/raise/payload-too-large")
    assert resp.status_code == 413
    data = resp.json()
    assert data["error"]["code"] == "PAYLOAD_TOO_LARGE"
    _assert_envelope(data, path="/raise/payload-too-large")


async def test_queue_saturated_returns_429(client: AsyncClient) -> None:
    """QueueSaturatedError → HTTP 429, code=QUEUE_SATURATED."""
    resp = await client.get("/raise/queue-saturated")
    assert resp.status_code == 429
    data = resp.json()
    assert data["error"]["code"] == "QUEUE_SATURATED"
    _assert_envelope(data, path="/raise/queue-saturated")


async def test_purge_nonce_invalid_returns_404(client: AsyncClient) -> None:
    resp = await client.get("/raise/purge-nonce-invalid")
    assert resp.status_code == 404
    data = resp.json()
    assert data["error"]["code"] == "PURGE_NONCE_INVALID"
    _assert_envelope(data, path="/raise/purge-nonce-invalid")


async def test_conflict_returns_409(client: AsyncClient) -> None:
    """DuplicateDocumentError → HTTP 409, code=CONFLICT."""
    resp = await client.get("/raise/conflict")
    assert resp.status_code == 409
    data = resp.json()
    assert data["error"]["code"] == "CONFLICT"
    _assert_envelope(data, path="/raise/conflict")


async def test_extraction_empty_returns_422(client: AsyncClient) -> None:
    """ExtractionEmptyError → HTTP 422, code=EXTRACTION_EMPTY."""
    resp = await client.get("/raise/extraction-empty")
    assert resp.status_code == 422
    data = resp.json()
    assert data["error"]["code"] == "EXTRACTION_EMPTY"
    _assert_envelope(data, path="/raise/extraction-empty")


async def test_filter_error_returns_422(client: AsyncClient) -> None:
    """FilterError (subclass of InvalidInputError) → HTTP 422."""
    resp = await client.get("/raise/filter-error")
    assert resp.status_code == 422
    data = resp.json()
    assert data["error"]["code"] == "INVALID_INPUT"
    _assert_envelope(data, path="/raise/filter-error")


async def test_path_traversal_returns_400(client: AsyncClient) -> None:
    """PathTraversalError → HTTP 400, code=BAD_REQUEST."""
    resp = await client.get("/raise/path-traversal")
    assert resp.status_code == 400
    data = resp.json()
    assert data["error"]["code"] == "BAD_REQUEST"
    _assert_envelope(data, path="/raise/path-traversal")


async def test_unsupported_modality_returns_415(client: AsyncClient) -> None:
    """UnsupportedModalityError → HTTP 415, code=UNSUPPORTED_MEDIA_TYPE."""
    resp = await client.get("/raise/unsupported-modality")
    assert resp.status_code == 415
    data = resp.json()
    assert data["error"]["code"] == "UNSUPPORTED_FORMAT"
    _assert_envelope(data, path="/raise/unsupported-modality")


async def test_multimodal_not_enabled_returns_503(client: AsyncClient) -> None:
    """MultimodalNotEnabledError (CapabilityError) → HTTP 503."""
    resp = await client.get("/raise/multimodal-not-enabled")
    assert resp.status_code == 503
    data = resp.json()
    assert data["error"]["code"] == "CAPABILITY_UNAVAILABLE"
    _assert_envelope(data, path="/raise/multimodal-not-enabled")


async def test_storage_error_returns_503(client: AsyncClient) -> None:
    """StorageError → HTTP 503, code=SERVICE_UNAVAILABLE."""
    resp = await client.get("/raise/storage")
    assert resp.status_code == 503
    data = resp.json()
    assert data["error"]["code"] == "EXTERNAL_SERVICE_UNAVAILABLE"
    _assert_envelope(data, path="/raise/storage")


# ---------------------------------------------------------------------------
# MRO dispatch tests
# ---------------------------------------------------------------------------


async def test_embedding_service_error_routes_to_503(client: AsyncClient) -> None:
    """EmbeddingServiceError (InfrastructureError subclass) → 503 via MRO."""
    resp = await client.get("/raise/embedding")
    assert resp.status_code == 503
    data = resp.json()
    assert data["error"]["code"] == "EXTERNAL_SERVICE_UNAVAILABLE"
    _assert_envelope(data, path="/raise/embedding")


async def test_llm_service_error_routes_to_503(client: AsyncClient) -> None:
    """LLMServiceError (InfrastructureError subclass) → 503 via MRO."""
    resp = await client.get("/raise/llm")
    assert resp.status_code == 503
    data = resp.json()
    assert data["error"]["code"] == "EXTERNAL_SERVICE_UNAVAILABLE"
    _assert_envelope(data, path="/raise/llm")


async def test_llm_not_configured_returns_422(client: AsyncClient) -> None:
    """LLMNotConfiguredError (a RuntimeError) → 422, not the 500 catch-all."""
    resp = await client.get("/raise/llm-not-configured")
    assert resp.status_code == 422
    data = resp.json()
    assert data["error"]["code"] == "PROVIDER_NOT_CONFIGURED"
    assert data["error"]["message"] == _LLM_NOT_CONFIGURED_MESSAGE
    _assert_envelope(data, path="/raise/llm-not-configured")


# ---------------------------------------------------------------------------
# Unexpected exception test
# ---------------------------------------------------------------------------


async def test_unexpected_exception_returns_500(client: AsyncClient) -> None:
    """RuntimeError → HTTP 500, INTERNAL_ERROR, generic message (no leak)."""
    resp = await client.get("/raise/runtime")
    assert resp.status_code == 500
    data = resp.json()
    assert data["error"]["code"] == "INTERNAL_ERROR"
    assert data["error"]["message"] == "Internal server error"
    _assert_envelope(data, path="/raise/runtime")


# ---------------------------------------------------------------------------
# RequestValidationError test
# ---------------------------------------------------------------------------


async def test_request_validation_error_returns_422(client: AsyncClient) -> None:
    """RequestValidationError (FastAPI body parse failure) → 422 VALIDATION_ERROR."""
    # POST with invalid JSON triggers RequestValidationError automatically.
    resp = await client.post(
        "/raise/request-validation",
        content=b"not-json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    data = resp.json()
    assert data["error"]["code"] == "INVALID_INPUT"
    _assert_envelope(data, path="/raise/request-validation")


# ---------------------------------------------------------------------------
# Envelope shape tests (request_id, timestamp, path)
# ---------------------------------------------------------------------------


async def test_envelope_has_request_id_32_hex(client: AsyncClient) -> None:
    """request_id in envelope must be exactly 32 lowercase hex characters."""
    resp = await client.get("/raise/not-found")
    data = resp.json()
    rid = data["request_id"]
    assert len(rid) == 32
    assert rid == rid.lower()
    assert all(c in "0123456789abcdef" for c in rid)


async def test_envelope_has_iso_timestamp(client: AsyncClient) -> None:
    """error.timestamp must be a non-empty ISO 8601 string."""
    resp = await client.get("/raise/storage")
    data = resp.json()
    ts = data["error"]["timestamp"]
    assert isinstance(ts, str)
    assert len(ts) > 0
    # ISO 8601 basic sanity: contains 'T' separator
    assert "T" in ts


async def test_envelope_path_matches_request(client: AsyncClient) -> None:
    """error.path must match the actual request path."""
    resp = await client.get("/raise/conflict")
    data = resp.json()
    assert data["error"]["path"] == "/raise/conflict"


async def _response_for(exc: AppError) -> tuple[int, dict]:
    app = FastAPI()
    register_handlers(app)

    @app.get("/failure")
    async def fail() -> None:
        raise exc

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        response = await client.get("/failure")
    return response.status_code, response.json()


@pytest.mark.parametrize("status", [401, 403, 404])
@pytest.mark.parametrize("error_type", [ExternalServiceError, EmbeddingInputError])
async def test_upstream_configuration_failures_override_class_mapping(
    status: int, error_type: type[ExternalServiceError | EmbeddingInputError]
) -> None:
    upstream = UpstreamErrorDetail("embedding", status, "credential *** rejected")
    error = error_type("original message", upstream=upstream)
    with capture_logs() as logs:
        http_status, body = await _response_for(error)
    assert http_status == 500
    assert body["error"]["code"] == "CONFIGURATION_ERROR"
    assert body["error"]["message"] == "original message"
    assert body["error"]["upstream"] == {
        "service": "embedding",
        "status": status,
        "message": "credential *** rejected",
    }
    assert logs == [
        {
            "event": "upstream_configuration_error",
            "log_level": "error",
            "path": "/failure",
            "exception_type": error_type.__name__,
            "service": "embedding",
            "status": status,
            "message": "credential *** rejected",
        }
    ]


@pytest.mark.parametrize(
    "error_type,service,status,http_status,code",
    [
        (EmbeddingInputError, "embedding", status, 422, "INVALID_INPUT")
        for status in (400, 413, 414, 422)
    ]
    + [
        (error_type, service, status, 503, "EXTERNAL_SERVICE_UNAVAILABLE")
        for error_type, service, statuses in (
            (LLMServiceError, "llm", (400, 429, 503, None)),
            (RerankServiceError, "rerank", (400, 429, 503, None)),
            (EmbeddingServiceError, "embedding", (429, 503, None)),
        )
        for status in statuses
    ],
)
async def test_other_upstream_failures_keep_the_class_mapping(
    error_type: type[ExternalServiceError | EmbeddingInputError],
    service: str,
    status: int | None,
    http_status: int,
    code: str,
) -> None:
    exc = error_type(
        "original message",
        upstream=UpstreamErrorDetail(service, status, "safe upstream detail"),
    )
    actual_status, body = await _response_for(exc)
    assert actual_status == http_status
    assert body["error"]["code"] == code
    assert body["error"]["message"] == "original message"
    assert body["error"]["upstream"] == {
        "service": service,
        "status": status,
        "message": "safe upstream detail",
    }


@pytest.mark.parametrize(
    "exc", [AppError("unexpected"), DocumentNotFoundError("missing"), LLMServiceError()]
)
async def test_errors_without_upstream_keep_the_original_envelope(
    exc: AppError,
) -> None:
    _, body = await _response_for(exc)
    assert set(body) == {"request_id", "error"}
    assert set(body["error"]) == {"code", "message", "timestamp", "path"}


def test_error_serialization_preserves_legacy_bytes() -> None:
    import json

    request = Request({"type": "http", "path": "/failure", "headers": []})
    request.state.request_id = "request"
    response = error_response(request, 404, ErrorCode.NOT_FOUND, "missing")
    timestamp = json.loads(response.body)["error"]["timestamp"]
    assert (
        response.body
        == (
            '{"request_id":"request","error":{"code":"NOT_FOUND","message":"missing",'
            f'"timestamp":"{timestamp}","path":"/failure"}}}}'
        ).encode()
    )


def test_error_schema_documents_optional_upstream_and_nullable_status() -> None:
    from everos.entrypoints.api.app import create_app

    schemas = create_app().openapi()["components"]["schemas"]
    detail = schemas["ErrorDetail"]
    assert set(detail["required"]) == {"code", "message", "timestamp", "path"}
    assert detail["properties"]["upstream"]["anyOf"] == [
        {"$ref": "#/components/schemas/UpstreamErrorDetail"},
        {"type": "null"},
    ]
    upstream = schemas["UpstreamErrorDetail"]
    assert set(upstream["required"]) == {"service", "status", "message"}
    assert upstream["properties"]["service"]["enum"] == ["llm", "embedding", "rerank"]
    assert upstream["properties"]["status"]["anyOf"] == [
        {"type": "integer"},
        {"type": "null"},
    ]
