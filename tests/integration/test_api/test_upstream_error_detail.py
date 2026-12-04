"""A real provider's upstream 401 reaches the API as CONFIGURATION_ERROR.

The knowledge route, knowledge service and OpenAI-compatible embedding
provider are real; only the upstream HTTP server is a fake transport. The
router is mounted standalone, as in ``test_knowledge_gates.py``: the failure
happens at the first embedding call, before any storage is touched.
"""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import FastAPI
from structlog.testing import capture_logs

from everos.component.embedding.openai_provider import OpenAIEmbeddingProvider
from everos.component.rerank.vllm_provider import VllmRerankProvider
from everos.entrypoints.api.exception_handlers import register_handlers
from everos.entrypoints.api.routes import knowledge as knowledge_routes
from tests.fakes import make_application, make_knowledge_service

_KEY = "synthetic-api-upstream-credential"


async def test_knowledge_search_reports_upstream_configuration_error(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            401, json={"error": {"message": f"invalid key {request.headers['X-Key']}"}}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), headers={"X-Key": _KEY}
    ) as upstream:
        options = dict(
            model="test-model",
            api_key=_KEY,
            base_url="https://upstream.invalid/v1",
            max_retries=0,
            http_client=upstream,
        )
        app = FastAPI()
        register_handlers(app)
        app.include_router(knowledge_routes.router, prefix="/api/v2")
        app.state.application = make_application(
            root=tmp_path,
            knowledge=make_knowledge_service(
                root=tmp_path,
                embedding=OpenAIEmbeddingProvider(**options),
                reranker=VllmRerankProvider(**options),
            ),
        )
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as api:
            with capture_logs() as logs:
                response = await api.post(
                    "/api/v2/knowledge/search",
                    json={"query": "hello", "method": "vector"},
                )

    assert len(requests) == 1
    assert requests[0].url.path == "/v1/embeddings"
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "CONFIGURATION_ERROR"
    assert error["path"] == "/api/v2/knowledge/search"
    assert error["message"].startswith("embedding request rejected (401):")
    assert error["upstream"]["service"] == "embedding"
    assert error["upstream"]["status"] == 401
    assert "invalid key ***" in error["upstream"]["message"]
    assert _KEY not in response.text + repr(logs)
    assert any(
        log["event"] == "upstream_configuration_error" and log["log_level"] == "error"
        for log in logs
    )
