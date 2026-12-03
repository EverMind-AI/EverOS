"""Milvus connection logs redact credentials while the client receives them."""

from __future__ import annotations

from structlog.testing import capture_logs

from everos.config import MilvusSettings
from everos.infra.persistence.milvus import MilvusConnection


async def test_connection_log_does_not_expose_uri_credentials() -> None:
    uri = "https://username:synthetic-password@example.invalid:19530/db?token=synthetic-query"
    calls = []

    class Client:
        def __init__(self, **kwargs: str) -> None:
            calls.append(kwargs)

        def close(self) -> None:
            pass

    connection = MilvusConnection(
        MilvusSettings(uri=uri, token="synthetic-token", db_name="db"),
        client_factory=Client,
    )
    with capture_logs() as logs:
        try:
            assert await connection.client() is await connection.client()
        finally:
            await connection.close()
    assert calls == [{"uri": uri, "token": "synthetic-token", "db_name": "db"}]
    opened = next(log for log in logs if log["event"] == "milvus_connection_opened")
    assert opened["uri"] == "https://example.invalid:19530/db?token=***"
    assert "synthetic-" not in repr(logs)
