"""``RecallScoreSink`` — non-blocking recall-score push.

The sink is the piece that guarantees the Langfuse scores REST call never
touches the search request path: ``enqueue`` is O(1) and never blocks / raises
(drops + counts when full); a background worker drains and sends. The network
``sender`` is injected so these tests assert the queue/worker contract offline.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable

import httpx
import pytest
from pydantic import SecretStr
from structlog.testing import capture_logs

from everos.config.settings import ObservabilitySettings
from everos.core.observability.tracing.scores import (
    SCORE_HIT,
    SCORE_TOP_CALIBRATED,
    SCORE_TOP_RAW,
    RecallScoreSink,
    ScoreRecord,
    emit_recall_scores,
    init_score_sink,
    shutdown_score_sink,
)

_ENABLED = ObservabilitySettings(
    enabled=True,
    emit_recall_scores=True,
    langfuse_public_key="pk",
    langfuse_secret_key=SecretStr("sk"),
    langfuse_host="https://us.cloud.langfuse.com",
)


@pytest.mark.parametrize("userinfo", [True, False])
async def test_score_http_failure_logs_status_and_redacted_endpoint(
    userinfo: bool,
) -> None:
    authority = "username:synthetic-password@" if userinfo else ""
    host = f"https://{authority}example.invalid?token=synthetic-query"
    settings = ObservabilitySettings(
        enabled=True,
        langfuse_host=host,
        langfuse_public_key="public-key",
        langfuse_secret_key=SecretStr("synthetic-secret-key"),
    )
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.password == ("synthetic-password" if userinfo else "")
        assert "synthetic-query" in str(request.url)
        # HTTPX uses URL userinfo for Basic auth when present, as before.
        credentials = (
            b"username:synthetic-password"
            if userinfo
            else b"public-key:synthetic-secret-key"
        )
        auth = base64.b64encode(credentials).decode()
        assert request.headers["Authorization"] == f"Basic {auth}"
        return httpx.Response(401, text="synthetic-secret-key")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with capture_logs() as logs:
            try:
                assert await init_score_sink(settings, http_client=client)
                emit_recall_scores(
                    trace_id="tid",
                    observation_id="oid",
                    top_score=1.0,
                    hit=None,
                    method="test",
                )
            finally:
                await shutdown_score_sink()
        assert not client.is_closed
    assert len(requests) == 1
    assert "synthetic-" not in repr(logs)
    started = next(log for log in logs if log["event"] == "recall_score_sink_started")
    failed = next(log for log in logs if log["event"] == "recall_score_send_failed")
    assert failed["status"] == 401
    assert failed["error"] == "HTTPStatusError"
    assert "example.invalid" in failed["endpoint"]
    assert "example.invalid" in started["endpoint"]
    assert not failed.get("exc_info")


def _capture(into: list[dict]) -> Callable[[dict], Awaitable[None]]:
    async def sender(payload: dict) -> None:
        into.append(payload)

    return sender


def _emit_one() -> None:
    emit_recall_scores(
        trace_id="tid", observation_id="oid", top_score=1.0, hit=None, method="m"
    )


async def test_init_score_sink_tears_down_previous() -> None:
    """Re-init without an intervening shutdown must not leak the previous
    sink: the old sink is stopped -- its queue drained -- before the new one
    takes over."""
    first: list[dict] = []
    second: list[dict] = []
    try:
        assert await init_score_sink(_ENABLED, sender=_capture(first)) is True
        _emit_one()

        assert await init_score_sink(_ENABLED, sender=_capture(second)) is True
        assert len(first) == 1
        _emit_one()
    finally:
        await shutdown_score_sink()
    assert len(first) == 1
    assert len(second) == 1


async def test_worker_sends_payload_in_langfuse_shape() -> None:
    sent: list[dict] = []
    done = asyncio.Event()

    async def sender(payload: dict) -> None:
        sent.append(payload)
        done.set()

    sink = RecallScoreSink(sender=sender, max_queue=10)
    sink.start()
    sink.enqueue(
        ScoreRecord(
            trace_id="tid",
            observation_id="oid",
            name="recall_top_score",
            value=0.8,
            comment="method=hybrid",
        )
    )
    await asyncio.wait_for(done.wait(), timeout=1.0)
    await sink.stop()

    assert sent[0] == {
        "traceId": "tid",
        "observationId": "oid",
        "name": "recall_top_score",
        "value": 0.8,
        "dataType": "NUMERIC",
        "comment": "method=hybrid",
    }


async def test_worker_forwards_score_metadata() -> None:
    """``metadata`` is a structured field Langfuse persists, so a dashboard can
    split by method without parsing the free-text comment."""
    sent: list[dict] = []
    done = asyncio.Event()

    async def sender(payload: dict) -> None:
        sent.append(payload)
        done.set()

    sink = RecallScoreSink(sender=sender, max_queue=10)
    sink.start()
    sink.enqueue(
        ScoreRecord("tid", "oid", "n", 0.5, "method=keyword", {"method": "keyword"})
    )
    await asyncio.wait_for(done.wait(), timeout=1.0)
    await sink.stop()

    assert sent[0]["metadata"] == {"method": "keyword"}


async def _emitted(**kwargs: object) -> list[dict]:
    """Install a capturing sink, run ``emit_recall_scores``, return the payloads."""
    sent: list[dict] = []
    await init_score_sink(_ENABLED, sender=_capture(sent))
    try:
        emit_recall_scores(**kwargs)  # type: ignore[arg-type]
    finally:
        await shutdown_score_sink()  # drains before returning
    return sent


async def test_calibrated_method_reports_top_score_and_hit() -> None:
    sent = await _emitted(
        trace_id="tid",
        observation_id="oid",
        top_score=0.72,
        hit=True,
        method="hybrid",
    )

    assert [s["name"] for s in sent] == [SCORE_TOP_CALIBRATED, SCORE_HIT]
    assert [s["value"] for s in sent] == [0.72, 1.0]
    assert all(s["metadata"] == {"method": "hybrid", "calibrated": True} for s in sent)


async def test_uncalibrated_method_reports_raw_name_and_no_hit() -> None:
    """An unbounded BM25 top score must not land under the same score name as a
    calibrated probability — a chart on that name would average both scales."""
    sent = await _emitted(
        trace_id="tid",
        observation_id="oid",
        top_score=8.4,
        hit=None,
        method="keyword",
    )

    assert [s["name"] for s in sent] == [SCORE_TOP_RAW]
    assert sent[0]["value"] == 8.4
    assert sent[0]["metadata"] == {"method": "keyword", "calibrated": False}


async def test_emit_is_a_noop_without_a_sink() -> None:
    await shutdown_score_sink()
    _emit_one()


async def test_disabled_scores_install_no_sink() -> None:
    sent: list[dict] = []
    disabled = ObservabilitySettings(enabled=True, emit_recall_scores=False)

    assert await init_score_sink(disabled, sender=_capture(sent)) is False
    _emit_one()
    await shutdown_score_sink()

    assert sent == []


async def test_enqueue_never_blocks_or_raises_when_full() -> None:
    async def slow(_: dict) -> None:
        await asyncio.sleep(10)

    sink = RecallScoreSink(sender=slow, max_queue=1)
    # No worker started → queue fills. enqueue must stay non-blocking.
    sink.enqueue(ScoreRecord("t", "o", "n", 1.0, None))  # fills the single slot
    sink.enqueue(ScoreRecord("t", "o", "n", 1.0, None))  # dropped, no raise
    assert sink.dropped == 1


async def test_sender_failure_does_not_crash_worker() -> None:
    calls: list[dict] = []
    second = asyncio.Event()

    async def flaky(payload: dict) -> None:
        calls.append(payload)
        if len(calls) == 1:
            raise RuntimeError("boom")
        second.set()

    sink = RecallScoreSink(sender=flaky, max_queue=10)
    sink.start()
    sink.enqueue(ScoreRecord("t", "o", "n1", 1.0, None))  # sender raises
    sink.enqueue(ScoreRecord("t", "o", "n2", 2.0, None))  # worker must survive
    await asyncio.wait_for(second.wait(), timeout=1.0)
    await sink.stop()
    assert len(calls) == 2  # first failed but worker kept going


async def test_stop_drains_pending() -> None:
    sent: list[dict] = []

    async def sender(payload: dict) -> None:
        sent.append(payload)

    sink = RecallScoreSink(sender=sender, max_queue=10)
    sink.start()
    for i in range(3):
        sink.enqueue(ScoreRecord("t", "o", f"n{i}", float(i), None))
    await sink.stop()  # should drain the queue before returning
    assert len(sent) == 3
