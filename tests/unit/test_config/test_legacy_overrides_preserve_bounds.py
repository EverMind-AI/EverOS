"""Legacy search overrides obey their declared ``DeciderSettings`` bounds."""

from __future__ import annotations

import pytest
import structlog.testing

from everos.config.search_runtime import SearchConfigSource
from everos.config.settings import load_settings


@pytest.mark.parametrize(
    (
        "legacy_env",
        "invalid_raw",
        "configured_env",
        "configured_raw",
        "field",
        "expected",
    ),
    [
        (
            "EVEROS_LLMMR_MAX_ROUNDS",
            "0",
            "EVEROS_DECIDER__MAX_ROUNDS",
            "4",
            "max_rounds",
            4,
        ),
        (
            "EVEROS_LLMMR_SEED_TOPK",
            "0",
            "EVEROS_DECIDER__SEED_TOPK",
            "31",
            "seed_topk",
            31,
        ),
        (
            "EVEROS_LLMMR_SUBQ_TOPK",
            "0",
            "EVEROS_DECIDER__SUBQ_TOPK",
            "13",
            "subq_topk",
            13,
        ),
        (
            "EVEROS_LLMMR_MAX_SUBQUERIES",
            "0",
            "EVEROS_DECIDER__MAX_SUBQUERIES",
            "2",
            "max_subqueries",
            2,
        ),
        (
            "EVEROS_LLMMR_RRF_K",
            "0",
            "EVEROS_DECIDER__RRF_K",
            "77",
            "rrf_k",
            77,
        ),
        (
            "EVEROS_LLMMR_PATIENCE",
            "-1",
            "EVEROS_DECIDER__NO_NEW_CORE_PATIENCE",
            "2",
            "no_new_core_patience",
            2,
        ),
        (
            "EVEROS_LLMMR_GUARANTEE",
            "-1",
            "EVEROS_DECIDER__PER_SUBQUERY_GUARANTEE",
            "1",
            "per_subquery_guarantee",
            1,
        ),
        (
            "EVEROS_LLMMR_DECIDER_RETRIES",
            "-1",
            "EVEROS_DECIDER__RETRIES",
            "1",
            "retries",
            1,
        ),
        (
            "EVEROS_LLMMR_DECIDER_BACKOFF_S",
            "-0.25",
            "EVEROS_DECIDER__RETRY_BACKOFF_SECONDS",
            "0.25",
            "retry_backoff_seconds",
            0.25,
        ),
        (
            "EVEROS_LLMMR_DECIDER_FALLBACK_CORE",
            "-1",
            "EVEROS_DECIDER__FALLBACK_CORE",
            "2",
            "fallback_core",
            2,
        ),
    ],
)
def test_out_of_range_legacy_override_keeps_configured_setting(
    monkeypatch: pytest.MonkeyPatch,
    legacy_env: str,
    invalid_raw: str,
    configured_env: str,
    configured_raw: str,
    field: str,
    expected: int | float,
) -> None:
    monkeypatch.setenv(configured_env, configured_raw)
    monkeypatch.setenv(legacy_env, invalid_raw)
    load_settings.cache_clear()

    with structlog.testing.capture_logs() as logs:
        tuning = SearchConfigSource().tuning()

    assert getattr(tuning, field) == expected
    (warning,) = [
        record
        for record in logs
        if record["event"] == "llm_multiround_bad_env_override"
    ]
    assert warning["log_level"] == "warning"
    assert warning["env"] == legacy_env
    assert warning["value"] == invalid_raw


def test_valid_legacy_override_survives_sibling_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_DECIDER__MAX_ROUNDS", "4")
    monkeypatch.setenv("EVEROS_DECIDER__RRF_K", "70")
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "0")
    monkeypatch.setenv("EVEROS_LLMMR_RRF_K", "42")
    load_settings.cache_clear()

    with structlog.testing.capture_logs() as logs:
        tuning = SearchConfigSource().tuning()

    assert tuning.max_rounds == 4
    assert tuning.rrf_k == 42
    warnings = [
        record
        for record in logs
        if record["event"] == "llm_multiround_bad_env_override"
    ]
    assert [record["env"] for record in warnings] == ["EVEROS_LLMMR_MAX_ROUNDS"]
