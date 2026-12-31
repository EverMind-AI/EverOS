"""Dynamic legacy overrides remain distinct from cached base settings."""

from __future__ import annotations

import pytest

from everos.config.search_runtime import SearchConfigSource
from everos.config.settings import load_settings


def test_same_source_rereads_legacy_override_and_preserves_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_DECIDER__MAX_ROUNDS", "4")
    load_settings.cache_clear()
    source = SearchConfigSource()
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "2")
    assert source.tuning().max_rounds == 2
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "5")
    assert source.tuning().max_rounds == 5
    assert load_settings().decider.max_rounds == 4
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "invalid")
    assert source.tuning().max_rounds == 4
    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "   ")
    assert source.tuning().max_rounds == 4


def test_base_settings_change_only_after_cache_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EVEROS_LLMMR_MAX_ROUNDS", raising=False)
    monkeypatch.setenv("EVEROS_DECIDER__MAX_ROUNDS", "4")
    load_settings.cache_clear()
    source = SearchConfigSource()
    assert source.tuning().max_rounds == 4
    monkeypatch.setenv("EVEROS_DECIDER__MAX_ROUNDS", "6")
    assert source.tuning().max_rounds == 4
    load_settings.cache_clear()
    assert source.tuning().max_rounds == 6


def test_same_source_rereads_trace_path(monkeypatch: pytest.MonkeyPatch) -> None:
    source = SearchConfigSource()
    monkeypatch.setenv("EVEROS_LLMMR_TRACE_DUMP", " first.jsonl ")
    assert source.trace_path() == "first.jsonl"
    monkeypatch.setenv("EVEROS_LLMMR_TRACE_DUMP", "second.jsonl")
    assert source.trace_path() == "second.jsonl"
    monkeypatch.setenv("EVEROS_LLMMR_TRACE_DUMP", "   ")
    assert source.trace_path() is None


@pytest.mark.parametrize(
    ("env_var", "bad_value", "field_name", "expected_default"),
    [
        ("EVEROS_LLMMR_MAX_ROUNDS", "0", "max_rounds", 3),
        ("EVEROS_LLMMR_RRF_K", "-1", "rrf_k", 60),
        ("EVEROS_LLMMR_RRF_K", "0", "rrf_k", 60),
        ("EVEROS_LLMMR_SEED_TOPK", "0", "seed_topk", 50),
        ("EVEROS_LLMMR_SUBQ_TOPK", "0", "subq_topk", 20),
        ("EVEROS_LLMMR_MAX_SUBQUERIES", "0", "max_subqueries", 3),
        ("EVEROS_LLMMR_PATIENCE", "-1", "no_new_core_patience", 1),
        ("EVEROS_LLMMR_GUARANTEE", "-1", "per_subquery_guarantee", 1),
        ("EVEROS_LLMMR_DECIDER_RETRIES", "-1", "retries", 3),
        ("EVEROS_LLMMR_DECIDER_BACKOFF_S", "-0.5", "retry_backoff_seconds", 0.5),
        ("EVEROS_LLMMR_DECIDER_FALLBACK_CORE", "-1", "fallback_core", 3),
    ],
)
def test_out_of_range_legacy_override_is_ignored_and_keeps_configured_value(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    bad_value: str,
    field_name: str,
    expected_default: int | float,
) -> None:
    load_settings.cache_clear()
    monkeypatch.setenv(env_var, bad_value)
    source = SearchConfigSource()
    assert getattr(source.tuning(), field_name) == expected_default


def test_out_of_range_legacy_override_preserves_valid_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVEROS_DECIDER__MAX_ROUNDS", "4")
    monkeypatch.setenv("EVEROS_DECIDER__RRF_K", "45")
    load_settings.cache_clear()

    monkeypatch.setenv("EVEROS_LLMMR_MAX_ROUNDS", "0")  # invalid (< 1)
    monkeypatch.setenv("EVEROS_LLMMR_RRF_K", "-1")  # invalid (< 1)
    monkeypatch.setenv("EVEROS_LLMMR_SEED_TOPK", "25")  # valid (>= 1)

    from unittest.mock import patch

    with patch("everos.config.search_runtime.logger") as mock_logger:
        tuning = SearchConfigSource().tuning()

    assert tuning.max_rounds == 4
    assert tuning.rrf_k == 45
    assert tuning.seed_topk == 25
    warned_envs = [
        call.kwargs["env"]
        for call in mock_logger.warning.call_args_list
        if call.args == ("llm_multiround_bad_env_override",)
    ]
    assert warned_envs == ["EVEROS_LLMMR_MAX_ROUNDS", "EVEROS_LLMMR_RRF_K"]
