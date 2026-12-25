"""Unit tests for Settings loading (everos.toml-based)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from everos.config import Settings, load_settings
from everos.config.settings import resolve_root


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Strip EVEROS_* env vars and pin root to tmp_path so no external
    everos.toml is ever discovered."""
    for key in list(os.environ):
        if key.startswith("EVEROS_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EVEROS_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    load_settings.cache_clear()


def test_load_settings_defaults_from_shipped_toml() -> None:
    s = load_settings()
    assert s.memory.timezone == "UTC"
    assert s.sqlite.journal_mode == "WAL"
    assert s.sqlite.synchronous == "NORMAL"
    assert s.sqlite.busy_timeout_ms == 5000
    assert s.api.host == "127.0.0.1"
    assert s.api.port == 8000


def test_everos_toml_overrides_defaults(tmp_path: Path) -> None:
    """<root>/everos.toml overrides shipped default.toml values."""
    root = tmp_path / "myroot"
    root.mkdir()
    (root / "everos.toml").write_text(
        '[sqlite]\nbusy_timeout_ms = 7777\n[memory]\ntimezone = "Asia/Tokyo"\n',
        encoding="utf-8",
    )
    s = Settings(_everos_root=root)
    assert s.sqlite.busy_timeout_ms == 7777
    assert s.memory.timezone == "Asia/Tokyo"
    assert s.sqlite.journal_mode == "WAL"  # untouched → default


def test_env_var_overrides_everos_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """EVEROS_* env vars beat everos.toml."""
    root = tmp_path / "myroot"
    root.mkdir()
    (root / "everos.toml").write_text(
        "[sqlite]\nbusy_timeout_ms = 7777\n", encoding="utf-8"
    )
    monkeypatch.setenv("EVEROS_SQLITE__BUSY_TIMEOUT_MS", "9999")
    s = Settings(_everos_root=root)
    assert s.sqlite.busy_timeout_ms == 9999


def test_no_everos_toml_uses_defaults_only(tmp_path: Path) -> None:
    """Missing everos.toml is not an error — falls back to defaults."""
    s = Settings(_everos_root=tmp_path)
    assert s.sqlite.busy_timeout_ms == 5000


def test_env_overrides_toml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_SQLITE__BUSY_TIMEOUT_MS", "10000")
    monkeypatch.setenv("EVEROS_SQLITE__JOURNAL_MODE", "DELETE")
    s = Settings()
    assert s.sqlite.busy_timeout_ms == 10000
    assert s.sqlite.journal_mode == "DELETE"
    assert s.sqlite.synchronous == "NORMAL"


def test_init_args_override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_SQLITE__BUSY_TIMEOUT_MS", "10000")
    from everos.config.settings import SqliteSettings

    s = Settings(sqlite=SqliteSettings(busy_timeout_ms=99999))
    assert s.sqlite.busy_timeout_ms == 99999


def test_invalid_journal_mode_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings.model_validate({"sqlite": {"journal_mode": "BOGUS"}})


def test_negative_busy_timeout_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings.model_validate({"sqlite": {"busy_timeout_ms": -1}})


def test_load_settings_is_cached() -> None:
    a = load_settings()
    b = load_settings()
    assert a is b
    load_settings.cache_clear()
    c = load_settings()
    assert c is not a


def test_embedding_rerank_defaults() -> None:
    s = Settings()
    assert s.embedding.model == "Qwen/Qwen3-Embedding-4B"
    assert s.embedding.base_url == "https://api.deepinfra.com/v1/openai"
    assert s.embedding.api_key.get_secret_value() == ""
    assert s.embedding.timeout_seconds == 30.0
    assert s.rerank.model == "Qwen/Qwen3-Reranker-4B"
    assert s.rerank.base_url == "https://api.deepinfra.com/v1/inference"
    assert s.rerank.api_key.get_secret_value() == ""
    assert s.rerank.timeout_seconds == 30.0
    assert s.llm.api_key.get_secret_value() == ""


def test_index_milvus_defaults() -> None:
    s = Settings()
    assert s.index.backend == "lancedb"
    assert s.milvus.uri == ""
    assert s.milvus.token.get_secret_value() == ""
    assert s.milvus.db_name == ""
    assert s.milvus.consistency_level == "Session"
    assert s.milvus.collection_prefix == "everos"


def test_index_milvus_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_INDEX__BACKEND", "milvus")
    monkeypatch.setenv("EVEROS_MILVUS__URI", "http://localhost:19530")
    monkeypatch.setenv("EVEROS_MILVUS__TOKEN", "secret")
    monkeypatch.setenv("EVEROS_MILVUS__DB_NAME", "tenant_a")
    monkeypatch.setenv("EVEROS_MILVUS__CONSISTENCY_LEVEL", "Strong")
    s = Settings()
    assert s.index.backend == "milvus"
    assert s.milvus.uri == "http://localhost:19530"
    assert s.milvus.token.get_secret_value() == "secret"
    assert s.milvus.db_name == "tenant_a"
    assert s.milvus.consistency_level == "Strong"


def test_tokenizer_defaults_to_jieba() -> None:
    assert load_settings().tokenizer.name == "jieba"


def test_tokenizer_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_TOKENIZER__NAME", "nltk")
    assert Settings().tokenizer.name == "nltk"


def test_unknown_tokenizer_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_TOKENIZER__NAME", "spacy")
    with pytest.raises(ValueError, match="tokenizer"):
        Settings()


def test_resolve_root_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """No --root, no EVEROS_ROOT → ~/.everos."""
    monkeypatch.delenv("EVEROS_ROOT", raising=False)
    assert resolve_root() == Path("~/.everos").expanduser().resolve()


def test_resolve_root_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVEROS_ROOT", "/data/everos")
    assert resolve_root() == Path("/data/everos").resolve()


def test_resolve_root_explicit() -> None:
    assert resolve_root("/custom/root") == Path("/custom/root").resolve()


def test_memorize_async_queue_defaults_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``[memorize.async_queue]`` ships bounded defaults; two-level env wins."""
    q = load_settings().memorize.async_queue
    assert q.enabled is True
    assert q.max_concurrency == 4
    assert q.max_pending_per_session == 50
    assert q.max_pending_total == 200
    assert q.max_payload_bytes == 4 * 1024 * 1024
    assert q.max_attempts == 1
    assert q.retry_backoff_seconds == 2.0
    assert q.max_replays == 3
    assert q.row_retention_hours == 168.0

    monkeypatch.setenv("EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_PENDING_PER_SESSION", "7")
    load_settings.cache_clear()
    assert load_settings().memorize.async_queue.max_pending_per_session == 7


def test_cors_origins_are_normalised_to_match_the_origin_header() -> None:
    from everos.config.settings import ApiSettings

    api = ApiSettings(
        cors_origins=[
            " HTTP://localhost:3000/ ",
            "http://localhost:80",  # browsers drop the default port
            "https://ui.example:443",
            "https://ui.example:8443",
        ]
    )
    assert api.cors_origins == [
        "http://localhost:3000",
        "http://localhost",
        "https://ui.example",
        "https://ui.example:8443",
    ]


def test_a_star_cors_origin_fails_at_load() -> None:
    """``"*"`` would let every site read, write and purge: no authentication."""
    from pydantic import ValidationError

    from everos.config.settings import ApiSettings

    with pytest.raises(ValidationError, match="is not allowed"):
        ApiSettings(cors_origins=["*"])


@pytest.mark.parametrize(
    "entry",
    [
        "localhost:3000",
        "http://localhost:3000/app",
        "http://x?y=1",
        "",
        "http://x#frag",
        "http://user@x",
        "ftp://x",
    ],
)
def test_a_cors_origins_entry_that_is_not_an_origin_fails_at_load(
    entry: str,
) -> None:
    from pydantic import ValidationError

    from everos.config.settings import ApiSettings

    with pytest.raises(ValidationError, match="is not an origin"):
        ApiSettings(cors_origins=[entry])


def test_allowed_hosts_are_lower_cased() -> None:
    from everos.config.settings import ApiSettings

    api = ApiSettings(allowed_hosts=[" Memory.Example.com ", "*"])
    assert api.allowed_hosts == ["memory.example.com", "*"]


@pytest.mark.parametrize(
    "entry",
    [
        "memory.example.com:8443",  # the guard compares the name without port
        "https://memory.example.com",
        "memory.example.com/api",
        "user@memory.example.com",
        "",
    ],
)
def test_an_allowed_hosts_entry_that_never_matches_fails_at_load(
    entry: str,
) -> None:
    from pydantic import ValidationError

    from everos.config.settings import ApiSettings

    with pytest.raises(ValidationError, match="is not a host name"):
        ApiSettings(allowed_hosts=[entry])


def test_uri_proxy_is_kept_secret_and_blank_means_unset() -> None:
    """A proxy URL can carry a password: it is masked like an API key."""
    from everos.config.settings import MultimodalSettings

    cfg = MultimodalSettings(uri_proxy=" http://u:pw@proxy.corp:3128 ")
    assert cfg.uri_proxy is not None
    assert cfg.uri_proxy.get_secret_value() == "http://u:pw@proxy.corp:3128"
    assert "pw" not in repr(cfg)
    assert MultimodalSettings(uri_proxy="").uri_proxy is None
    assert MultimodalSettings().uri_proxy is None


@pytest.mark.parametrize(
    "entry",
    [
        "u:s3cret@proxy.corp:3128",
        "ftp://u:s3cret@proxy.corp:21",
        "http://u:s3cret@proxy.corp/path",
        "http://",
    ],
)
def test_a_uri_proxy_that_is_not_a_proxy_url_fails_without_echoing_it(
    entry: str,
) -> None:
    from pydantic import ValidationError

    from everos.config.settings import MultimodalSettings

    with pytest.raises(ValidationError, match="is not a proxy URL") as caught:
        MultimodalSettings(uri_proxy=entry)
    assert "s3cret" not in str(caught.value)


def test_uri_allow_hosts_are_normalised() -> None:
    from everos.config.settings import MultimodalSettings

    cfg = MultimodalSettings(uri_allow_hosts=[" Docs.Corp ", "10.1.2.3/8", "::1"])
    assert cfg.uri_allow_hosts == ["docs.corp", "10.0.0.0/8", "::1/128"]


@pytest.mark.parametrize(
    "entry", ["http://docs.corp", "docs.corp:8080", "10.0.0.0/33", "", "a b"]
)
def test_a_uri_allow_hosts_entry_that_would_never_match_fails_at_load(
    entry: str,
) -> None:
    from pydantic import ValidationError

    from everos.config.settings import MultimodalSettings

    with pytest.raises(ValidationError, match="neither a host name nor a CIDR"):
        MultimodalSettings(uri_allow_hosts=[entry])


@pytest.mark.parametrize(
    "path", [(), ("vision",), ("vision", "knowledge_pdf"), ("audio", "add")]
)
@pytest.mark.parametrize("nested", [False, True])
def test_multimodal_model_cannot_be_overridden_by_extra(
    path: tuple[str, ...], nested: bool
) -> None:
    extra = {"model": "hidden-model"}
    section = {"extra": {"extra_body": extra} if nested else extra}
    for key in reversed(path):
        section = {key: section}
    with pytest.raises(ValueError, match=r"scenario.*model") as error:
        Settings(multimodal=section)
    assert ".".join(("multimodal", *path, "extra")) in str(error.value)
    assert "hidden-model" not in str(error.value)
