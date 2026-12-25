"""``configure_logging`` + ``get_logger`` smoke tests."""

from __future__ import annotations

import sys

import pytest
import structlog

from everos.core.observability.logging.factory import configure_logging, get_logger


def test_get_logger_returns_structlog_instance() -> None:
    logger = get_logger("test.module")
    # structlog's BoundLogger interface — must expose .info / .warning / .error.
    assert hasattr(logger, "info")
    assert hasattr(logger, "warning")
    assert hasattr(logger, "error")


def test_debug_logging_suppresses_openai_request_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import logging

    configure_logging(level="DEBUG")
    logger = logging.getLogger("openai._base_client")
    logger.debug("Request options: synthetic-credential-123456")
    logger.warning("upstream warning remains visible")
    output = capsys.readouterr().out
    assert "synthetic-credential-123456" not in output
    assert "upstream warning remains visible" in output


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences so assertions are stable."""
    import re

    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_configure_logging_accepts_known_levels() -> None:
    """Smoke-test the level-name → log-level mapping path; no raise."""
    for level in ("DEBUG", "INFO", "WARNING", "ERROR", "info", "warn"):
        configure_logging(level=level)


def test_configure_logging_handles_unknown_level_silently() -> None:
    """Unknown level name silently falls back via ``getattr(logging, ..., INFO)``."""
    # Just must not raise; behavior verified by absence of exception.
    configure_logging(level="NOPE")


def test_configure_logging_emits_through_structlog(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO")
    logger = get_logger("everos.test")
    logger.info("hello", k="v")
    plain = _strip_ansi(capsys.readouterr().out)
    assert "hello" in plain
    # ConsoleRenderer renders key=value pairs (sans color codes).
    assert "k=v" in plain


def test_configure_logging_demotes_noisy_http_loggers_to_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Third-party HTTP client loggers (httpx / httpcore / urllib3) must be
    pinned at WARNING so each successful HTTP request doesn't produce an
    INFO line. everos's own ``get_logger(...)`` calls remain unaffected.
    """
    import logging

    configure_logging(level="INFO")

    for name in ("httpx", "httpcore", "urllib3"):
        assert logging.getLogger(name).level == logging.WARNING, (
            f"{name} logger must be pinned to WARNING, got "
            f"{logging.getLevelName(logging.getLogger(name).level)}"
        )

    # Behavioral check: an INFO from httpx must NOT reach stdout.
    logging.getLogger("httpx").info("HTTP Request: GET https://example.com 200 OK")
    plain = _strip_ansi(capsys.readouterr().out)
    assert "HTTP Request" not in plain


def test_configure_logging_routes_stdlib_loggers_through_same_formatter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """stdlib ``logging.getLogger(...)`` output must share the structlog
    ProcessorFormatter so uvicorn / fastapi / third-party libs render with
    the same ``[level] event`` shape as everos's own structlog calls.

    This is the user-visible half of the foreign-log-integration setup —
    without it, uvicorn's default ``LOGGING_CONFIG`` would (a) reinstall
    its own handlers and (b) print ``INFO:logger.name:message`` lines
    that look nothing like the structlog ConsoleRenderer output.
    """
    import logging

    configure_logging(level="INFO")
    third_party = logging.getLogger("uvicorn.access")
    third_party.info("foreign event")

    plain = _strip_ansi(capsys.readouterr().out)
    assert "foreign event" in plain
    # Default stdlib LogRecord prefix must NOT survive.
    assert "INFO:uvicorn.access" not in plain
    # ConsoleRenderer marks level in brackets; both structlog and stdlib
    # paths must produce the same shape.
    assert "[info" in plain


def test_get_logger_with_same_name_returns_equivalent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two loggers of one name expose the same logging surface."""
    configure_logging()
    a = get_logger("everos.cache.test")
    b = get_logger("everos.cache.test")
    # Both should behave equivalently; identity is not guaranteed by structlog
    # API, but both must satisfy the same protocol surface.
    assert isinstance(a, structlog.stdlib.BoundLogger | structlog.BoundLoggerBase) or (
        hasattr(a, "info") and hasattr(b, "info")
    )


def _console_renderer_exception_formatter():
    """Pull the exception formatter out of the configured ProcessorFormatter."""
    import logging

    configure_logging(level="INFO")
    for handler in logging.getLogger().handlers:
        fmt = getattr(handler, "formatter", None)
        procs = getattr(fmt, "processors", None) or ()
        for proc in procs:
            if isinstance(proc, structlog.dev.ConsoleRenderer):
                return proc._exception_formatter
    return None


def _render_exception(depth: int) -> str:
    """Render an exception raised ``depth`` calls deep, the way the server
    log does, and return the text."""
    import io

    formatter = _console_renderer_exception_formatter()
    assert formatter is not None, "ConsoleRenderer not found on the root handler"

    def dive(n: int, secret: str) -> None:
        if n == 0:
            raise ValueError("bottom")
        dive(n - 1, secret)

    try:
        dive(depth, "payload-1234")
    except ValueError:
        out = io.StringIO()
        formatter(out, sys.exc_info())
        return out.getvalue()
    raise AssertionError("dive did not raise")


def test_traceback_rendering_omits_locals_and_caps_frames() -> None:
    text = _render_exception(60)
    assert "Traceback (most recent call last)" in text
    assert "ValueError: bottom" in text
    assert "payload-1234" not in text, (
        "locals rendering is what blew a soak run's logs up to 85MB and can "
        "print request payloads into them"
    )
    frames = text.count('File "')
    assert frames <= 30, (
        f"{frames} frames — deep async stacks render thousands of lines per exception"
    )


def test_traceback_rendering_is_plain_text() -> None:
    """Rich's syntax-highlighted rendering took ~3 s of CPU per exception
    inside the event loop on a soak host (2026-11), holding SQLite write
    transactions open past ``busy_timeout``; the log gets plain text."""
    text = _render_exception(5)
    assert "\x1b[" not in text
    assert not any(ch in text for ch in "╭│╰")


def test_reconfiguring_reaches_a_logger_that_already_logged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The last configuration wins, even for a logger used under an earlier one."""
    logger = get_logger("everos.reconfigure.test")
    configure_logging(level="WARNING")
    logger.info("before_reconfigure")
    configure_logging(level="INFO")
    logger.info("after_reconfigure")

    out = capsys.readouterr().out
    assert "before_reconfigure" not in out
    assert "after_reconfigure" in out


@pytest.mark.parametrize(
    "level,visible",
    [("DEBUG", True), ("INFO", True), ("WARNING", False), ("ERROR", False)],
)
def test_openai_retry_info_respects_configured_verbosity(
    level: str, visible: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    import logging

    configure_logging(level)
    sdk = logging.getLogger("openai._base_client")
    sdk.debug("Request options: synthetic-secret")
    sdk.info("Retrying request to /chat/completions")
    output = capsys.readouterr().out
    assert "synthetic-secret" not in output
    assert ("Retrying request" in output) is visible


def test_cli_suppression_restores_diagnostics_on_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import logging

    from everos.core.observability.logging import suppress_cli_diagnostics

    configure_logging("INFO")
    logger = logging.getLogger("remote")
    with pytest.raises(ValueError), suppress_cli_diagnostics():
        logger.warning("private-url")
        print("private-sdk-output", file=sys.stderr)
        raise ValueError("invalid")
    logger.warning("restored")
    output = capsys.readouterr()
    assert "restored" in output.out
    assert "private" not in output.out + output.err
