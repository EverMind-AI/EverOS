"""Developer-facing ``everos add``, ``everos search``, and ``everos status`` commands.

These top-level leaf commands provide a fast terminal workflow against a running
EverOS server (``EVEROS_BASE_URL`` or ``http://127.0.0.1:8000``), plus local
Markdown-root inspection in ``everos status``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

import typer

from everos.client import EverOS, EverOSClientError
from everos.config import Settings
from everos.config.settings import resolve_root
from everos.core.utils.redact import redact_url
from everos.entrypoints.cli._process import configure_interactive
from everos.entrypoints.cli.commands.server import mcp_base_url

_DEFAULT_USER = "default-user"
_DEFAULT_TIMEOUT_SECONDS = 60.0
_STATUS_TIMEOUT_SECONDS = 3.0
_SKIP_DIRS = frozenset({".index", ".tmp"})


def _resolve_server_url(url: str | None, *, root: str | None = None) -> str:
    """Resolve CLI target URL: ``--url`` > ``EVEROS_BASE_URL`` > ``everos.toml``."""
    if url is not None and url.strip():
        return url.strip().rstrip("/")
    env_url = os.environ.get("EVEROS_BASE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    try:
        resolved_root = resolve_root(root)
        settings = Settings(_everos_root=resolved_root)
        return mcp_base_url(settings.api.host, settings.api.port)
    except Exception as exc:
        typer.secho(
            f"Warning: could not read local everos.toml ({exc}); "
            "falling back to http://127.0.0.1:8000.",
            fg=typer.colors.YELLOW,
            err=True,
        )
        return "http://127.0.0.1:8000"


def _scan_local_root(root_path: Path) -> dict[str, Any]:
    """Summarize Markdown files and index files under the local memory root."""
    exists = root_path.is_dir()
    everos_toml = root_path / "everos.toml"
    sqlite_db = root_path / ".index" / "sqlite" / "system.db"
    lancedb_dir = root_path / ".index" / "lancedb"

    markdown_files = 0
    if exists:
        for _dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for filename in filenames:
                if filename.endswith(".md"):
                    markdown_files += 1

    return {
        "root": str(root_path),
        "exists": exists,
        "configured": everos_toml.is_file(),
        "markdown_files": markdown_files,
        "sqlite_exists": sqlite_db.is_file(),
        "lancedb_exists": lancedb_dir.is_dir(),
    }


def _make_client(
    *,
    url: str | None,
    root: str | None,
    api_key: str | None,
    user_id: str | None = None,
    agent_id: str | None = None,
    app_id: str = "default",
    project_id: str = "default",
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> EverOS:
    return EverOS(
        base_url=_resolve_server_url(url, root=root),
        api_key=api_key,
        user_id=user_id,
        agent_id=agent_id,
        app_id=app_id,
        project_id=project_id,
        timeout=timeout,
    )


def _echo_client_error(exc: EverOSClientError, safe_url: str) -> None:
    if exc.session_id is None and exc.status_code is None and exc.code != "TIMEOUT":
        typer.secho(
            f"Error: could not reach EverOS server at {safe_url}.\n"
            f"Details: {exc.detail or exc}\n"
            "Start it with `everos server start`, or pass --url / set EVEROS_BASE_URL.",
            fg=typer.colors.RED,
            err=True,
        )
    else:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)


def register(parent: typer.Typer) -> None:
    """Attach ``add``, ``search``, and ``status`` commands to the root CLI app."""

    @parent.command("add")
    def add(
        text: str = typer.Argument(
            ...,
            help="Memory text to save (pass '-' to read from stdin).",
        ),
        user: str = typer.Option(
            _DEFAULT_USER,
            "--user",
            "-u",
            envvar="EVEROS_USER_ID",
            help="Owner user_id for this memory.",
        ),
        agent: str | None = typer.Option(
            None,
            "--agent",
            "-a",
            help="Agent sender_id used when --role assistant.",
        ),
        session: str | None = typer.Option(
            None,
            "--session",
            "-s",
            help="Session ID (auto-generated if omitted).",
        ),
        role: Literal["user", "assistant"] = typer.Option(
            "user",
            "--role",
            help="Message role ('user' or 'assistant').",
        ),
        flush: bool = typer.Option(
            False,
            "--flush",
            help="Force immediate extraction after adding.",
        ),
        async_mode: bool = typer.Option(
            False,
            "--async",
            help="Enqueue in the background memorize worker (HTTP 202).",
        ),
        app_id: str = typer.Option(
            "default",
            "--app",
            envvar="EVEROS_APP_ID",
            help="Application namespace.",
        ),
        project_id: str = typer.Option(
            "default",
            "--project",
            envvar="EVEROS_PROJECT_ID",
            help="Project namespace.",
        ),
        root: str | None = typer.Option(
            None,
            "--root",
            help="Memory root used to resolve everos.toml when --url is omitted.",
        ),
        url: str | None = typer.Option(
            None,
            "--url",
            help="EverOS server URL (default: EVEROS_BASE_URL or local config).",
        ),
        api_key: str | None = typer.Option(
            None,
            "--api-key",
            envvar="EVEROS_API_KEY",
            help="Optional Bearer API key.",
        ),
        timeout: float = typer.Option(
            _DEFAULT_TIMEOUT_SECONDS,
            "--timeout",
            min=1.0,
            help="Per-request HTTP timeout in seconds.",
        ),
        as_json: bool = typer.Option(
            False,
            "--json",
            help="Print result summary as JSON.",
        ),
        verbose: bool = typer.Option(
            False,
            "--verbose",
            "-v",
            help="Emit INFO-level logs.",
        ),
    ) -> None:
        """Save a memory note to a running EverOS server."""
        configure_interactive(verbose=verbose)
        content = sys.stdin.read().strip() if text == "-" else text.strip()
        if not content:
            typer.secho(
                "Error: memory text must not be empty.", fg=typer.colors.RED, err=True
            )
            raise typer.Exit(code=1)

        effective_user = user.strip() or _DEFAULT_USER
        effective_agent = agent.strip() if agent and agent.strip() else None

        try:
            client = _make_client(
                url=url,
                root=root,
                api_key=api_key,
                user_id=effective_user,
                agent_id=effective_agent,
                app_id=app_id,
                project_id=project_id,
                timeout=timeout,
            )
        except ValueError as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from None

        with client:
            try:
                result = client.add(
                    content,
                    user_id=effective_user,
                    agent_id=effective_agent,
                    session_id=session,
                    role=role,
                    flush=flush,
                    async_mode=async_mode,
                )
            except (EverOSClientError, ValueError) as exc:
                if isinstance(exc, EverOSClientError):
                    _echo_client_error(exc, client.safe_base_url)
                else:
                    typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
                raise typer.Exit(code=1) from None

        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "session_id": result.session_id,
                        "status": result.status,
                        "message_count": result.message_count,
                        "pending": result.pending,
                        "flush_status": result.flush_status,
                        "request_id": result.request_id,
                        "flush_request_id": result.flush_request_id,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return

        owner_label = (
            f"user={effective_user}"
            if role == "user"
            else f"agent={effective_agent or 'assistant'}"
        )
        state = (
            f"Queued (request_id={result.request_id}"
            if result.status == "queued"
            else f"Saved ({result.status}"
        )
        if result.flush_status:
            state += f", flush={result.flush_status}"
        if result.flush_status == "queued":
            state += f", flush_request_id={result.flush_request_id}"
        typer.secho(
            f"{state}) — session={result.session_id}, "
            f"{owner_label}, messages={result.message_count}",
            fg=typer.colors.GREEN,
        )

    @parent.command("search")
    def search(
        ctx: typer.Context,
        query: str = typer.Argument(..., help="Search query text."),
        user: str | None = typer.Option(
            None,
            "--user",
            "-u",
            envvar="EVEROS_USER_ID",
            help="User owner ID (defaults to 'default-user' unless --agent is set).",
        ),
        agent: str | None = typer.Option(
            None,
            "--agent",
            "-a",
            help="Agent owner ID (mutually exclusive with --user).",
        ),
        method: Literal[
            "hybrid", "keyword", "vector", "agentic", "llm_multiround"
        ] = typer.Option(
            "hybrid",
            "--method",
            "-m",
            help="Retrieval method.",
        ),
        top_k: int = typer.Option(
            5,
            "--top-k",
            "-k",
            min=1,
            max=100,
            help="Maximum items to return.",
        ),
        include_profile: bool = typer.Option(
            False,
            "--profile",
            help="Include the user's evolved profile alongside episode hits.",
        ),
        app_id: str = typer.Option(
            "default",
            "--app",
            envvar="EVEROS_APP_ID",
            help="Application namespace.",
        ),
        project_id: str = typer.Option(
            "default",
            "--project",
            envvar="EVEROS_PROJECT_ID",
            help="Project namespace.",
        ),
        root: str | None = typer.Option(
            None,
            "--root",
            help="Memory root used to resolve everos.toml when --url is omitted.",
        ),
        url: str | None = typer.Option(
            None,
            "--url",
            help="EverOS server URL (default: EVEROS_BASE_URL or local config).",
        ),
        api_key: str | None = typer.Option(
            None,
            "--api-key",
            envvar="EVEROS_API_KEY",
            help="Optional Bearer API key.",
        ),
        timeout: float = typer.Option(
            _DEFAULT_TIMEOUT_SECONDS,
            "--timeout",
            min=1.0,
            help="Per-request HTTP timeout in seconds.",
        ),
        as_json: bool = typer.Option(
            False,
            "--json",
            help="Print raw JSON response.",
        ),
        verbose: bool = typer.Option(
            False,
            "--verbose",
            "-v",
            help="Emit INFO-level logs.",
        ),
    ) -> None:
        """Search memories stored in EverOS."""
        configure_interactive(verbose=verbose)
        source = ctx.get_parameter_source("user")
        user_from_cli = source is not None and source.name == "COMMANDLINE"
        if user_from_cli and agent is not None:
            typer.secho(
                "Error: pass either --user or --agent, not both.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)
        if not query.strip():
            typer.secho(
                "Error: query must not be empty.", fg=typer.colors.RED, err=True
            )
            raise typer.Exit(code=1)

        effective_agent = agent.strip() if agent and agent.strip() else None
        resolved_user = (
            None
            if effective_agent is not None
            else ((user.strip() if user else "") or _DEFAULT_USER)
        )

        try:
            client = _make_client(
                url=url,
                root=root,
                api_key=api_key,
                user_id=resolved_user,
                agent_id=effective_agent,
                app_id=app_id,
                project_id=project_id,
                timeout=timeout,
            )
        except ValueError as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from None

        with client:
            try:
                result = client.search(
                    query,
                    user_id=resolved_user,
                    agent_id=effective_agent,
                    method=method,
                    top_k=top_k,
                    include_profile=include_profile,
                )
            except EverOSClientError as exc:
                _echo_client_error(exc, client.safe_base_url)
                raise typer.Exit(code=1) from None

        if as_json:
            typer.echo(
                json.dumps(result.raw, indent=2, default=str, ensure_ascii=False)
            )
            return

        if result.is_empty:
            typer.echo("No matching memories found.")
            return

        if result.profiles:
            typer.secho("Profile:", bold=True)
            for prof in result.profiles:
                data = prof.get("profile_data")
                typer.echo(f"  {json.dumps(data, ensure_ascii=False)}")

        for idx, ep in enumerate(result.episodes, start=1):
            score = ep.get("score")
            score_tag = f" ({score:.2f})" if isinstance(score, (int, float)) else ""
            ts = str(ep.get("timestamp") or "")[:10]
            ts_tag = f" [{ts}]" if ts else ""
            subject = str(ep.get("subject") or "").strip()
            summary = str(ep.get("summary") or ep.get("episode") or "").strip()
            header = f"{idx}.{ts_tag}{score_tag}"
            if subject:
                header = f"{header} {subject}"
            typer.secho(header, bold=True)
            if summary:
                typer.echo(f"   {summary}")

        for idx, skill in enumerate(result.agent_skills, start=1):
            typer.secho(f"Skill {idx}. {skill.get('name', 'unnamed')}", bold=True)
            if skill.get("description"):
                typer.echo(f"   {skill['description']}")

        for idx, case in enumerate(result.agent_cases, start=1):
            typer.secho(f"Case {idx}. {case.get('task_intent', '')}", bold=True)
            insight = case.get("key_insight") or case.get("approach")
            if insight:
                typer.echo(f"   {insight}")

    @parent.command("status")
    def status(
        url: str | None = typer.Option(
            None,
            "--url",
            help="EverOS server URL (default: EVEROS_BASE_URL or local config).",
        ),
        root: str | None = typer.Option(
            None,
            "--root",
            help="Memory root directory (env: EVEROS_ROOT, default: ~/.everos).",
        ),
        api_key: str | None = typer.Option(
            None,
            "--api-key",
            envvar="EVEROS_API_KEY",
            help="Optional Bearer API key.",
        ),
        as_json: bool = typer.Option(
            False,
            "--json",
            help="Print status as JSON.",
        ),
        verbose: bool = typer.Option(
            False,
            "--verbose",
            "-v",
            help="Emit INFO-level logs.",
        ),
    ) -> None:
        """Show EverOS server health and local Markdown storage summary."""
        configure_interactive(verbose=verbose)
        resolved_root = resolve_root(root)
        local_info = _scan_local_root(resolved_root)
        target_url = _resolve_server_url(url, root=root)
        safe_url = redact_url(target_url)

        server_info: dict[str, Any] = {"url": safe_url, "reachable": False}
        try:
            client = EverOS(
                base_url=target_url,
                api_key=api_key,
                timeout=_STATUS_TIMEOUT_SECONDS,
            )
        except ValueError as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from None

        http_error_status: int | None = None
        with client:
            try:
                snap = client.health()
                server_info = {
                    "url": client.safe_base_url,
                    "reachable": True,
                    "status": snap.status,
                    "version": snap.version,
                    "pid": snap.pid,
                    "capabilities": snap.capabilities,
                    "disabled_features": list(snap.disabled_features),
                    "cascade_healthy": (
                        snap.cascade.get("healthy")
                        if isinstance(snap.cascade, dict)
                        else None
                    ),
                    "memorize_queue": snap.memorize_queue,
                    "resume": snap.resume,
                }
            except EverOSClientError as exc:
                server_info["error"] = str(exc)
                if exc.status_code is not None:
                    server_info["http_status"] = exc.status_code
                    http_error_status = exc.status_code

        if as_json:
            typer.echo(
                json.dumps(
                    {"server": server_info, "local": local_info},
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return

        if server_info["reachable"]:
            typer.secho(
                f"Server:  running ({server_info['url']}, v{server_info['version']})",
                fg=typer.colors.GREEN,
            )
            caps = server_info.get("capabilities") or {}
            enabled_caps = [k for k, v in caps.items() if v]
            if enabled_caps:
                typer.echo(f"         capabilities: {', '.join(sorted(enabled_caps))}")
            cascade_ok = server_info.get("cascade_healthy")
            if cascade_ok is not None:
                typer.echo(
                    f"         cascade: {'healthy' if cascade_ok else 'degraded'}"
                )
        elif http_error_status is not None:
            typer.secho(
                f"Server:  error at {safe_url} (HTTP {http_error_status}: "
                f"{server_info.get('error', '')})",
                fg=typer.colors.RED,
            )
        else:
            typer.secho(
                f"Server:  not reachable at {safe_url} (run `everos server start`)",
                fg=typer.colors.YELLOW,
            )

        config_label = (
            "everos.toml found"
            if local_info["configured"]
            else "missing (run `everos init`)"
        )
        typer.echo(f"Root:    {local_info['root']}")
        typer.echo(f"Config:  {config_label}")
        typer.echo(f"Files:   {local_info['markdown_files']} Markdown file(s)")
        index_parts = [
            "sqlite" if local_info["sqlite_exists"] else "no-sqlite",
            "lancedb" if local_info["lancedb_exists"] else "no-lancedb",
        ]
        typer.echo(f"Index:   {', '.join(index_parts)}")
