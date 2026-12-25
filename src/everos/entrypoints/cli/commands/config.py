"""Display effective configuration or explicitly check model destinations.

The ``[llm.<task>]`` sections are not dumped raw: each task is shown as it
resolves -- model, endpoint host and the section every field came from -- the
same view the server logs at startup.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import typer

from everos.config import LLMTask, Settings
from everos.config.settings import resolve_root
from everos.core.errors import LLMNotConfiguredError
from everos.core.utils.redact import redact_value
from everos.entrypoints.cli._process import configure_interactive
from everos.service import (
    RERANK_SCENARIOS,
    check_model_routes,
    describe_llm_tasks,
    describe_multimodal_tasks,
    embedding_endpoint_warning,
    resolve_embedding_settings,
    resolve_rerank_settings,
)

if TYPE_CHECKING:
    from pydantic import BaseModel

    from everos.service import LLMTaskResolution

app = typer.Typer(
    name="config",
    help="Configuration management",
    no_args_is_help=True,
)


@app.callback()
def _config_callback(
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Emit INFO-level lifecycle logs (default: WARNING only).",
    ),
) -> None:
    """Set log level before any config subcommand runs."""
    configure_interactive(verbose=verbose)


_SECTION_NAMES = (
    "memory",
    "api",
    "sqlite",
    "lancedb",
    "llm",
    "multimodal",
    "embedding",
    "rerank",
    "boundary_detection",
    "memorize",
    "clustering",
    "search",
    "knowledge",
    "logging",
)


@app.command("show")
def show(
    root: str | None = typer.Option(
        None,
        "--root",
        help="Memory root directory",
    ),
) -> None:
    """Print the effective configuration."""
    if root:
        os.environ["EVEROS_ROOT"] = root

    resolved = resolve_root(root)
    typer.echo(f"Root: {resolved}")
    typer.echo()

    everos_toml = resolved / "everos.toml"
    if everos_toml.is_file():
        typer.echo(f"Config: {everos_toml}")
    else:
        typer.echo("Config: (no everos.toml found, using defaults)")

    ome_toml = resolved / "ome.toml"
    if ome_toml.is_file():
        typer.echo(f"Strategy: {ome_toml}")
    typer.echo()

    from everos.config import load_settings

    load_settings.cache_clear()
    try:
        settings = load_settings()
        embedding = resolve_embedding_settings(settings)
        rerank = resolve_rerank_settings(settings)
        rerank_tasks = {
            kind: resolve_rerank_settings(settings, kind) for kind in RERANK_SCENARIOS
        }
        llm_tasks = describe_llm_tasks(settings)
        media_tasks = describe_multimodal_tasks(settings)
    except (ValueError, LLMNotConfiguredError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    resolved_sections = {"embedding": embedding, "rerank": rerank}

    for section_name in _SECTION_NAMES:
        section = resolved_sections.get(
            section_name, getattr(settings, section_name, None)
        )
        if section is None:
            continue
        typer.secho(f"[{section_name}]", bold=True)
        for field_name, value in _shown_fields(section_name, section).items():
            typer.echo(f"  {field_name} = {_display(field_name, value)}")
        typer.echo()

    typer.secho("[embedding resolution]", bold=True)
    typer.echo(f"  api_type = {embedding.api_type}")
    if embedding.provider_ref:
        typer.echo(f"  auth = {embedding.auth}")
        typer.echo(f"  headers = {'(configured)' if embedding.headers else '(none)'}")
    for field_name, source in embedding.sources.items():
        typer.echo(f"  {field_name}: {source}")
    warning = asyncio.run(embedding_endpoint_warning(settings, resolved, embedding))
    if warning:
        typer.echo(f"  # {warning}")
    typer.echo()

    if rerank.provider_ref:
        typer.secho("[rerank resolution]", bold=True)
        typer.echo(f"  api_type = {rerank.api_type}")
        typer.echo(f"  auth = {rerank.auth}")
        typer.echo(f"  headers = {'(configured)' if rerank.headers else '(none)'}")
        for field_name, source in rerank.sources.items():
            typer.echo(f"  {field_name}: {source}")
        typer.echo()

    typer.secho("[rerank tasks]", bold=True)
    for kind, route in rerank_tasks.items():
        try:
            host = urlsplit(route.base_url or "").hostname or "(none)"
        except ValueError:
            host = "(invalid URL)"
        typer.echo(
            f"  {kind}: model = {_display('model', route.model)}, "
            f"host = {_display('host', host)}, api_type = {route.api_type}"
        )
        for field, source in route.sources.items():
            value = host if field == "base_url" else getattr(route, field)
            typer.echo(f"    {field} = {_display(field, value)} ({source})")
    typer.echo()

    _echo_llm_tasks(media_tasks, "multimodal")
    _echo_llm_tasks(llm_tasks, "llm")


def _display(field_name: str, value: object) -> str:
    """A field's value as printed, secrets masked."""
    return str(redact_value(value, field_name))


def _shown_fields(section_name: str, section: BaseModel) -> dict[str, Any]:
    """A section's fields as printed; ``[llm]``'s task sections print resolved."""
    exclude = {task.value for task in LLMTask} if section_name == "llm" else set()
    if section_name == "multimodal":
        exclude.update({"vision", "audio"})
    if section_name in {"embedding", "rerank"}:
        exclude.update({"sources", "headers", "auth", "api_type"})
    fields = section.model_dump(exclude=exclude)
    if fields.get("base_url") and (
        section_name in {"embedding", "multimodal"}
        or (section_name in {"llm", "rerank"} and fields.get("provider_ref"))
    ):
        try:
            fields["base_url"] = (
                urlsplit(fields["base_url"]).hostname or "(invalid URL)"
            )
        except ValueError:
            fields["base_url"] = "(invalid URL)"
    return fields


def _echo_llm_tasks(resolutions: Sequence[LLMTaskResolution], section: str) -> None:
    """Print each task's model and host, and its fields grouped by source."""
    typer.secho(f"[{section} tasks]", bold=True)
    typer.echo("  # fields are grouped by the section that supplies them")
    for resolution in resolutions:
        transport = ", api_type = litellm" if resolution.api_type == "litellm" else ""
        if section == "multimodal":
            headers = "(configured)" if resolution.headers else "(none)"
            transport = (
                f", api_type = {resolution.api_type}, auth = {resolution.auth}, "
                f"headers = {headers}"
            )
        typer.echo(
            f"  {resolution.task}: "
            f"model = {_display('model', resolution.settings.model)}, "
            f"host = {_display('host', resolution.host or '(none)')}{transport}"
        )
        by_source: dict[str, list[str]] = {}
        for field_name, source in resolution.sources.items():
            value = getattr(resolution.settings, field_name)
            if field_name == "base_url" and (
                resolution.headers is not None or section == "multimodal"
            ):
                # A gateway URL can contain tenant tokens in its path or query.
                value = resolution.host
            shown = f"{field_name}={_display(field_name, value)}"
            by_source.setdefault(source, []).append(shown)
        for source, fields in by_source.items():
            typer.echo(f"    {source}: {', '.join(fields)}")
    if any(resolution.deprecated_fields for resolution in resolutions):
        typer.echo(
            "  # the LLM keys of [decider] are deprecated: move them to [llm.decider]"
        )
    typer.echo()


@app.command("check")
def check(
    root: str | None = typer.Option(None, "--root", help="Memory root directory"),
    remote: bool = typer.Option(
        False, "--remote", help="Send small, potentially billable model requests."
    ),
) -> None:
    """Validate model routes offline or explicitly probe their destinations."""
    try:
        settings = Settings(_everos_root=resolve_root(root))
        # Keep provider diagnostics (including SDK prints) out of this CLI,
        # even in verbose mode. Restore the caller's log level on every exit.
        previous = logging.root.manager.disable
        try:
            logging.disable(logging.CRITICAL)
            with (
                open(os.devnull, "w") as sink,
                redirect_stdout(sink),
                redirect_stderr(sink),
            ):
                results = asyncio.run(check_model_routes(settings, remote=remote))
        finally:
            logging.disable(previous)
    except (ValueError, OSError):
        typer.echo(
            "Invalid configuration. Check everos.toml and environment settings.",
            err=True,
        )
        raise typer.Exit(code=2) from None
    for status, label in results:
        typer.echo(f"{status}: {label}")
    if any(status == "invalid" for status, _ in results):
        raise typer.Exit(code=2)
    if any(status in {"failed", "timeout"} for status, _ in results):
        raise typer.Exit(code=1)
