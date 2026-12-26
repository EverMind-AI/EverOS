"""everos CLI root entry point.

The console launcher invokes this Typer app after configuring the process.
Subcommand groups live under :mod:`everos.entrypoints.cli.commands` and are
registered here. Importing ``app`` for in-process use does not run the launcher.

Setup and operations subcommands (``init``, ``config``, ``cascade``,
``export``/``verify``/``import``, ``server``) run **in-process** against the
service layer. The developer shortcuts (``add``, ``search``, ``status``) speak
over HTTP to a running EverOS server via :mod:`everos.client`.
"""

from __future__ import annotations

import typer

from .commands import archive, cascade, config, init, memory, server

app = typer.Typer(
    name="everos",
    help="everos — md-first memory extraction framework",
    no_args_is_help=True,
    add_completion=False,
)

app.add_typer(server.app, name="server")
app.add_typer(cascade.app, name="cascade")
app.add_typer(config.app, name="config")

# ``init``, ``export``, ``verify``, ``import``, ``add``, ``search``, and
# ``status`` are top-level leaf commands (not Typer groups).
init.register(app)
archive.register(app)
memory.register(app)


if __name__ == "__main__":
    from everos.entrypoints.cli.launcher import main

    main()
