"""Optional CLI: ``hermes everos [status]`` — is the provider configured and
is EverOS reachable? Read-only; safe to run any time.

Hermes discovers this file itself when ``everos`` is the active memory
provider and calls ``register_cli`` with the ``hermes everos`` subparser. It
imports the file without running the package ``__init__``, so only sibling
modules can be imported here.
"""
from __future__ import annotations

from typing import Any

from .client import EverosClient
from .config import load_config


def run_status(args: Any = None) -> None:
    from hermes_constants import get_hermes_home

    cfg = load_config(str(get_hermes_home()))
    print(f"base_url:  {cfg.base_url}")
    print(f"user_id:   {cfg.user_id or '(unset)'}")
    print(f"agent_id:  {cfg.agent_id}")
    try:
        EverosClient(cfg.base_url).health(timeout_s=3.0)
        print("everos:    healthy")
    except Exception as err:
        print(f"everos:    unreachable ({err})")


def setup_cli(parser: Any) -> None:
    """Add arguments/sub-subcommands to the ``hermes everos`` subparser; a bare
    ``hermes everos`` shows status."""
    sub = parser.add_subparsers(dest="everos_cmd")
    status = sub.add_parser("status", help="show config and EverOS health")
    status.set_defaults(func=run_status)
    parser.set_defaults(func=run_status)


register_cli = setup_cli  # the name Hermes's memory-provider CLI discovery calls
