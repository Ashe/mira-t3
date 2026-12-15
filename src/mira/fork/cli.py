"""CLI commands for the T3 Code backend and the Mira MCP server (fork feature).

Registered onto `mira.cli.main` so upstream's cli.py only carries one hook.
"""

from __future__ import annotations

import asyncio
import json

import click

from mira.config import load_config
from mira.exceptions import MiraError


@click.command("t3-auth")
@click.option(
    "--endpoint",
    envvar="MIRA_T3CODE_ENDPOINT",
    default="http://127.0.0.1:3773/mcp",
    show_default=True,
    help="T3 Code server origin or /mcp URL.",
)
@click.option(
    "--approval-code",
    default=None,
    help="Optional one-time T3 Code approval code (e.g. AUTO-... or EDITS-...) for headless setup.",
)
@click.option(
    "--access",
    type=click.Choice(
        ["read-only", "approval-required", "auto-accept-edits", "auto", "full-access"]
    ),
    default="auto",
    show_default=True,
    help="Requested MCP client access ceiling when using --approval-code.",
)
@click.option(
    "--token-file",
    default=None,
    help="Write the issued mcp-client Bearer token to this file with 0600 permissions.",
)
def t3_auth(
    endpoint: str,
    approval_code: str | None,
    access: str,
    token_file: str | None,
) -> None:
    """Authorize Mira as a least-privilege MCP OAuth 2.1 client of T3 Code."""
    from mira.llm.t3code.oauth import (
        authorize_interactive,
        authorize_with_approval_code,
        write_token_file,
    )

    try:
        if approval_code:
            result = asyncio.run(
                authorize_with_approval_code(endpoint, approval_code=approval_code, access=access)
            )
        else:
            result = asyncio.run(
                authorize_interactive(
                    endpoint,
                    on_authorize_url=lambda url: click.echo(
                        f"Open this URL in your browser to approve Mira in T3 Code:\n  {url}\n"
                    ),
                )
            )
    except Exception as exc:
        raise click.ClickException(f"T3 Code OAuth failed: {exc}") from None

    if token_file:
        try:
            saved = write_token_file(token_file, result.access_token)
        except OSError as exc:
            raise click.ClickException(
                f"Authorized, but could not save the token to {token_file}: {exc.strerror or exc}"
            ) from None
        click.echo(f"Saved T3 Code MCP OAuth token (0600) to {saved}")
    else:
        click.echo("Authorization succeeded. Export this token for Mira:")
        click.echo(f"export MIRA_T3CODE_TOKEN={result.access_token}")


@click.command("t3-status")
@click.option("--config", "config_path", default=None, help="Path to mira.yaml")
@click.option("--endpoint", envvar="MIRA_T3CODE_ENDPOINT", default=None, help="T3 Code /mcp URL")
@click.option("--search", default=None, help="Optional model search filter (e.g. opencode, claude)")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON")
def t3_status(
    config_path: str | None,
    endpoint: str | None,
    search: str | None,
    as_json: bool,
) -> None:
    """Inspect T3 Code MCP connectivity, discovered providers, models, and options."""
    from mira.llm.t3code.provider import T3CodeProvider

    overrides: dict[str, object] = {"llm.provider": "t3code"}
    if endpoint:
        overrides["llm.t3code.endpoint"] = endpoint
    try:
        cfg = load_config(
            config_path=config_path,
            overrides=overrides,
            trust_execution_settings=config_path is not None,  # cwd .mira.yaml is untrusted
            use_dashboard=False,
        )
    except MiraError as exc:
        raise click.ClickException(str(exc)) from None
    provider = T3CodeProvider(cfg.llm)

    async def _probe() -> dict[str, object]:
        async with provider._make_client() as client:
            env_info = await client.get_environment(environment_id=cfg.llm.t3code.environment_id)
            snap = await client.discover_capabilities(
                search=search, environment_id=cfg.llm.t3code.environment_id
            )
        return {
            "connected": True,
            "endpoint": cfg.llm.t3code.endpoint,
            "environment": env_info,
            "runtime_mode_ceiling": snap.runtime_mode,
            "interaction_mode_ceiling": snap.interaction_mode,
            "providers": [
                {
                    "id": p.provider_instance_id,
                    "driver": p.driver_kind,
                    "display_name": p.display_name,
                    "available": p.available,
                    "constraints": list(p.constraints),
                    "runtime_modes": list(p.supported_runtime_modes()),
                    "omitted_models": p.omitted_models,
                    "models": [
                        {
                            "id": m.id,
                            "label": m.display_label,
                            "options": [
                                {"id": o.id, "values": list(o.values), "default": o.default}
                                for o in m.options
                            ],
                        }
                        for m in p.models
                    ],
                }
                for p in snap.providers
            ],
        }

    try:
        info = asyncio.run(_probe())
    except Exception as exc:
        raise click.ClickException(f"Could not connect to T3 Code: {exc}") from None

    if as_json:
        click.echo(json.dumps(info, indent=2))
        return

    click.echo(f"T3 Code endpoint: {info['endpoint']}")
    click.echo(f"Mode ceiling: {info['runtime_mode_ceiling']}/{info['interaction_mode_ceiling']}")
    for p in info["providers"]:  # type: ignore[union-attr]
        status = "available" if p["available"] else f"unavailable ({', '.join(p['constraints'])})"
        click.echo(f"\n- {p['display_name']} ({p['id']}) [{status}]")
        for m in p["models"]:
            opts = ", ".join(o["id"] for o in m["options"])
            opt_suffix = f" [options: {opts}]" if opts else ""
            click.echo(f"    • {p['id']}::{m['id']} ({m['label']}){opt_suffix}")
        if p["omitted_models"]:
            click.echo(f"    … +{p['omitted_models']} more (use --search to inspect)")


@click.command("mcp")
@click.option(
    "--url",
    envvar="MIRA_URL",
    default="http://127.0.0.1:8000",
    show_default=True,
    help="Base URL of the running Mira server.",
)
@click.option(
    "--username",
    envvar="MIRA_MCP_USERNAME",
    default="admin",
    show_default=True,
    help="Mira dashboard username.",
)
@click.option(
    "--password-file",
    envvar="MIRA_MCP_PASSWORD_FILE",
    default=None,
    help="Path to a file containing the Mira dashboard password.",
)
def mcp_serve(url: str, username: str, password_file: str | None) -> None:
    """Run Mira's stdio MCP server for managing Mira from T3 Code or other MCP clients."""
    from mira.mcp.server import run_stdio_server

    try:
        asyncio.run(
            run_stdio_server(
                base_url=url,
                username=username,
                password_file=password_file,
            )
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None


FORK_COMMANDS = [t3_auth, t3_status, mcp_serve]
