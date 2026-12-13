"""CLI entry point for `rf-mcp` / `robotmcp`."""

from __future__ import annotations

import ipaddress
import sys
from typing import Sequence

from robotmcp.auth import TokensFileError
from robotmcp.config import ServerConfig
from robotmcp.onboarding.cli import run_onboarding_cli
from robotmcp.server import create_server
from robotmcp.skills.official import start_background_refresh
from robotmcp.telemetry import configure_otel

ONBOARDING_SUBCOMMANDS = {"doctor", "init", "sync-skills", "update-skills"}


def is_loopback(host: str) -> bool:
    """Whether a bind address only accepts local connections (127.0.0.0/8, ::1, localhost)."""
    name = host.strip().strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def startup_refusal(config: ServerConfig) -> str | None:
    """Why an HTTP/SSE server must not start, or None.

    A server that can run robotcode (mode `server` or `auto`) on a non-loopback address needs authentication or the
    explicit `--allow-unauthenticated`. A `--mode client` server only returns commands, so it may start without.
    """
    if config.transport not in ("http", "sse") or is_loopback(config.host):
        return None
    if config.execution_mode == "client" or config.has_auth or config.allow_unauthenticated:
        return None
    return (
        f"rf-mcp: refusing to listen on {config.host}:{config.port} without authentication: anyone who can reach "
        "this port could run code on this host through a .robot file.\n"
        "Set RF_MCP_TOKEN (or --token-file) for a shared token, --tokens-file for personal tokens, or "
        "--jwt-jwks-uri/--jwt-public-key with --jwt-issuer and --jwt-audience for single sign-on. Behind a proxy "
        "that authenticates, start with --allow-unauthenticated."
    )


def startup_warnings(config: ServerConfig) -> list[str]:
    """Warnings logged at the start of an HTTP/SSE server."""
    if config.transport not in ("http", "sse") or is_loopback(config.host) or config.has_auth:
        return []
    if config.execution_mode == "client":
        return [
            f"rf-mcp: client-mode server on {config.host}:{config.port} without authentication: all callers share "
            "the identity 'anonymous', so state kept per developer is shared."
        ]
    if config.allow_unauthenticated:
        return [
            f"rf-mcp: --allow-unauthenticated: anyone who can reach {config.host}:{config.port} can run code on this "
            "host. Only use it behind a proxy that authenticates."
        ]
    return []


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `rf-mcp` server and onboarding subcommands."""
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] in ONBOARDING_SUBCOMMANDS:
        return run_onboarding_cli(args)

    config = ServerConfig.from_env_and_args(argv=args)
    refusal = startup_refusal(config)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    for warning in startup_warnings(config):
        print(warning, file=sys.stderr)
    configure_otel(
        endpoint=config.otel_endpoint,
        service_name=config.otel_service_name,
    )
    try:
        server = create_server(config)
    except TokensFileError as exc:
        print(f"rf-mcp: {exc}", file=sys.stderr)
        return 2
    # A ref channel is fetched in the background when due; the snapshot is served from the next start.
    start_background_refresh(config.official_skills, config.official_skills_refresh_hours)

    if config.transport == "stdio":
        server.run(transport="stdio", show_banner=False)
    else:
        # Strict Host/Origin checks: loopback names and the bind address, plus the configured ones.
        server.run(
            transport=config.transport,
            host=config.host,
            port=config.port,
            show_banner=False,
            host_origin_protection=True,
            allowed_hosts=config.allowed_hosts,
            allowed_origins=config.allowed_origins,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
