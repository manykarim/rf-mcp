"""Configuration management for rf-mcp server and CLI."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

logger = logging.getLogger(__name__)


class RootOutsideJail(ValueError):
    """A call's root or a server-side path argument lies outside the startup root of an HTTP server."""

ExecutionMode = Literal["server", "client", "auto"]
ResolvedMode = Literal["server", "client"]
ShellKind = Literal["powershell", "bash"]
TransportKind = Literal["stdio", "http", "sse"]
OutputFiles = Literal["auto", "on", "off"]

# robotcode's own project markers, in its order (robotcode.robot.config.loader.find_project_root).
PROJECT_ROOT_MARKERS = (".robot.toml", "robot.toml", "pyproject.toml", ".git", ".hg")


def default_shell_for_os() -> ShellKind:
    """Return the default shell syntax for the current platform."""
    return "powershell" if sys.platform == "win32" else "bash"


def _has_marker(directory: Path, marker: str) -> bool:
    candidate = directory / marker
    if marker == ".git":
        return candidate.exists()
    if marker == ".hg":
        return candidate.is_dir()
    return candidate.is_file()


def find_project_root(start: Path) -> tuple[Path, str | None]:
    """Return the nearest folder at or above `start` holding a project marker, and that marker.

    Each folder is checked for every marker before its parent, as robotcode does. Without any marker the
    result is `start` itself and `None`.
    """
    resolved = start.expanduser().resolve()
    for directory in (resolved, *resolved.parents):
        for marker in PROJECT_ROOT_MARKERS:
            if _has_marker(directory, marker):
                return directory, marker
    return resolved, None


class ServerConfig(BaseModel):
    """Runtime configuration for the rf-mcp server."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    execution_mode: ExecutionMode = "auto"
    # Pinned by --root / RF_MCP_ROOT. None: each call finds its root (see resolve_root).
    workspace_root: Path | None = None
    profile: str | None = None
    skills_dirs: list[Path] = Field(default_factory=list)
    hints_file: Path | None = None
    otel_endpoint: str | None = None
    otel_service_name: str = "rf-mcp"
    default_shell: ShellKind = Field(default_factory=default_shell_for_os)
    transport: TransportKind = "stdio"
    host: str = "127.0.0.1"
    port: int = 8000
    session_idle_timeout_minutes: int = 15
    session_command_timeout_seconds: int = 60
    max_output_chars: int = 20000
    # Large REPL/debug output saved to files the agent searches (repl-output-files). `auto`: stdio only, where the agent
    # runs on the server's machine. An HTTP server may serve other machines, even on a loopback address behind a
    # proxy, and saved output can hold secrets, so it writes files only with `on`.
    output_files: OutputFiles = "auto"
    # RF_MCP_SKILL_POINTERS=0: no project_skills on first results and no skill links on hints (for comparisons).
    skill_pointers: bool = True
    # Where the official skills come from: `bundled` (the robotframework-plugins package) or a ref of
    # MarketSquare/robotframework-plugins (branch, tag or commit SHA) whose fetched snapshot is served.
    official_skills: str = "bundled"
    # Hours between background fetches of a ref channel; 0 turns the background refresh off.
    official_skills_refresh_hours: float = 24.0
    # HTTP/SSE authentication (see robotmcp.auth). Secrets stay out of repr and logs.
    token: str | None = Field(default=None, repr=False)
    tokens_file: Path | None = None
    jwt_jwks_uri: str | None = None
    jwt_public_key: str | None = Field(default=None, repr=False)
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    jwt_required_scopes: list[str] = Field(default_factory=list)
    identity_claim: str = "sub"
    allow_unauthenticated: bool = False
    allowed_hosts: list[str] = Field(default_factory=list)
    allowed_origins: list[str] = Field(default_factory=list)
    # Client mode: the project folder inside a container named with a tool's `container` argument.
    container_root: str = "/work"

    _jail: Path | None = PrivateAttr(default=None)

    def model_post_init(self, __context: object) -> None:
        if self.confined:
            self._jail = self.startup_root()[0]

    @property
    def confined(self) -> bool:
        """HTTP and SSE servers keep calls inside the startup root; stdio does not (the agent has a shell there)."""
        return self.transport in ("http", "sse")

    @property
    def saves_output_files(self) -> bool:
        """Whether large session output goes to files (see `output_files`)."""
        if self.output_files != "auto":
            return self.output_files == "on"
        return self.transport == "stdio"

    @property
    def has_auth(self) -> bool:
        """Whether any authentication method is configured."""
        return bool(self.token or self.tokens_file or self.jwt_jwks_uri or self.jwt_public_key)

    def jail(self) -> Path:
        """The startup root of a confined server, computed once at start-up."""
        if self._jail is None:
            self._jail = self.startup_root()[0]
        return self._jail

    def check_inside(self, root: Path, value: str | Path, name: str) -> Path:
        """Resolve a server-side path argument against the call's root; on a confined server it must stay inside.

        Symlinks are resolved first, so a link inside the root that points out of it is rejected.
        """
        target = Path(value).expanduser()
        resolved = (target if target.is_absolute() else root / target).resolve()
        if self.confined and resolved != root and root not in resolved.parents:
            raise RootOutsideJail(
                f"`{name}` resolves to {resolved}, which is outside the project root {root}. On an HTTP server, "
                "paths must stay inside the project root."
            )
        return resolved

    def resolved_mode(self, override: str | None = None) -> ResolvedMode:
        """Resolve effective execution mode ('server' or 'client').

        A server started with `--mode client` stays in client mode whatever the call asks for: it only returns
        commands (the tools reject an explicit `target="server"` before this point).
        """
        if self.execution_mode == "client":
            return "client"
        candidate = (override or self.execution_mode).lower()
        if candidate == "server":
            return "server"
        if candidate == "client":
            return "client"
        from robotmcp.runner.environment import own_robotcode_available

        # A global install (uv tool) puts only rf-mcp on PATH; its own robotcode still makes server mode work.
        return "server" if shutil.which("robotcode") is not None or own_robotcode_available() else "client"

    def startup_root(self) -> tuple[Path, str]:
        """Return the root used when a call names none, and how it was found.

        The source is `pinned` (--root / RF_MCP_ROOT), `marker:<name>` (the working directory walked up to a
        project marker) or `cwd` (no marker above the working directory).
        """
        if self.workspace_root is not None:
            return self.workspace_root.expanduser().resolve(), "pinned"
        root, marker = find_project_root(Path.cwd())
        return root, f"marker:{marker}" if marker else "cwd"

    def resolve_root(self, root_override: str | Path | None = None) -> Path:
        """Return the call's root: `root_override`, else the startup root.

        On a confined (HTTP/SSE) server the root must be the startup root or a folder inside it.
        """
        if not self.confined:
            if root_override is not None:
                return Path(root_override).expanduser().resolve()
            return self.startup_root()[0]
        jail = self.jail()
        if root_override is None:
            return jail
        resolved = Path(root_override).expanduser().resolve()
        if resolved != jail and jail not in resolved.parents:
            raise RootOutsideJail(
                f"`root` {resolved} is outside the server's project root {jail}. On an HTTP server, `root` must be "
                "that folder or a folder inside it."
            )
        return resolved

    def resolve_hints_file(self, root_override: str | Path | None = None) -> Path | None:
        """Return configured hints.toml path or workspace .robotframework/hints.toml if present."""
        if self.hints_file is not None:
            candidate = self.hints_file.expanduser().resolve()
            return candidate if candidate.is_file() else None
        try:
            root = self.resolve_root(root_override)
        except RootOutsideJail:
            # A client-mode `root` is a path on the client's machine: use the server's own hints.
            root = self.jail()
        default_path = root / ".robotframework" / "hints.toml"
        return default_path if default_path.is_file() else None

    @classmethod
    def build_arg_parser(cls) -> argparse.ArgumentParser:
        """Build argument parser for rf-mcp server flags."""
        from robotmcp import __version__

        parser = argparse.ArgumentParser(
            prog="rf-mcp",
            description="Robot Framework MCP Server powered by RobotCode CLI and Skills over MCP",
        )
        parser.add_argument(
            "-V",
            "--version",
            action="version",
            version=f"rf-mcp {__version__}",
        )
        parser.add_argument(
            "--mode",
            choices=["server", "client", "auto"],
            default=None,
            help="Execution mode: 'server' (run robotcode on MCP host), 'client' (return shell-safe commands for client agent), or 'auto'.",
        )
        parser.add_argument(
            "-r",
            "--root",
            default=None,
            help="Pin the project root (the folder with robot.toml). Default: each call's root argument, the client's "
            "MCP roots, or the working directory walked up to robot.toml / pyproject.toml / .git.",
        )
        parser.add_argument(
            "-p",
            "--profile",
            default=None,
            help="Default robot.toml profile name.",
        )
        parser.add_argument(
            "--skills-dir",
            action="append",
            dest="skills_dirs",
            default=None,
            help="Additional skill directory path (can be specified multiple times).",
        )
        parser.add_argument(
            "--official-skills",
            default=None,
            help="Official skills: 'bundled' (default) or a ref of MarketSquare/robotframework-plugins "
            "(stable, main, a tag or a commit) whose fetched snapshot is served.",
        )
        parser.add_argument(
            "--hints-file",
            default=None,
            help="Path to custom hints.toml file (defaults to <root>/.robotframework/hints.toml).",
        )
        parser.add_argument(
            "--otel-endpoint",
            default=None,
            help="OpenTelemetry OTLP collector endpoint URL.",
        )
        parser.add_argument(
            "--otel-service-name",
            default=None,
            help="OpenTelemetry service.name attribute (default: rf-mcp).",
        )
        parser.add_argument(
            "--shell",
            choices=["powershell", "bash"],
            default=None,
            help="Default shell syntax for client mode command generation.",
        )
        parser.add_argument(
            "--output-files",
            choices=["auto", "on", "off"],
            default=None,
            help="Save REPL/debug output over 1,500 characters to files under the project's output folder and return "
            "the path (default auto: on for stdio only, where the agent runs on the server's machine). "
            "Env: RF_MCP_OUTPUT_FILES.",
        )
        parser.add_argument(
            "--transport",
            choices=["stdio", "http", "sse"],
            default=None,
            help="MCP transport protocol (default: stdio).",
        )
        parser.add_argument(
            "--host",
            default=None,
            help="HTTP/SSE bind host (default: 127.0.0.1).",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=None,
            help="HTTP/SSE bind port (default: 8000).",
        )
        parser.add_argument(
            "--idle-timeout",
            type=int,
            default=None,
            help="Default idle timeout in minutes for robotcode session (default: 15).",
        )
        parser.add_argument(
            "--timeout",
            type=int,
            default=None,
            help="Default per-command timeout in seconds for robotcode session (default: 60).",
        )
        parser.add_argument(
            "--container-root",
            default=None,
            help="Client mode: the project folder inside the container a tool's `container` argument names "
            "(default: /work; RF_MCP_CONTAINER_ROOT).",
        )
        auth = parser.add_argument_group("HTTP/SSE security")
        auth.add_argument(
            "--token-file",
            default=None,
            help="File holding the shared bearer token (wins over RF_MCP_TOKEN). Identity: 'shared'.",
        )
        auth.add_argument(
            "--tokens-file",
            default=None,
            help="Personal tokens, one line per developer: '<identity> <token>' or '<identity> sha256:<hex>' "
            "(RF_MCP_TOKENS_FILE).",
        )
        auth.add_argument("--jwt-jwks-uri", default=None, help="JWKS URI of the identity provider (RF_MCP_JWT_JWKS_URI).")
        auth.add_argument(
            "--jwt-public-key", default=None, help="PEM public key to check JWTs with instead of a JWKS URI."
        )
        auth.add_argument("--jwt-issuer", default=None, help="Required JWT issuer (RF_MCP_JWT_ISSUER).")
        auth.add_argument("--jwt-audience", default=None, help="Required JWT audience (RF_MCP_JWT_AUDIENCE).")
        auth.add_argument(
            "--jwt-required-scope",
            action="append",
            dest="jwt_required_scopes",
            default=None,
            help="Scope every JWT must carry (repeatable; RF_MCP_JWT_REQUIRED_SCOPES, comma-separated).",
        )
        auth.add_argument(
            "--identity-claim",
            default=None,
            help="JWT claim used as the caller identity (default: sub; RF_MCP_IDENTITY_CLAIM).",
        )
        auth.add_argument(
            "--allow-unauthenticated",
            action="store_true",
            default=None,
            help="Start an executing server on a non-loopback address without authentication, for deployments "
            "where a proxy authenticates (RF_MCP_ALLOW_UNAUTHENTICATED).",
        )
        auth.add_argument(
            "--allowed-host",
            action="append",
            dest="allowed_hosts",
            default=None,
            help="Extra Host header value to accept, such as a service name; '*' turns the Host check off "
            "(repeatable; RF_MCP_ALLOWED_HOSTS, comma-separated).",
        )
        auth.add_argument(
            "--allowed-origin",
            action="append",
            dest="allowed_origins",
            default=None,
            help="Extra browser Origin to accept (repeatable; RF_MCP_ALLOWED_ORIGINS, comma-separated).",
        )
        return parser

    @classmethod
    def from_env_and_args(
        cls,
        argv: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ServerConfig:
        """Load ServerConfig from CLI arguments with environment variable fallbacks."""
        environ = dict(os.environ if env is None else env)
        parser = cls.build_arg_parser()
        ns = parser.parse_args(list(argv) if argv is not None else [])

        mode_raw = ns.mode or environ.get("RF_MCP_MODE", "auto")
        if mode_raw not in ("server", "client", "auto"):
            mode_raw = "auto"

        root_raw = ns.root or environ.get("RF_MCP_ROOT")
        workspace_root = Path(root_raw).expanduser().resolve() if root_raw else None

        profile = ns.profile or environ.get("RF_MCP_PROFILE") or None

        skills_dirs: list[Path] = []
        env_skills = environ.get("RF_MCP_SKILLS_DIR", "")
        if env_skills:
            sep = ";" if ";" in env_skills else os.pathsep
            for item in env_skills.split(sep):
                if item.strip():
                    skills_dirs.append(Path(item.strip()).expanduser().resolve())
        if ns.skills_dirs:
            for item in ns.skills_dirs:
                if item:
                    skills_dirs.append(Path(item).expanduser().resolve())

        hints_raw = ns.hints_file or environ.get("RF_MCP_HINTS_FILE")
        hints_file = Path(hints_raw).expanduser().resolve() if hints_raw else None

        otel_endpoint = (
            ns.otel_endpoint
            or environ.get("RF_MCP_OTEL_ENDPOINT")
            or environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
            or None
        )
        otel_service_name = (
            ns.otel_service_name
            or environ.get("OTEL_SERVICE_NAME")
            or "rf-mcp"
        )

        shell_raw = ns.shell or environ.get("RF_MCP_SHELL")
        default_shell: ShellKind = (
            shell_raw  # type: ignore[assignment]
            if shell_raw in ("powershell", "bash")
            else default_shell_for_os()
        )

        transport_raw = ns.transport or environ.get("RF_MCP_TRANSPORT", "stdio")
        transport: TransportKind = (
            transport_raw  # type: ignore[assignment]
            if transport_raw in ("stdio", "http", "sse")
            else "stdio"
        )

        host = ns.host or environ.get("RF_MCP_HOST", "127.0.0.1")
        output_files_raw = (ns.output_files or environ.get("RF_MCP_OUTPUT_FILES") or "auto").strip().lower()
        output_files: OutputFiles = (
            output_files_raw if output_files_raw in ("auto", "on", "off") else "auto"  # type: ignore[assignment]
        )
        port_raw = ns.port if ns.port is not None else environ.get("RF_MCP_PORT", "8000")
        port = int(port_raw)

        idle_raw = (
            ns.idle_timeout
            if ns.idle_timeout is not None
            else environ.get("RF_MCP_IDLE_TIMEOUT", "15")
        )
        timeout_raw = (
            ns.timeout
            if ns.timeout is not None
            else environ.get("RF_MCP_TIMEOUT", "60")
        )

        token_file_raw = ns.token_file or environ.get("RF_MCP_TOKEN_FILE")
        token: str | None
        if token_file_raw:
            token = _read_secret_file(Path(token_file_raw).expanduser(), "--token-file")
        else:
            token = (environ.get("RF_MCP_TOKEN") or "").strip() or None
        tokens_file_raw = ns.tokens_file or environ.get("RF_MCP_TOKENS_FILE")
        jwt_public_key = ns.jwt_public_key or environ.get("RF_MCP_JWT_PUBLIC_KEY") or None
        allow_unauthenticated = (
            bool(ns.allow_unauthenticated)
            or environ.get("RF_MCP_ALLOW_UNAUTHENTICATED", "").strip().lower() in ("1", "true", "yes", "on")
        )

        return cls(
            execution_mode=mode_raw,  # type: ignore[arg-type]
            workspace_root=workspace_root,
            profile=profile,
            skills_dirs=skills_dirs,
            hints_file=hints_file,
            otel_endpoint=otel_endpoint,
            otel_service_name=otel_service_name,
            default_shell=default_shell,
            transport=transport,
            host=host,
            port=port,
            session_idle_timeout_minutes=int(idle_raw),
            session_command_timeout_seconds=int(timeout_raw),
            output_files=output_files,
            skill_pointers=environ.get("RF_MCP_SKILL_POINTERS", "1").strip().lower() not in ("0", "false", "no", "off"),
            official_skills=(ns.official_skills or environ.get("RF_MCP_OFFICIAL_SKILLS") or "bundled").strip() or "bundled",
            official_skills_refresh_hours=_refresh_hours(environ.get("RF_MCP_OFFICIAL_SKILLS_REFRESH")),
            token=token,
            tokens_file=Path(tokens_file_raw).expanduser().resolve() if tokens_file_raw else None,
            jwt_jwks_uri=ns.jwt_jwks_uri or environ.get("RF_MCP_JWT_JWKS_URI") or None,
            jwt_public_key=jwt_public_key,
            jwt_issuer=ns.jwt_issuer or environ.get("RF_MCP_JWT_ISSUER") or None,
            jwt_audience=ns.jwt_audience or environ.get("RF_MCP_JWT_AUDIENCE") or None,
            jwt_required_scopes=_list_setting(ns.jwt_required_scopes, environ.get("RF_MCP_JWT_REQUIRED_SCOPES")),
            identity_claim=(ns.identity_claim or environ.get("RF_MCP_IDENTITY_CLAIM") or "sub").strip() or "sub",
            allow_unauthenticated=allow_unauthenticated,
            allowed_hosts=_list_setting(ns.allowed_hosts, environ.get("RF_MCP_ALLOWED_HOSTS")),
            allowed_origins=_list_setting(ns.allowed_origins, environ.get("RF_MCP_ALLOWED_ORIGINS")),
            container_root=(ns.container_root or environ.get("RF_MCP_CONTAINER_ROOT") or "/work").strip() or "/work",
        )


def is_loopback(host: str) -> bool:
    """Whether a bind address only accepts local connections (127.0.0.0/8, ::1, localhost)."""
    name = host.strip().strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _list_setting(flags: Sequence[str] | None, env_value: str | None) -> list[str]:
    """Values of a repeatable flag plus a comma-separated environment variable, stripped and without duplicates."""
    values: list[str] = []
    for item in [*(env_value or "").split(","), *(flags or [])]:
        item = item.strip()
        if item and item not in values:
            values.append(item)
    return values


def _read_secret_file(path: Path, option: str) -> str:
    """The stripped content of a secret file; an unreadable or empty file stops the start with a clear message."""
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise SystemExit(f"rf-mcp: cannot read {option} {path}: {exc.strerror or exc}") from exc
    if not value:
        raise SystemExit(f"rf-mcp: {option} {path} is empty")
    return value


def _refresh_hours(raw: str | None, default: float = 24.0) -> float:
    """`RF_MCP_OFFICIAL_SKILLS_REFRESH` in hours; a missing, negative or unparsable value gives the default."""
    if raw is None or not raw.strip():
        return default
    try:
        hours = float(raw)
    except ValueError:
        hours = -1.0
    if hours < 0:
        logger.warning("RF_MCP_OFFICIAL_SKILLS_REFRESH=%r is not a number of hours; using %g", raw, default)
        return default
    return hours
