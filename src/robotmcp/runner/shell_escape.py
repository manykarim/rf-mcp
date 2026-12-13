"""Shell-safe quoting and command synthesis for PowerShell and Bash."""

from __future__ import annotations

import os
import re
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Mapping, Sequence

from robotmcp.config import ShellKind

AGENT_ENV_VARS: dict[str, str] = {
    "ROBOTCODE_FORCE_AI_AGENT": "1",
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
}

_SAFE_BARE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:\\-]+$")

# --- client-mode commands for a running container ----------------------------------------------------------------

CONTAINER_CLIS: dict[str, tuple[str, ...]] = {
    "docker": ("docker",),
    "podman": ("podman",),
    # Docker in WSL from Windows: `--exec` skips the Linux shell, which would expand `${x}` in the arguments.
    "wsl-docker": ("wsl", "--exec", "docker"),
}
_CONTAINER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class ContainerTarget:
    """A running container that client-mode commands `exec` into, and the project folder inside it."""

    cli: tuple[str, ...]
    name: str
    workdir: str


def parse_container(value: str, workdir: str) -> ContainerTarget:
    """Parse `[docker:|podman:|wsl-docker:]<name>`; the name must be a plain container name (no options, no spaces)."""
    cli_name, _, name = value.rpartition(":") if ":" in value else ("docker", "", value)
    if cli_name not in CONTAINER_CLIS:
        raise ValueError(f"`container` {value!r}: the prefix must be one of {', '.join(CONTAINER_CLIS)}.")
    if not _CONTAINER_NAME_RE.match(name):
        raise ValueError(f"`container` {value!r}: a container name has letters, digits and . _ - only.")
    return ContainerTarget(CONTAINER_CLIS[cli_name], name, workdir)


# Set for one tool call by the ContainerTargets middleware; client-mode commands then run in that container.
CURRENT_CONTAINER: ContextVar[ContainerTarget | None] = ContextVar("rf_mcp_container", default=None)


def _container_argv(target: ContainerTarget, args: Sequence[str], *, interactive: bool) -> list[str]:
    """`<cli> exec [-i] -e ... -w <workdir> <name> <args>`: the environment goes to the container, not the shell."""
    env = [x for key, value in AGENT_ENV_VARS.items() for x in ("-e", f"{key}={value}")]
    return [*target.cli, "exec", *(["-i"] if interactive else []), *env, "-w", target.workdir, target.name, *args]


def build_agent_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return environment dictionary with RobotCode AI-agent and UTF-8 invariants enforced."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(AGENT_ENV_VARS)
    return env


def quote_powershell_arg(arg: str) -> str:
    """Single-quote a CLI argument for PowerShell so `${var}` and special chars are never expanded."""
    if not arg:
        return "''"
    if "\n" in arg or "\r" in arg:
        lines = arg.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        escaped_lines = ["'" + line.replace("'", "''") + "'" for line in lines]
        return "(" + " + [char]10 + ".join(escaped_lines) + ")"
    if _SAFE_BARE_TOKEN_RE.match(arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def quote_bash_arg(arg: str) -> str:
    """Single-quote a CLI argument for Bash/sh so `${var}` and special chars are never expanded."""
    if not arg:
        return "''"
    if _SAFE_BARE_TOKEN_RE.match(arg) and "\\" not in arg:
        return arg
    return "'" + arg.replace("'", "'\\''") + "'"


def format_cli_command(
    args: Sequence[str],
    *,
    shell: ShellKind = "powershell",
    stdin_lines: Sequence[str] | None = None,
    include_env: bool = True,
    container: ContainerTarget | None = None,
) -> str:
    """Format a shell-safe command string for PowerShell or Bash.

    Protects Robot Framework `${var}`, `@{list}`, and `&{dict}` syntax from shell interpolation
    and configures UTF-8 output encoding without BOM corruption. With a container (given, or set for the tool call),
    the command runs through `exec` in it and the environment is passed as `-e` options instead.
    """
    target = container or CURRENT_CONTAINER.get()
    if target is not None and args:
        args = _container_argv(target, args, interactive=bool(stdin_lines))
        include_env = False
    if shell == "powershell":
        env_prefix = (
            '$env:ROBOTCODE_FORCE_AI_AGENT="1"; '
            '$env:PYTHONUTF8="1"; '
            '$env:PYTHONIOENCODING="utf-8"; '
            if include_env
            else ""
        )
        cmd_str = " ".join(quote_powershell_arg(str(a)) for a in args)
        if stdin_lines:
            quoted_lines = ", ".join(
                "'" + line.replace("'", "''") + "'" for line in stdin_lines
            )
            return (
                f"{env_prefix}[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
                f"@({quoted_lines}) -join [char]10 | {cmd_str}"
            )
        return f"{env_prefix}{cmd_str}"

    env_prefix_bash = (
        "ROBOTCODE_FORCE_AI_AGENT=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 "
        if include_env
        else ""
    )
    cmd_str_bash = " ".join(quote_bash_arg(str(a)) for a in args)
    if stdin_lines:
        escaped_printf = "\\n".join(
            line.replace("\\", "\\\\").replace("'", "'\\''").replace("%", "%%")
            for line in stdin_lines
        )
        return f"printf '{escaped_printf}\\n' | {env_prefix_bash}{cmd_str_bash}"
    return f"{env_prefix_bash}{cmd_str_bash}"


def format_cli_batch(commands: Sequence[Sequence[str]], *, shell: ShellKind = "powershell") -> str:
    """Chain several commands with ` && ` so the chain stops at the first failing command.

    PowerShell 7 rejects an `$env:X=...` assignment after `&&`, so the environment is set once in front of the
    chain and the commands follow bare. In bash each command keeps its own `VAR=1` prefix, which already parses.
    """
    if CURRENT_CONTAINER.get() is not None:  # each command carries its environment as `exec -e` options
        return " && ".join(format_cli_command(c, shell=shell) for c in commands)
    if shell == "powershell":
        prefix = format_cli_command([], shell="powershell")  # just the environment assignments
        return prefix + " && ".join(format_cli_command(c, shell="powershell", include_env=False) for c in commands)
    return " && ".join(format_cli_command(c, shell="bash") for c in commands)
