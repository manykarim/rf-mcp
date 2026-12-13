"""Checks every `rf_*` call passes before it reaches the tool.

- A `--mode client` server only returns commands: an explicit `target="server"` is refused.
- On HTTP and SSE in server mode, the call's root and its server-side path arguments must stay inside the startup
  root (`ServerConfig.resolve_root` / `check_inside`). Client-mode paths belong to the client and are not checked.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware, MiddlewareContext

from robotmcp.config import RootOutsideJail, ServerConfig
from robotmcp.runner.shell_escape import CURRENT_CONTAINER, parse_container

CLIENT_LOCK_MESSAGE = (
    "This rf-mcp server runs in client mode: it only returns commands and never runs robotcode itself. Call the "
    "tool without target='server' and run the returned `shell_command` in your own shell."
)

# A file breakpoint `file.robot:12`; a breakpoint without `:<line>` is a keyword name.
_FILE_BREAKPOINT = re.compile(r"^(?P<file>.+):(?P<line>\d+)$")

# Tool -> server-side path arguments. Each value is a str or a list of str.
PATH_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "rf_discover": ("paths",),
    "rf_analyze": ("paths",),
    "rf_run": ("paths", "outputdir", "output", "rerunfailed"),
    "rf_results": ("output_path", "baseline", "merge_inputs", "extract_dir"),
    "rf_repl": ("save_path", "source", "variable_files"),
    "rf_debug": ("paths", "breakpoints"),
    "rf_doc": ("library",),
}


def _path_values(tool: str, name: str, value: Any) -> list[str]:
    """The values of a path argument that name files; keyword breakpoints and library names are skipped."""
    items = value if isinstance(value, list) else [value]
    values: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item:
            continue
        if tool == "rf_debug" and name == "breakpoints":
            match = _FILE_BREAKPOINT.match(item)
            if not match:
                continue
            item = match.group("file")
        if tool == "rf_doc" and not item.lower().endswith((".py", ".resource", ".robot")):
            continue  # a library name such as Browser, not a path
        values.append(item)
    return values


class ToolGuards(Middleware):
    """Refuse server execution on a client-mode server and keep HTTP server-mode calls inside the root."""

    def __init__(self, config: ServerConfig) -> None:
        self._config = config

    def check(self, tool: str, args: dict[str, Any]) -> None:
        cfg = self._config
        target = args.get("target")
        if cfg.execution_mode == "client" and isinstance(target, str) and target.lower() == "server":
            raise ToolError(CLIENT_LOCK_MESSAGE)
        if not cfg.confined or cfg.resolved_mode(target) != "server":
            return
        root = cfg.resolve_root(args.get("root"))
        for name in PATH_ARGUMENTS.get(tool, ()):
            for value in _path_values(tool, name, args.get(name)):
                cfg.check_inside(root, value, name)

    async def on_call_tool(self, context: MiddlewareContext, call_next: Callable) -> Any:
        name = getattr(context.message, "name", "") or ""
        args = getattr(context.message, "arguments", None)
        try:
            if name.startswith("rf_") and isinstance(args, dict):
                self.check(name, args)
            return await call_next(context)
        except RootOutsideJail as exc:
            raise ToolError(str(exc)) from exc


CONTAINER_TOOLS = ("rf_discover", "rf_analyze", "rf_doc", "rf_run", "rf_results", "rf_repl", "rf_debug")


class ContainerTargets(Middleware):
    """Run a client-mode call's commands in a running container (the tool's `container` argument).

    `root` then names the project folder inside the container (default `--container-root`) and is not passed to
    robotcode as `-r`; robotcode finds the project from that working folder.
    """

    def __init__(self, config: ServerConfig) -> None:
        self._config = config

    async def on_call_tool(self, context: MiddlewareContext, call_next: Callable) -> Any:
        name = getattr(context.message, "name", "") or ""
        args = getattr(context.message, "arguments", None)
        if not isinstance(args, dict) or name not in CONTAINER_TOOLS or not args.get("container"):
            return await call_next(context)
        value = args["container"]
        if self._config.resolved_mode(args.get("target")) != "client":
            raise ToolError(
                "`container` applies to client mode only: this server runs robotcode itself. Drop `container`."
            )
        try:
            target = parse_container(str(value), str(args.get("root") or self._config.container_root))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        args["root"] = None
        token = CURRENT_CONTAINER.set(target)
        try:
            return await call_next(context)
        finally:
            CURRENT_CONTAINER.reset(token)


def jail_roots(config: ServerConfig, roots: list[Path]) -> list[Path]:
    """The client's MCP roots a confined server may use: those inside its startup root."""
    if not config.confined:
        return roots
    jail = config.jail()
    kept = []
    for root in roots:
        resolved = root.resolve()
        if resolved == jail or jail in resolved.parents:
            kept.append(root)
    return kept
