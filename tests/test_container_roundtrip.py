"""Client-mode REPL commands for a running container, executed for real (central-client-mode 4.4).

Skipped without Docker. On Windows, Docker in WSL is used through `wsl-docker:` when no `docker` is on PATH, and the
commands run in PowerShell 7 (Git Bash would rewrite `-w /work` into a Windows path). The container installs
robotcode at start, so the test also needs network access; it is skipped when that fails.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
import uuid

import pytest
from fastmcp.client import Client

from robotmcp.config import ServerConfig
from robotmcp.runner.environment import MIN_ROBOTCODE
from robotmcp.server import create_server

IMAGE = "python:3.12-slim"


def _run(argv: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          check=False)


def _engine() -> tuple[list[str], str] | None:
    """(CLI argv prefix, `container` prefix) of an available Docker, or None."""
    if shutil.which("docker") and _run(["docker", "version"], 30).returncode == 0:
        return ["docker"], "docker"
    if sys.platform == "win32" and shutil.which("wsl"):
        try:
            if _run(["wsl", "--exec", "docker", "version"], 60).returncode == 0:
                return ["wsl", "--exec", "docker"], "wsl-docker"
        except (OSError, subprocess.TimeoutExpired):
            return None
    return None


def _shell() -> list[str] | None:
    if sys.platform == "win32":
        pwsh = shutil.which("pwsh")
        return [pwsh, "-NoProfile", "-NonInteractive", "-Command"] if pwsh else None
    bash = shutil.which("bash")
    return [bash, "-c"] if bash else None


def test_repl_session_survives_across_docker_exec() -> None:
    engine, shell = _engine(), _shell()
    if engine is None or shell is None:
        pytest.skip("no Docker (or no shell to run the commands in)")
    cli, prefix = engine
    name = f"rfmcp-test-{uuid.uuid4().hex[:8]}"
    install = f"pip install -q 'robotcode[all]=={MIN_ROBOTCODE}' && mkdir -p /work && sleep 900"
    started = _run([*cli, "run", "-d", "--name", name, IMAGE, "sh", "-c", install], 300)
    if started.returncode != 0:
        pytest.skip(f"could not start {IMAGE}: {started.stderr.strip()[:200]}")
    try:
        deadline = time.monotonic() + 300
        while _run([*cli, "exec", name, "robotcode", "--version"], 60).returncode != 0:
            state = _run([*cli, "inspect", "-f", "{{.State.Running}}", name], 30).stdout.strip()
            if state != "true" or time.monotonic() > deadline:
                pytest.skip("robotcode could not be installed in the container (network?)")
            time.sleep(3)

        shell_kind = "powershell" if sys.platform == "win32" else "bash"
        cfg = ServerConfig(execution_mode="client", default_shell=shell_kind)

        async def commands() -> dict[str, str]:
            async with Client(create_server(cfg)) as client:
                target = {"container": f"{prefix}:{name}"}
                start = (await client.call_tool("rf_repl", {"action": "start", **target})).data["shell_command"]
                return {"start": start, "target": json.dumps(target)}

        cmds = asyncio.run(commands())
        out = _run([*shell, cmds["start"]])
        assert out.returncode == 0, out.stdout + out.stderr
        sid = json.loads(out.stdout)["id"]

        async def session_commands() -> list[str]:
            async with Client(create_server(cfg)) as client:
                target = json.loads(cmds["target"])
                calls = [
                    {"action": "send", "session_id": sid, "statement": "${x}=    Evaluate    secrets.token_hex(4)    modules=secrets"},
                    {"action": "send", "session_id": sid, "statement": "${y}=    Evaluate    '${x}'[::-1]"},
                    {"action": "stop", "session_id": sid},
                ]
                return [(await client.call_tool("rf_repl", {**c, **target})).data["shell_command"] for c in calls]

        send_x, send_y, stop = asyncio.run(session_commands())
        x_out, y_out = _run([*shell, send_x]), _run([*shell, send_y])
        _run([*shell, stop])
        x = re.search(r"\$\{x\} = ([0-9a-f]{8})", x_out.stdout)
        y = re.search(r"\$\{y\} = ([0-9a-f]{8})", y_out.stdout)
        assert x and y, (x_out.stdout, x_out.stderr, y_out.stdout, y_out.stderr)
        assert y.group(1) == x.group(1)[::-1]
    finally:
        _run([*cli, "rm", "-f", name], 120)
