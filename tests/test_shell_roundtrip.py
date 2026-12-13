"""Execute synthesized client-mode commands in real shells (PowerShell 7 and bash).

Each case runs `session start repl`, a `send` with `${items}`, a multi-line FOR block and
`.save -t "It's Saved"` exactly as `rf_repl` returns them in client mode. A shell that is not
installed is skipped. Windows PowerShell 5.1 is not covered: its native-argument quoting differs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from robotmcp.config import ServerConfig
from robotmcp.runner.session_runner import SessionRunner
from robotmcp.runner.shell_escape import format_cli_command, parse_container


def _bash() -> str | None:
    if sys.platform == "win32":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            return str(git_bash)
        found = shutil.which("bash")
        # WSL's System32 bash runs Linux, not this environment
        return found if found and "system32" not in found.lower() else None
    return shutil.which("bash")


SHELLS = {
    "powershell": lambda: [p, "-NoProfile", "-NonInteractive", "-Command"] if (p := shutil.which("pwsh")) else None,
    "bash": lambda: [b, "-c"] if (b := _bash()) else None,
}


def _env() -> dict[str, str]:
    """The test interpreter's Scripts/bin folder first on PATH, so the shells find this venv's robotcode."""
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def _run(shell_argv: list[str], command: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*shell_argv, command],
        cwd=cwd,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_client_session_commands_round_trip(shell: str, tmp_path: Path) -> None:
    shell_argv = SHELLS[shell]()
    if shell_argv is None:
        pytest.skip(f"{shell} is not installed")
    exe_dir = Path(sys.executable).parent
    if shutil.which("robotcode", path=str(exe_dir)) is None and shutil.which("robotcode") is None:
        pytest.skip("robotcode not on PATH")

    runner = SessionRunner(
        ServerConfig(execution_mode="client", workspace_root=tmp_path, default_shell=shell)
    )
    root = tmp_path.as_posix() if shell == "bash" else str(tmp_path)

    start = _run(shell_argv, runner.run_repl("start", root=root).shell_command or "", tmp_path)
    assert start.returncode == 0, start.stdout + start.stderr
    sid = json.loads(start.stdout)["id"]
    try:
        steps = [
            "${items}=    Create List    alpha    beta",
            "FOR    ${item}    IN    @{items}\n    Log    ${item}\nEND",
            "Should Be Equal    ${items}[1]    beta",
        ]
        for step in steps:
            res = runner.run_repl("send", session_id=sid, statement=step, root=root)
            out = _run(shell_argv, res.shell_command or "", tmp_path)
            assert out.returncode == 0, (step, out.stdout, out.stderr)
            assert json.loads(out.stdout)["status"] == "passed", out.stdout

        saved = tmp_path / "saved.robot"
        save = runner.run_repl(
            "save", session_id=sid, save_path=saved.as_posix(), test_name="It's Saved", root=root
        )
        out = _run(shell_argv, save.shell_command or "", tmp_path)
        assert out.returncode == 0, out.stdout + out.stderr
        text = saved.read_text(encoding="utf-8")
        assert "It's Saved" in text
        assert "${items}=    Create List    alpha    beta" in text
        assert "FOR    ${item}    IN    @{items}" in text
        assert "Should Be Equal    ${items}[1]    beta" in text

        # a path with a space and a test name with double quotes reach robotcode's tokenizer unchanged
        spaced = tmp_path / "saved two.robot"
        save2 = runner.run_repl("save", session_id=sid, save_path=spaced.as_posix(), test_name='Say "hi"', root=root)
        out = _run(shell_argv, save2.shell_command or "", tmp_path)
        assert out.returncode == 0, (save2.shell_command, out.stdout, out.stderr)
        assert "Say \"hi\"" in spaced.read_text(encoding="utf-8")
    finally:
        stop = runner.run_repl("stop", session_id=sid, root=root)
        _run(shell_argv, stop.shell_command or "", tmp_path)


@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_client_batched_sends_chain_and_stop_at_failure(shell: str, tmp_path: Path) -> None:
    """A multi-part client-mode send is one command that both shells parse; the chain stops at a failing part."""
    shell_argv = SHELLS[shell]()
    if shell_argv is None:
        pytest.skip(f"{shell} is not installed")
    if shutil.which("robotcode", path=str(Path(sys.executable).parent)) is None and shutil.which("robotcode") is None:
        pytest.skip("robotcode not on PATH")

    runner = SessionRunner(ServerConfig(execution_mode="client", workspace_root=tmp_path, default_shell=shell))
    root = tmp_path.as_posix() if shell == "bash" else str(tmp_path)
    start = _run(shell_argv, runner.run_repl("start", root=root).shell_command or "", tmp_path)
    assert start.returncode == 0, start.stdout + start.stderr
    sid = json.loads(start.stdout)["id"]
    try:
        ok = runner.run_repl(
            "send", session_id=sid, statement="${marker}=    Set Variable    m-4711\n.vars --user", root=root
        )
        out = _run(shell_argv, ok.shell_command or "", tmp_path)
        assert out.returncode == 0, (ok.shell_command, out.stdout, out.stderr)
        assert "m-4711" in out.stdout and out.stdout.count('"status"') == 2, out.stdout

        failing = runner.run_repl("send", session_id=sid, statement="Fail    boom-1\n.vars --user", root=root)
        out = _run(shell_argv, failing.shell_command or "", tmp_path)
        assert out.returncode != 0, out.stdout
        assert "boom-1" in out.stdout and out.stdout.count('"status"') == 1, out.stdout  # .vars did not run
    finally:
        stop = runner.run_repl("stop", session_id=sid, root=root)
        _run(shell_argv, stop.shell_command or "", tmp_path)



# --- central-client-mode 4.2: commands for a running container ----------------------------------


@pytest.mark.parametrize(
    ("value", "prefix"),
    [("rf-shop", "docker exec"), ("docker:rf-shop", "docker exec"), ("podman:rf-shop", "podman exec"),
     ("wsl-docker:rf-shop", "wsl --exec docker exec")],
)
@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_container_command_forms(value: str, prefix: str, shell: str) -> None:
    cmd = format_cli_command(
        ["robotcode", "-f", "json", "session", "send", "r1", "${x}=  Evaluate  1"], shell=shell,
        container=parse_container(value, "/work"),
    )
    assert cmd.startswith(prefix + " ")
    assert "-w /work rf-shop robotcode" in cmd
    assert "'ROBOTCODE_FORCE_AI_AGENT=1'" in cmd and "'PYTHONIOENCODING=utf-8'" in cmd
    assert "'${x}=  Evaluate  1'" in cmd  # single-quoted for the client shell; exec passes argv without a shell
    assert "$env:" not in cmd and not cmd.startswith("ROBOTCODE_FORCE_AI_AGENT")  # no client-shell environment


@pytest.mark.parametrize("shell", ["powershell", "bash"])
def test_container_debug_fallback_pipes_into_exec_i(shell: str) -> None:
    cmd = format_cli_command(["robotcode", "robot-debug", "--plain"], shell=shell,
                             stdin_lines=[".where", ".abort"], container=parse_container("rf-shop", "/work"))
    assert "| docker exec -i -e" in cmd and ".where" in cmd


@pytest.mark.parametrize("bad", ["x y", "--rm", "evil:x", "a;b", "", "rf shop"])
def test_invalid_container_names_are_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="container"):
        parse_container(bad, "/work")
