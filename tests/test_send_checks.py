"""Checks of REPL/debug sends before they run (repl-web-exploration D5)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp.client import Client
from fastmcp.exceptions import ToolError
from robotmcp.config import ServerConfig
from robotmcp.runner.send_checks import REPL_DOT_COMMANDS, check_hash_arguments, check_repl_dot_commands
from robotmcp.server import create_server


@pytest.mark.parametrize("statement", [
    ".kw click", ".k click", ".vars --user", ".v", ".imports", ".doc Browser", ".help", ".save tests/x.robot",
    ".exit", ".quit", "Log    hi", "Import Library    Browser\n.kw New Page", "Log    a\n...    b",
])
def test_known_dot_commands_pass(statement: str) -> None:
    check_repl_dot_commands(statement)


def test_lib_is_refused_with_doc_and_import_suggestions() -> None:
    with pytest.raises(ValueError) as err:
        check_repl_dot_commands(".lib Browser")
    msg = str(err.value)
    assert "nothing was sent" in msg and "`.doc Browser`" in msg and "Import Library    Browser" in msg
    assert ".kw" in msg and ".imports" in msg  # lists the session dot-commands


@pytest.mark.parametrize(("statement", "suggestion"), [
    (".keywords click", "`.kw click`"), (".variables", "`.vars`"), (".libraries", "`.imports`"),
])
def test_common_mistakes_name_the_command(statement: str, suggestion: str) -> None:
    with pytest.raises(ValueError, match=re.escape(suggestion)):
        check_repl_dot_commands(statement)


def test_unknown_and_ambiguous_dot_commands() -> None:
    with pytest.raises(ValueError, match="not a REPL dot-command"):
        check_repl_dot_commands("Log    hi\n.history")
    with pytest.raises(ValueError, match=r"ambiguous: it matches \.debug, \.delete, \.detach"):
        check_repl_dot_commands(".de")


def test_hash_argument_is_refused_with_css_suggestion() -> None:
    with pytest.raises(ValueError) as err:
        check_hash_arguments("Get Element Count    #make")
    msg = str(err.value)
    assert "comment" in msg and "`css=#make`" in msg and "`id=make`" in msg and "\\#make" in msg


@pytest.mark.parametrize("statement", [
    "${n}=    Get Element Count    #make",
    "FOR    ${i}    IN RANGE    2\n    Click    #btn-${i}\nEND",
    "Click\t#login",
])
def test_hash_argument_anywhere_in_a_send(statement: str) -> None:
    with pytest.raises(ValueError, match="starts with `#`"):
        check_hash_arguments(statement)


@pytest.mark.parametrize("statement", [
    "# open the page first",
    "    # indented comment",
    "Get Element Count    css=#make",
    "Log    \\#make",
    "Log    ${x}#y",
    "Log    hi    # a comment after a space",
    "Log    hi #make",  # one space: part of the argument
    ".kw #foo",
])
def test_comments_and_escaped_hashes_pass(statement: str) -> None:
    check_hash_arguments(statement)


def _server(tmp_path: Path, mode: str):
    return create_server(ServerConfig(execution_mode=mode, workspace_root=tmp_path))


@pytest.mark.parametrize(("tool", "args", "match"), [
    ("rf_repl", {"action": "send", "session_id": "repl-1", "statement": ".lib Browser"}, r"\.doc Browser"),
    ("rf_repl", {"action": "send", "session_id": "repl-1", "statement": "Get Element Count    #make"}, "css=#make"),
    ("rf_debug", {"action": "send", "session_id": "dbg-1", "command": "Get Text    #total"}, "css=#total"),
])
@pytest.mark.parametrize("mode", ["server", "client"])
async def test_refused_sends_run_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, args: dict,
                                         match: str, mode: str) -> None:
    from robotmcp.runner import session_runner as sr

    calls: list[object] = []
    monkeypatch.setattr(sr, "run_process", lambda *a, **k: calls.append(a))
    async with Client(_server(tmp_path, mode)) as client:
        with pytest.raises(ToolError, match=match):
            await client.call_tool(tool, args)
        assert calls == []


async def test_known_dot_command_is_sent(tmp_path: Path) -> None:
    async with Client(_server(tmp_path, "client")) as client:
        res = await client.call_tool("rf_repl", {"action": "send", "session_id": "repl-1", "statement": ".kw click"})
    assert res.data["command"][-1] == ".kw click"


def _robotcode() -> str | None:
    return shutil.which("robotcode", path=str(Path(sys.executable).parent)) or shutil.which("robotcode")


@pytest.mark.skipif(_robotcode() is None, reason="needs robotcode")
def test_dot_command_table_matches_robotcode_help(tmp_path: Path) -> None:
    proc = subprocess.run([_robotcode(), "repl"], input=".help\n", capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=tmp_path, timeout=120, check=False)
    entries = re.findall(r"^- `\.(\w+)`(?: \(`\.(\w+)`\))?", proc.stdout, re.M)
    assert entries, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert {name: (alias,) if alias else () for name, alias in entries} == REPL_DOT_COMMANDS
