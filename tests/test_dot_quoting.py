"""`.save` arguments reach robotcode's dot-command tokenizer unchanged (fix-command-and-hint-bugs, section 2)."""

from __future__ import annotations

import shlex
import shutil
import sys
from pathlib import Path

import pytest

from robotmcp.config import ServerConfig
from robotmcp.runner.session_runner import SessionRunner, format_dot_save_command, quote_dot_arg

VALUES = [
    "It's Saved",
    'Say "hi"',
    """mix 'a' and "b" """.strip(),
    "tests/new suite.robot",
    r"C:\My Tests\login.robot",
    "plain",
    r"C:\Users\dev\a.robot",
    "#not-a-comment",
]


def _local_split(arg: str) -> list[str]:
    """A copy of robotcode's `_split_command_args` settings, so the behaviour stays pinned without robotcode."""
    lex = shlex.shlex(arg, posix=True)
    lex.whitespace_split = True
    lex.escape = ""
    lex.commenters = ""
    return list(lex)


@pytest.mark.parametrize("value", VALUES)
def test_quote_dot_arg_round_trips_through_local_tokenizer(value: str) -> None:
    assert _local_split(quote_dot_arg(value)) == [value]


@pytest.mark.parametrize("value", VALUES)
def test_quote_dot_arg_round_trips_through_robotcode(value: str) -> None:
    try:
        from robotcode.repl.console_interpreter import _split_command_args
    except ImportError:
        pytest.skip("robotcode's tokenizer is not importable")
    assert _split_command_args(quote_dot_arg(value)) == [value]


def test_plain_values_stay_bare() -> None:
    assert quote_dot_arg("tests/a.robot") == "tests/a.robot"
    assert quote_dot_arg(r"C:\x\a.robot") == r"C:\x\a.robot"


def test_save_command_splits_into_its_arguments() -> None:
    cmd = format_dot_save_command(r"C:\My Tests\login.robot", test_name='Say "hi"', append=True)
    assert cmd.startswith(".save ")
    assert _local_split(cmd[len(".save "):]) == ["-a", "-t", 'Say "hi"', r"C:\My Tests\login.robot"]


@pytest.mark.parametrize(
    ("rel_path", "test_name"),
    [("new suite.robot", 'Say "hi"'), ("My Tests/login.robot", "It's Saved")],
)
def test_server_mode_save_writes_spaced_path_and_quoted_name(tmp_path: Path, rel_path: str, test_name: str) -> None:
    if shutil.which("robotcode", path=str(Path(sys.executable).parent)) is None and shutil.which("robotcode") is None:
        pytest.skip("robotcode not available")
    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    start = runner.run_repl("start", root=str(tmp_path))
    assert start.status == "passed" and start.session_id, start.output
    try:
        sent = runner.run_repl("send", session_id=start.session_id, statement="Log    saved", root=str(tmp_path))
        assert sent.status == "passed", sent.output
        saved = runner.run_repl(
            "save", session_id=start.session_id, save_path=str(target), test_name=test_name, root=str(tmp_path)
        )
        assert saved.status == "passed", (saved.output, saved.command)
        text = target.read_text(encoding="utf-8")
        assert test_name in text and "Log    saved" in text
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(tmp_path))
