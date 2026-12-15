"""Saved session output files (repl-output-files, design D2-D6)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastmcp.client import Client

from robotmcp.config import ServerConfig
from robotmcp.runner.concise import can_name, cut_values, last_echo_index
from robotmcp.runner.output_files import (
    KEEP_FILES,
    SessionFiles,
    describe,
    head,
    remove_all,
    searchable,
    sniff,
    strip_helper_lines,
    sweep,
)
from robotmcp.runner.session_runner import SessionRunner, _dot_save_path
from robotmcp.server import create_server
from tests.web_env import missing_browser, require_web_python, wait_http


@pytest.mark.parametrize(("text", "expected"), [
    ("<!DOCTYPE html><html><head></head><body></body></html>", ("html", ".html")),
    ('<html lang="en">\n<body><div id="x"></div></body></html>', ("html", ".html")),
    ('<?xml version="1.0" encoding="UTF-8"?><hierarchy rotation="0"></hierarchy>', ("xml", ".xml")),
    ('<hierarchy index="0"><android.widget.FrameLayout/></hierarchy>', ("xml", ".xml")),
    (json.dumps([{"id": 1}, {"id": 2}], indent=2), ("json", ".json")),
    ("[not json", ("text", ".txt")),
    ("plain text\nsecond line", ("text", ".txt")),
    ("<b>bold</b> is no page", ("text", ".txt")),
])
def test_sniff(text: str, expected: tuple[str, str]) -> None:
    assert sniff(text) == expected


def test_minified_html_gets_one_tag_per_line() -> None:
    page = "<html><body>" + "".join(f'<div id="item-{i}" class="c">Item {i}</div>' for i in range(1000)) + "</body></html>"
    assert len(page) > 40_000 and "\n" not in page
    text = searchable(page, ".html")
    hits = [line for line in text.split("\n") if 'id="item-417"' in line]
    assert hits == ['<div id="item-417" class="c">Item 417</div>']
    assert searchable(page, ".txt") == page  # only HTML and XML
    short = "<html>\n<body><p>a</p></body>\n</html>"
    assert searchable(short, ".html") == short  # no long line: unchanged


def test_head_and_describe(tmp_path: Path) -> None:
    text = "\n".join(f"line {i:04d} " + "x" * 40 for i in range(100))
    h = head(text)
    assert len(h) <= 300 and h.endswith("x") and text.startswith(h)
    assert head("short") == "short"
    note = describe(text, tmp_path / "001-text.txt")
    assert f"{len(text):,} characters, 100 lines" in note and str(tmp_path / "001-text.txt") in note


def test_names_numbers_and_gitignore(tmp_path: Path) -> None:
    files = SessionFiles(tmp_path / "results" / "rf-mcp", "repl-1a2b3c4d")
    snap = files.save("- form:\n  - textbox \"Name\"", kind="snapshot")
    page = files.save("<html><body></body></html>")
    data = files.save('{"a": 1}')
    other = files.save("some long text")
    assert [p.name for p in (snap, page, data, other)] == ["001-snapshot.yml", "002-html.html", "003-json.json",
                                                         "004-text.txt"]
    assert snap.parent == tmp_path / "results" / "rf-mcp" / "repl-1a2b3c4d"
    assert (tmp_path / "results" / "rf-mcp" / ".gitignore").read_text(encoding="utf-8").splitlines()[-1] == "*"


def test_saved_files_are_ignored_by_git(tmp_path: Path) -> None:
    if not shutil.which("git"):
        pytest.skip("git not available")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    saved = SessionFiles(tmp_path / "results" / "rf-mcp", "repl-1").save("x" * 2000)
    check = subprocess.run(["git", "-C", str(tmp_path), "check-ignore", "-q", str(saved)], check=False)
    assert check.returncode == 0
    status = subprocess.run(["git", "-C", str(tmp_path), "status", "--porcelain", "--untracked-files=all"],
                            capture_output=True, text=True, check=True).stdout
    assert "rf-mcp" not in status


def test_a_session_keeps_its_newest_files(tmp_path: Path) -> None:
    files = SessionFiles(tmp_path / "rf-mcp", "repl-1")
    for i in range(KEEP_FILES + 1):
        files.save(f"text {i}")
    names = sorted(p.name for p in files.folder.iterdir())
    assert len(names) == KEEP_FILES
    assert names[0] == "002-text.txt" and names[-1] == f"{KEEP_FILES + 1:03d}-text.txt"


def test_value_written_by_the_session_gets_its_extension(tmp_path: Path) -> None:
    files = SessionFiles(tmp_path / "rf-mcp", "repl-1")
    files.save("first")
    reserved = files.reserve()
    assert reserved.name == "002-value.tmp" and reserved.exists()
    reserved.write_text("<html><body>" + "<p>x</p>" * 200 + "</body></html>", encoding="utf-8")
    final = files.finish(reserved)
    assert final.name == "002-html.html" and not reserved.exists()
    assert final.read_text(encoding="utf-8").count("\n") > 100  # one tag per line
    assert files.reserve().name == "003-value.tmp"


def test_stop_and_sweep(tmp_path: Path) -> None:
    base = tmp_path / "rf-mcp"
    ended, live = SessionFiles(base, "repl-ended"), SessionFiles(base, "repl-live")
    ended.save("a")
    live.save("b")
    assert sweep(base, {"repl-live", "debug-other"}) == [ended.folder]  # robotcode no longer lists repl-ended
    assert not ended.folder.exists() and live.folder.exists()
    # robotcode could not list its sessions: only folders not written to for a day
    old, fresh = SessionFiles(base, "repl-old"), SessionFiles(base, "repl-fresh")
    old.save("a")
    fresh.save("b")
    day_ago = time.time() - 25 * 3600
    for p in old.folder.iterdir():
        os.utime(p, (day_ago, day_ago))
    sweep(base, None)
    assert not old.folder.exists() and fresh.folder.exists()
    fresh.remove()
    assert not fresh.folder.exists() and base.exists()
    SessionFiles(base, "repl-x").save("c")
    remove_all(base)
    assert [p.name for p in base.iterdir()] == [".gitignore"]


def test_a_folder_that_cannot_be_written_raises_oserror(tmp_path: Path) -> None:
    blocked = tmp_path / "results"
    blocked.write_text("a file where the output folder should be", encoding="utf-8")
    with pytest.raises(OSError):
        SessionFiles(blocked / "rf-mcp", "repl-1").save("x" * 2000)


def test_strip_helper_lines(tmp_path: Path) -> None:
    folder = tmp_path / "results" / "rf-mcp" / "repl-1a2b"
    saved = tmp_path / "page.robot"
    helper = f"    Evaluate    (lambda w: (w($_, '{folder.as_posix()}/002-value.tmp'), $_)[-1])(None)"
    body = "*** Test Cases ***\nPage\n    Get Page Source\n" + helper + "\n    Get Title\n"
    saved.write_text(body, encoding="utf-8")
    assert strip_helper_lines(saved, folder)
    assert saved.read_text(encoding="utf-8") == "*** Test Cases ***\nPage\n    Get Page Source\n    Get Title\n"
    assert not strip_helper_lines(saved, folder)  # nothing left to remove: the file is not rewritten


# ------------------------------------------------------------------------------------- real sessions (BuiltIn only)

def _robotcode_available() -> bool:
    return bool(shutil.which("robotcode", path=str(Path(sys.executable).parent)) or shutil.which("robotcode"))


needs_robotcode = pytest.mark.skipif(not _robotcode_available(), reason="robotcode not available")


def _project(tmp_path: Path) -> Path:
    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    return tmp_path


@needs_robotcode
def test_long_log_message_is_saved_in_a_real_session(tmp_path: Path) -> None:
    root = _project(tmp_path)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    start = runner.run_repl("start", root=str(root))
    assert start.status == "passed" and start.session_id, start.output
    try:
        res = runner.run_repl("send", session_id=start.session_id, root=str(root),
                              statement="${text}=    Evaluate    'line of text ' * 400\nLog    ${text}\nLog    short")
        folder = root / "results" / "rf-mcp" / start.session_id
        assert res.status == "passed", res.output
        assert res.output_files and Path(res.output_files[0]).parent == folder
        assert Path(res.output_files[0]).read_text(encoding="utf-8") == "line of text " * 400
        assert len(res.output) < 1500 and "[ INFO ] short" in res.output and res.output_files[0] in res.output
        assert "grep -n -i" in (res.instruction or "")
        assert "output_files" in res.to_response()
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(root))
    assert not folder.exists()  # stopping the session removes its files
    assert (root / "results" / "rf-mcp" / ".gitignore").exists()


@needs_robotcode
def test_output_of_sessions_that_ended_without_a_stop_is_removed(tmp_path: Path) -> None:
    root = _project(tmp_path)
    base = root / "results" / "rf-mcp"
    left = SessionFiles(base, "repl-0ld5e551")  # a session of an earlier server run that ended idle
    left.save("token=S3cr3t " * 200)
    # the server starts: robotcode lists no such session
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    runner.sweep_output_files()
    assert not left.folder.exists()
    start = runner.run_repl("start", root=str(root))
    assert start.status == "passed" and start.session_id, start.output
    other = runner.run_repl("start", root=str(root))
    assert other.status == "passed" and other.session_id, other.output
    try:
        for sid in (start.session_id, other.session_id):
            res = runner.run_repl("send", session_id=sid, root=str(root),
                                  statement="${text}=    Evaluate    'line of text ' * 400\nLog    ${text}")
            assert res.status == "passed" and res.output_files, res.output
        # `other` ends outside rf-mcp (an idle timeout, a lost client); its folder stays until the next stop or start
        stopped = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
        stopped.run_repl("stop", session_id=other.session_id, root=str(root))
        assert (base / other.session_id).exists() and (base / start.session_id).exists()
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(root))
    assert not (base / start.session_id).exists() and not (base / other.session_id).exists()


@needs_robotcode
def test_files_off_keeps_output_inline(tmp_path: Path) -> None:
    root = _project(tmp_path)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root, output_files="off"))
    start = runner.run_repl("start", root=str(root))
    try:
        res = runner.run_repl("send", session_id=start.session_id, root=str(root),
                              statement="${text}=    Evaluate    'line of text ' * 400\nLog    ${text}")
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(root))
    assert res.status == "passed" and res.output_files is None and "output_files" not in res.to_response()
    assert ("line of text " * 400).strip() in res.output
    assert not (root / "results" / "rf-mcp").exists()


@needs_robotcode
async def test_rf_repl_response_lists_output_files(tmp_path: Path) -> None:
    root = _project(tmp_path)
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=root))) as client:
        start = (await client.call_tool("rf_repl", {"action": "start"})).data
        sid = start["session_id"]
        try:
            sent = (await client.call_tool("rf_repl", {
                "action": "send", "session_id": sid, "output": "full",  # retired: ignored
                "statement": "${text}=    Evaluate    'x' * 3000\nLog    ${text}"})).data
        finally:
            await client.call_tool("rf_repl", {"action": "stop", "session_id": sid})
    assert sent["status"] == "passed" and len(sent["output_files"]) == 1
    assert sent["output_files"][0].endswith("001-text.txt") and "x" * 3000 not in sent["output"]


# ------------------------------------------------------------------------------------- cut values (D3)

def test_cut_values_from_the_spike_shapes() -> None:
    string = "=> '" + "x" * 98 + "..." + "x" * 98 + "'"  # `Evaluate    "x" * 500`
    lst = "=> [{'id': 0, 'name': 'n0'}, {'id': 1, 'name': 'n1'}, {'id': 2, 'name': 'n2'}, ...]"
    dct = "=> {0: 0, 1: 1, 2: 2, 3: 3, ...}"
    assign = "[ INFO ] ${d} = " + "[{'id': 0, 'name': 'n0'}, " * 8 + "..."
    short = "=> 'wait...'"
    text = "\n".join([string, lst, dct, assign, short, "=> ['a', '...']"])
    cuts = cut_values(text)
    assert [(c.index, c.name) for c in cuts] == [(0, None), (1, None), (2, None), (3, "d")]
    assert last_echo_index(text) == 5 and last_echo_index(text + "\n[ INFO ] later") is None
    assert last_echo_index(string + "\n\n") == 0
    assert can_name("rows") and not can_name("my rows")


@pytest.mark.parametrize(("statement", "expected"), [
    (".save tests/page.robot", "tests/page.robot"),
    (".save -a --keep-failed -t \"My Test\" tests/page.robot", "tests/page.robot"),
    ('.save "C:/lab/my tests/page.robot"', "C:/lab/my tests/page.robot"),
    (".saved x", None),
    ("Log    .save x", None),
    (".save", None),
])
def test_dot_save_path(statement: str, expected: str | None) -> None:
    assert _dot_save_path(statement) == expected


@needs_robotcode
def test_cut_values_are_saved_in_a_real_session(tmp_path: Path) -> None:
    root = _project(tmp_path)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    start = runner.run_repl("start", root=str(root))
    sid = start.session_id
    assert start.status == "passed" and sid, start.output
    try:
        last = runner.run_repl("send", session_id=sid, root=str(root), statement='Evaluate    "x" * 5000')
        assigned = runner.run_repl("send", session_id=sid, root=str(root),
                                   statement='${d}=    Evaluate    [{"id": i, "name": "n%d" % i} for i in range(300)]')
        check = runner.run_repl("send", session_id=sid, root=str(root),  # `${_}` first: each keyword sets it
                                statement="Should Be Equal    ${{ len($_) }}    ${300}\nShould Be Equal    ${{ len($d) }}    ${300}")
        middle = runner.run_repl("send", session_id=sid, root=str(root),
                                 statement='Evaluate    "y" * 3000\nLog    after')
        save = runner.run_repl("save", session_id=sid, root=str(root), save_path="tests/session.robot")
        dot_save = runner.run_repl("send", session_id=sid, root=str(root), statement=".save -a tests/session.robot")
    finally:
        runner.run_repl("stop", session_id=sid, root=str(root))
    assert last.status == "passed" and len(last.output_files or []) == 1, last.output
    assert last.output_files[0].endswith("001-text.txt") and "5,000 characters" in last.output  # type: ignore[index]
    assert assigned.status == "passed" and len(assigned.output_files or []) == 1, assigned.output
    assert assigned.output_files[0].endswith("002-json.json")  # type: ignore[index]
    assert "[ INFO ] ${d} = [" in assigned.output and "300" not in assigned.output.split("characters")[0][-5:]
    assert check.status == "passed", check.output  # ${d} and ${_} are unchanged by the helper
    assert middle.status == "passed" and not middle.output_files and "assign it to a variable" in middle.output
    saved = (root / "tests" / "session.robot").read_text(encoding="utf-8")
    assert save.status == "passed" and dot_save.status == "passed", (save.output, dot_save.output)
    assert 'Evaluate    "x" * 5000' in saved and "${d}=" in saved and "Log    after" in saved
    assert "rf-mcp" not in saved and "__import__('pathlib')" not in saved


@needs_robotcode
def test_cut_value_after_a_none_keyword_is_not_saved(tmp_path: Path) -> None:
    # `No Operation` returns None, so `${_}` is no longer the echoed value: the helper must not save None
    root = _project(tmp_path)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    start = runner.run_repl("start", root=str(root))
    try:
        res = runner.run_repl("send", session_id=start.session_id, root=str(root),
                              statement='Evaluate    "z" * 3000\nNo Operation')
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(root))
    assert res.status == "passed" and not res.output_files, res.output
    assert "assign it to a variable" in res.output


@needs_robotcode
def test_helper_that_cannot_write_leaves_the_value_and_warns(tmp_path: Path) -> None:
    root = _project(tmp_path)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    start = runner.run_repl("start", root=str(root))
    sid = start.session_id
    assert sid
    try:
        files = runner.session_files(sid, str(root))
        assert files is not None
        files.folder.mkdir(parents=True, exist_ok=True)
        original = files.reserve
        def reserve() -> Path:  # a path the session cannot write: a folder in its place
            path = original()
            path.unlink()
            path.mkdir()
            return path
        files_cls = type(files)
        files_cls_reserve = files_cls.reserve
        files_cls.reserve = lambda self: reserve()  # type: ignore[method-assign]
        try:
            res = runner.run_repl("send", session_id=sid, root=str(root), statement='Evaluate    "w" * 3000')
            check = runner.run_repl("send", session_id=sid, root=str(root),
                                    statement="Should Be Equal    ${{ len($_) }}    ${3000}")
        finally:
            files_cls.reserve = files_cls_reserve  # type: ignore[method-assign]
    finally:
        runner.run_repl("stop", session_id=sid, root=str(root))
    assert res.status == "passed" and not res.output_files and "could not save" in (res.warning or ""), res
    assert "=> 'www" in res.output
    assert check.status == "passed", check.output


# ------------------------------------------------------------------------------------- Browser (RF_MCP_WEB_PYTHON)

WIDGET_SITE = Path(__file__).resolve().parent / "fixtures" / "web" / "site"


@pytest.mark.integration
def test_browser_page_source_and_javascript_result_are_saved(tmp_path: Path) -> None:
    import socket

    web_python = require_web_python("Browser")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    web = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory",
                            str(WIDGET_SITE)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{port}/index.html")
        root = _project(tmp_path)
        (root / ".robotframework").mkdir()
        (root / ".robotframework" / "rf-mcp.toml").write_text(f'python = "{Path(web_python).as_posix()}"\n',
                                                             encoding="utf-8")
        runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
        start = runner.run_repl("start", root=str(root))
        sid = start.session_id
        assert start.status == "passed" and sid, start.output
        try:
            opened = runner.run_repl("send", session_id=sid, root=str(root), timeout_seconds=120, statement=(
                f"Import Library    Browser\nNew Browser    chromium    headless=True\n"
                f"New Page    http://127.0.0.1:{port}/index.html\n"
                "Evaluate JavaScript    ${None}    () => { document.body.insertAdjacentHTML('beforeend', "
                "'<div class=\"item\">An item of the list</div>'.repeat(400)) }"))
            if opened.status != "passed" and (reason := missing_browser("Browser", opened.output or "")):
                pytest.skip(reason)
            assert opened.status == "passed", opened.output
            source = runner.run_repl("send", session_id=sid, root=str(root), statement="Get Page Source")
            rows = runner.run_repl("send", session_id=sid, root=str(root), statement=(
                "${rows}=    Evaluate JavaScript    ${None}    () => Array.from({length: 300}, (_, i) => ({id: i, name: 'n' + i}))"))
            assert source.status == "passed" and source.output_files, source.output
            html = Path(source.output_files[0])
            text = html.read_text(encoding="utf-8")
            assert rows.status == "passed" and rows.output_files, rows.output
            data = json.loads(Path(rows.output_files[0]).read_text(encoding="utf-8"))
        finally:
            runner.run_repl("stop", session_id=sid, root=str(root))
    finally:
        web.terminate()
        web.wait(timeout=10)
    assert html.suffix == ".html" and text.count("An item of the list") == 400 and text.rstrip().endswith("</html>")
    assert len(source.output) < 1000
    assert Path(rows.output_files[0]).suffix == ".json" and len(data) == 300 and data[299] == {"id": 299, "name": "n299"}
