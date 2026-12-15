"""Concise REPL/debug output (repl-web-exploration D1-D2), on outputs recorded in the 2026-12-14 parity runs."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest
from fastmcp.client import Client
from fastmcp.exceptions import ToolError
from robotmcp.config import ServerConfig
from robotmcp.runner import session_runner as sr
from robotmcp.runner.concise import concise_output, last_snapshot, parse_entries, reduce_snapshot
from robotmcp.runner.process import ProcessOutcome
from robotmcp.runner.session_runner import SNAPSHOT_SESSIONS, SessionRunner
from robotmcp.server import create_server

# `Import Library    Browser` / `New Browser` / `New Context` / `New Page` / `Get Title` in one part (paths shortened)
LAUNCH = """[ INFO ] {"browser": "chromium", "headless": true, "chromiumSandbox": false, "devtools": false, "slowMo": 0.0, "timeout": 30000.0, "tracesDir": "C:\\\\lab\\\\results\\\\browser\\\\traces\\\\temp\\\\4951605e"}
[ INFO ] Starting Browser process C:\\lab\\venv\\Lib\\site-packages\\BrowserBatteries\\bin\\wrapper\\index.js using at 127.0.0.1:62201
[ INFO ] Successfully created browser with options: {"browser":"chromium","headless":true,"chromiumSandbox":false}
=> 'browser=d724d032-f33b-4e59-a182-126fe721d0e6'
[ INFO ] {
  "acceptDownloads": true,
  "bypassCSP": false,
  "viewport": {
    "width": 1280,
    "height": 800
  }
}
[ INFO ] Successfully created context.
[ INFO ] {'acceptDownloads': True, 'bypassCSP': False, 'viewport': {'width': 1280, 'height': 800}}
=> 'context=1bb0ffbd-9b62-467c-a257-16f46be10d78'
[ INFO ] Successfully initialized new page object and opened url: https://www.saucedemo.com/
=> {'page_id': 'page=fd40fb27-46f4-461a-8129-1f63a79f0c8f', 'video_path': ''}
[ INFO ] Title: Swag Labs
=> 'Swag Labs'
"""

CLICK_FILL = """[ INFO ] ${n} = 1
[ INFO ] Argument types are:
<class 'int'>
<class 'str'>
[ INFO ] Fills the text 'standard_user' in the given field.
[ INFO ] Clicks the element 'css=[data-test="add-to-cart-sauce-labs-backpack"]'.
[ INFO ] Text: ['1']
=> '1'
=> 1
[ WARN ] Keyword 'Get Text' is deprecated.
[ INFO ] cart has 1
"""

SNAPSHOT = """[ INFO ] Aria snapshot received successfully.
[ INFO ] Aria Snapshot: - text: Swag Labs
- main:
  - form "Login":
    - textbox "Username"
    - textbox "Password"
    - button "Login"
  - heading "Accepted usernames are:" [level=4]
  - text: standard_user locked_out_user problem_user performance_glitch_user error_user visual_user
=> '- text: Swag Labs\\n- main:\\n  - form "Login":\\n    - textbox "Username"\\n    - textbox "Password"...user error_user visual_user'
"""

FAILED = """[ INFO ] Clicks the element 'css=#gendermale'.
[ INFO ] *HTML*</td></tr><tr><td colspan="3"><a href="browser/screenshot/fail-screenshot-1.png"><img src="browser/screenshot/fail-screenshot-1.png"/></a>
[ FAIL ] TimeoutError: locator.click: Timeout 10000ms exceeded.
Call log:
  - waiting for locator('css=#gendermale')
    - <span class="ideal-radio"></span> intercepts pointer events
"""

SELENIUM = """[ INFO ] Opening browser 'headlesschrome' to base url 'http://127.0.0.1:61470/index.html'.
=> 1
[ INFO ] ${title} = Widget Lab
[ INFO ] Executing JavaScript:
return document.title
Without any arguments.
[ INFO ] Typing text 'demo' into text field 'id=user'.
[ INFO ] Clicking element 'id=login'.
"""


def test_entries_keep_every_line() -> None:
    for text in (LAUNCH, CLICK_FILL, SNAPSHOT, FAILED, SELENIUM):
        assert "\n".join(e.text for e in parse_entries(text)) == text


def test_launch_chatter_is_dropped() -> None:
    out = concise_output(LAUNCH, passed=True)
    for gone in ('"browser": "chromium"', "Starting Browser process", "Successfully created browser", '"acceptDownloads"',
                 "'acceptDownloads'", "Successfully created context", "Successfully initialized new page object"):
        assert gone not in out
    # ids the agent may need, and values not logged before, stay
    assert "=> 'browser=d724d032" in out and "=> 'context=1bb0ffbd" in out and "=> {'page_id'" in out
    assert "[ INFO ] Title: Swag Labs" in out and "=> 'Swag Labs'" not in out
    assert len(out) < len(LAUNCH) / 2


def test_click_and_fill_chatter_is_dropped_and_log_output_stays() -> None:
    out = concise_output(CLICK_FILL, passed=True)
    assert "Clicks the element" not in out and "Fills the text" not in out
    assert "Argument types" not in out and "<class 'int'>" not in out
    assert "[ INFO ] ${n} = 1" in out and "[ INFO ] cart has 1" in out and "[ WARN ] Keyword 'Get Text'" in out
    assert "[ INFO ] Text: ['1']" in out and "=> '1'" not in out
    assert "=> 1" in out  # bare values are never dropped


def test_snapshot_is_shown_once() -> None:
    out = concise_output(SNAPSHOT, passed=True)
    assert "Aria snapshot received successfully" not in out
    assert out.startswith("[ INFO ] Aria Snapshot: - text: Swag Labs") and 'button "Login"' in out
    assert "=> '- text" not in out


def test_failed_part_is_unchanged() -> None:
    assert concise_output(FAILED, passed=False) == FAILED
    assert concise_output(LAUNCH, passed=False) == LAUNCH


def test_selenium_chatter_is_dropped() -> None:
    out = concise_output(SELENIUM, passed=True)
    assert "Opening browser" not in out and "Executing JavaScript" not in out and "Without any arguments" not in out
    assert "Typing text" not in out and "Clicking element" not in out
    assert "[ INFO ] ${title} = Widget Lab" in out and "=> 1" in out


def test_echo_without_a_matching_log_line_stays() -> None:
    text = "[ INFO ] ${x} = abc\n=> 'a value nobody logged before'\n=> 'OK'\n"
    assert concise_output(text, passed=True) == text


def test_echo_counts_only_earlier_log_lines() -> None:
    text = "=> 'Products page header'\n[ INFO ] Products page header\n"
    assert concise_output(text, passed=True) == text


def _robotcode_available() -> bool:
    return bool(shutil.which("robotcode", path=str(Path(sys.executable).parent)) or shutil.which("robotcode"))


def test_session_round_trip_concise(tmp_path: Path) -> None:
    if not _robotcode_available():
        pytest.skip("robotcode not available")
    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    start = runner.run_repl("start", root=str(tmp_path))
    assert start.status == "passed" and start.session_id, start.output
    statement = "Log    hello concise world\nEvaluate    'hello concise world'"
    try:
        concise = runner.run_repl("send", session_id=start.session_id, statement=statement, root=str(tmp_path))
        batch = runner.run_repl("send", session_id=start.session_id, statement=statement + "\n.vars --user",
                                root=str(tmp_path))
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(tmp_path))
    assert concise.status == "passed", concise.output
    assert "[ INFO ] hello concise world" in concise.output and "=> 'hello concise world'" not in concise.output
    assert "[ INFO ] hello concise world" in batch.output and "=> 'hello concise world'" not in batch.output
    assert ">>> .vars --user" in batch.output


# ------------------------------------------------------------------------------------- snapshots (D3)

SNAPSHOTS = Path(__file__).resolve().parent / "fixtures" / "snapshots"
CONTROL = re.compile(r"^\s*- (button|link|textbox|checkbox|radio|combobox|spinbutton|searchbox)\b")


def _snapshot_output(name: str) -> tuple[str, str]:
    snap = (SNAPSHOTS / f"{name}.txt").read_text(encoding="utf-8")
    echo = snap[:120].replace("\n", "\\n")  # robotcode echoes the repr: one line
    return snap, f"[ INFO ] Aria snapshot received successfully.\n[ INFO ] Aria Snapshot: {snap}\n=> '{echo}...'\n"


def test_large_snapshot_keeps_every_control_and_labels() -> None:
    # Tricentis vehicle form, `Get Aria Snapshot    css=body` (3,336 characters, 40 controls; recorded 2026-12-14)
    snap, text = _snapshot_output("tricentis_vehicle_body")
    out = concise_output(text, passed=True)
    assert last_snapshot(text) == snap
    body = out.split("Aria Snapshot: ", 1)[1].split("\n(rf-mcp:")[0]
    assert len(snap) == 3336 and len(body) <= 1900
    assert sum(bool(CONTROL.match(line)) for line in body.splitlines()) == 40
    assert "- text: Engine Performance [kW]\n- textbox" in body  # the visible label of an unnamed textbox
    assert '- text: Right Hand Drive\n  - radio "Yes"' in body
    assert "- ... (12 more options)" in body and "/url:" not in body and "Copyright" not in body
    note = re.search(r"\(rf-mcp: (\d+) of the snapshot's lines are hidden.*\)", out)
    assert note and 'rf_repl action="find"' in note.group(0) and "output=" not in note.group(0)
    assert int(note.group(1)) == len(snap.splitlines()) - len(body.splitlines())
    assert "=> '- banner" not in out


def test_small_snapshot_is_unchanged() -> None:
    snap, text = _snapshot_output("saucedemo_login")
    assert len(snap) == 333
    assert concise_output(text, passed=True) == f"[ INFO ] Aria Snapshot: {snap}\n"


# ------------------------------------------------------------------------------------- saved output (repl-output-files)


def _saver(store: list[tuple[str, str | None]], tmp_path: Path, fail: bool = False):
    def save(text: str, kind: str | None) -> Path | None:
        if fail:
            return None
        store.append((text, kind))
        return tmp_path / f"{len(store):03d}-{kind or 'text'}.txt"
    return save


def test_large_snapshot_is_saved_and_reduced(tmp_path: Path) -> None:
    snap, text = _snapshot_output("tricentis_vehicle_body")
    saved: list[tuple[str, str | None]] = []
    out = concise_output(text, passed=True, saver=_saver(saved, tmp_path))
    assert saved == [(snap, "snapshot")]
    plain = concise_output(text, passed=True)
    body = lambda o: o.split("\n(rf-mcp:")[0]  # noqa: E731
    assert body(out) == body(plain)  # the reduced lines are the same
    note = re.search(r"\(rf-mcp: .*\)", out)
    assert note and str(tmp_path / "001-snapshot.txt") in note.group(0) and "output=" not in note.group(0)
    assert 'rf_repl action="find"' in note.group(0)


def test_large_log_message_is_saved_with_a_stand_in(tmp_path: Path) -> None:
    # SeleniumLibrary `Log Source` logs the whole page at INFO
    page = "<html><body>" + "".join(f'<div id="p{i}">Product {i}</div>' for i in range(1600)) + "</body></html>"
    assert len(page) > 48_000
    text = f"[ INFO ] {page}\n=> '{page[:98]}...{page[-98:]}'\n[ INFO ] done\n"
    saved: list[tuple[str, str | None]] = []
    out = concise_output(text, passed=True, saver=_saver(saved, tmp_path))
    assert saved == [(page, None)]
    assert len(out) < 600, out
    assert out.startswith("[ INFO ] <html><body><div") and f"{len(page):,} characters" in out
    assert str(tmp_path / "001-text.txt") in out and "[ INFO ] done" in out
    assert "=> '" not in out  # the echo repeats the logged page


def test_huge_message_stand_in_stays_small(tmp_path: Path) -> None:
    tree = "<hierarchy>" + "<node text='x'/>" * 13_000 + "</hierarchy>"  # an AppiumLibrary element tree
    assert len(tree) > 200_000
    saved: list[tuple[str, str | None]] = []
    out = concise_output(f"[ INFO ] {tree}\n", passed=True, saver=_saver(saved, tmp_path))
    assert saved[0][0] == tree and len(out) < 600


def test_short_output_is_not_saved(tmp_path: Path) -> None:
    snap, text = _snapshot_output("saucedemo_login")
    saved: list[tuple[str, str | None]] = []
    message = "[ INFO ] " + "y" * 1400 + "\n"
    assert concise_output(text + message, passed=True, saver=_saver(saved, tmp_path)) == (
        f"[ INFO ] Aria Snapshot: {snap}\n" + message)
    assert saved == []


def test_snapshot_echo_with_escaped_characters_is_dropped() -> None:
    # E1 2026-12-14, Tricentis: an icon-font button (`button ""`) is escaped in the echo's repr, so the
    # unescaped prefix did not match the logged snapshot and the echo was kept (and saved a second time)
    import reprlib

    r = reprlib.Repr()
    r.maxstring = 200
    snap = ('- text: Start Date\n- textbox "MM/DD/YYYY"\n- button ""\n- text: Insurance Sum [$]\n'
            + '  - option "3.000.000,00"\n' * 40)
    text = f"[ INFO ] Aria Snapshot: {snap}\n=> {r.repr(snap)}\n"
    assert "\\uf271" in text.split("\n=> ")[1]
    assert "\n=> " not in concise_output(text, passed=True)


def test_snapshot_just_under_the_limit_is_neither_reduced_nor_saved(tmp_path: Path) -> None:
    # E0 2026-12-14: `id=insurance-form` (1,497 characters) plus "Aria Snapshot: " is over 1,500 as a log message
    snap = "\n".join(f'- textbox "Field {i:03d} with a fairly long accessible name"' for i in range(27))[:1497]
    assert len(snap) == 1497
    saved: list[tuple[str, str | None]] = []
    text = f"[ INFO ] Aria Snapshot: {snap}\n"
    assert concise_output(text, passed=True, saver=_saver(saved, tmp_path)) == text and saved == []


def test_failed_part_saves_a_huge_failure_message(tmp_path: Path) -> None:
    text = "[ FAIL ] Element not found in " + "<div>" * 2000 + "\n"
    saved: list[tuple[str, str | None]] = []
    out = concise_output(text, passed=False, saver=_saver(saved, tmp_path))
    assert len(saved) == 1 and out.startswith("[ FAIL ] Element not found in <div>") and len(out) < 600
    assert concise_output(text, passed=False) == text  # without a saver a failed part stays unchanged


def test_unwritable_file_keeps_the_output(tmp_path: Path) -> None:
    snap, text = _snapshot_output("tricentis_vehicle_body")
    out = concise_output(text, passed=True, saver=_saver([], tmp_path, fail=True))
    assert out == concise_output(text, passed=True)  # reduced snapshot, `find` note
    message = "[ INFO ] " + "z" * 3000 + "\n"
    assert concise_output(message, passed=True, saver=_saver([], tmp_path, fail=True)) == message


def test_reduce_snapshot_strips_suffixes_and_dangling_colons() -> None:
    snap = ('- main [ref=e1]:\n  - list:\n    - listitem:\n      - link "Docs" [cursor=pointer] [ref=e5]:\n'
            '        - /url: /docs\n  - paragraph: Some text\n  - button "Go" [ref=e9]')
    reduced, hidden = reduce_snapshot(snap)
    assert reduced == '- main:\n  - link "Docs"\n  - button "Go"' and hidden == 4


# ------------------------------------------------------------------------------------- find (D3)


def _fake_send(monkeypatch: pytest.MonkeyPatch, output: str, calls: list) -> None:
    def fake(*args, **kwargs):
        calls.append(args)
        return ProcessOutcome("ok", 0, json.dumps({"id": "repl-1", "status": "passed", "output": output}), "")

    monkeypatch.setattr(sr, "run_process", fake)


def test_find_returns_matches_with_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [f'- text: "Item {i}"' for i in range(200)]
    lines[120] = '- button "Add to cart"'
    snap = "\n".join(lines)
    calls: list = []
    _fake_send(monkeypatch, f"[ INFO ] Aria Snapshot: {snap}\n", calls)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    sent = runner.run_repl("send", session_id="repl-1", statement="Get Aria Snapshot    css=body", root=str(tmp_path))
    assert "(rf-mcp: " in sent.output and "Add to cart" in sent.output  # reduced, the button kept
    found = runner.run_repl("find", session_id="repl-1", statement="ADD TO CART")
    assert found.status == "passed" and len(calls) == 1  # find runs nothing in the session
    assert found.output.splitlines() == lines[118:123]
    regex = runner.run_repl("find", session_id="repl-1", statement=r'"Item 1[05]"$')
    assert regex.output.splitlines() == lines[8:18]  # two places next to each other: one block, no "..."
    apart = runner.run_repl("find", session_id="repl-1", statement=r'"Item (10|50)"')
    assert apart.output.splitlines() == [*lines[8:13], "...", *lines[48:53]]
    missing = runner.run_repl("find", session_id="repl-1", statement="checkout")
    assert missing.status == "not_found" and "No line" in (missing.instruction or "")


def test_find_without_a_snapshot_says_to_take_one(tmp_path: Path) -> None:
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    with pytest.raises(ValueError, match="Get Aria Snapshot"):
        runner.run_repl("find", session_id="repl-9", statement="Login")
    client = SessionRunner(ServerConfig(execution_mode="client", workspace_root=tmp_path))
    with pytest.raises(ValueError, match="server mode"):
        client.run_repl("find", session_id="repl-9", statement="Login")


def test_snapshot_store_keeps_the_last_64_sessions(tmp_path: Path) -> None:
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    for n in range(SNAPSHOT_SESSIONS + 1):
        runner._remember_snapshot(f"repl-{n}", f'[ INFO ] Aria Snapshot: - button "B{n}"\n')
    assert runner.run_repl("find", session_id="repl-1", statement="B1").output == '- button "B1"'
    with pytest.raises(ValueError):
        runner.run_repl("find", session_id="repl-0", statement="B0")


async def test_find_tool_makes_no_robotcode_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _fake_send(monkeypatch, '[ INFO ] Aria Snapshot: - form "Login":\n  - textbox "Username"\n  - button "Login"\n', calls)
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=tmp_path))) as client:
        await client.call_tool("rf_repl", {"action": "send", "session_id": "repl-1", "statement": "Get Aria Snapshot    css=form"})
        before = len(calls)
        res = await client.call_tool("rf_repl", {"action": "find", "session_id": "repl-1", "statement": "username"})
        assert len(calls) == before
        with pytest.raises(ToolError, match="no snapshot yet"):
            await client.call_tool("rf_repl", {"action": "find", "session_id": "repl-2", "statement": "x"})
    assert '- textbox "Username"' in res.data["output"]
