"""E0 of the repl-web-exploration change: what an agent receives from `rf_repl` on three web pages, without an agent.

Starts rf-mcp over stdio in a project environment (real Browser, network for SauceDemo and Tricentis, the widget lab
from tests/fixtures/web/site on a local port) and sends a fixed sequence of statements. Reports as JSON:

- `classes`: output characters per statement class (launch, fill, click, log, snapshot) and the statements behind them
- `snapshots`: characters returned per page and selector, the controls in the full snapshot and in what was returned
- `failures`: the three avoidable failures (`#make` read as a comment, `.lib`, `New Browser` without an import)
- `styled_radio`: seconds and status of the alternatives for a covered radio button (2 s Browser timeout)
- `timing`: session start, the first `New Browser` (with import-on-miss where the server has it), new pages
- `large`: page sources and a long JavaScript result (repl-output-files): characters returned inline, the files the
  server saved (size, longest line) and the seconds of the send, which include rf-mcp's extra call that saves a value

Usage (another checkout of rf-mcp goes first on PYTHONPATH, as for the harness condition `mcp@<label>`):

    uv run python -m tests.e2e.agent_eval.spike_snapshots --python <project env python> [--checkout <rf-mcp dir>] --out e0.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

REPO = Path(__file__).resolve().parents[3]
WIDGET_DIR = REPO / "tests" / "fixtures" / "web" / "site"
CONTROL = re.compile(r"^\s*- (button|link|textbox|checkbox|radio|combobox|spinbutton|searchbox)\b")
SNAPSHOT = re.compile(r"Aria Snapshot: (.*?)(?=\n=> |\n\[ [A-Z]+ \]|\Z)", re.S)

LOGIN = "https://www.saucedemo.com/"
TRICENTIS = "https://sampleapp.tricentis.com/101/app.php"


def controls(text: str) -> int:
    """Control lines (buttons, links, form fields) in a snapshot, or in the output it was returned in."""
    return sum(bool(CONTROL.match(line)) for line in text.splitlines())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Spike:
    def __init__(self, client: Client, full: bool):
        self.c = client
        self.full = full  # the server has `output="full"` (repl-web-exploration only); main prints the full output by default
        self.report: dict = {"statements": [], "snapshots": [], "failures": {}, "styled_radio": [], "timing": {},
                             "large": []}

    async def repl(self, **kw) -> tuple[dict, float, bool, str]:
        t0 = time.time()
        r = await self.c.call_tool("rf_repl", kw, raise_on_error=False)
        text = " ".join(getattr(b, "text", "") for b in r.content or [])
        return r.structured_content or {}, round(time.time() - t0, 2), bool(r.is_error), text

    async def send(self, sid: str, cls: str, statement: str) -> dict:
        d, t, err, text = await self.repl(action="send", session_id=sid, statement=statement)
        out = d.get("output", "") if d else text
        row = dict(cls=cls, statement=statement, status=d.get("status") if d else "tool_error", seconds=t,
                   chars=len(out), tool_error=err)
        self.report["statements"].append(row)
        return {**row, "output": out, "data": d}

    async def snapshot(self, sid: str, page: str, selector: str) -> None:
        row = await self.send(sid, "snapshot", f"Get Aria Snapshot    {selector}")
        full_out = row["output"]
        saved = (row["data"] or {}).get("output_files") or []
        if saved:  # repl-output-files: the whole snapshot is in the saved file
            full_out = "Aria Snapshot: " + Path(saved[0]).read_text(encoding="utf-8")
        elif self.full:
            d, _, _, _ = await self.repl(action="send", session_id=sid, statement=f"Get Aria Snapshot    {selector}", output="full")
            full_out = d.get("output", "")
        m = SNAPSHOT.search(full_out)
        full = m.group(1) if m else full_out
        self.report["snapshots"].append(dict(page=page, selector=selector, returned_chars=row["chars"], full_chars=len(full),
                                             controls_full=controls(full), controls_returned=controls(row["output"])))

    async def large(self, sid: str, page: str, statement: str) -> None:
        row = await self.send(sid, "large", statement)
        files = []
        for f in (row["data"] or {}).get("output_files") or []:
            text = Path(f).read_text(encoding="utf-8")
            files.append(dict(name=Path(f).name, chars=len(text), lines=text.count("\n") + 1,
                              longest_line=max((len(line) for line in text.splitlines()), default=0)))
        self.report["large"].append(dict(page=page, statement=statement.split("    ")[0], status=row["status"],
                                         seconds=row["seconds"], returned_chars=row["chars"], files=files,
                                         cut_echo="..." in row["output"] and "=> " in row["output"]))

    async def run(self, widget_url: str) -> dict:
        rep = self.report
        d, t, _, _ = await self.repl(action="start")
        sid = d["session_id"]
        rep["timing"]["session_start_s"] = t
        # 1. New Browser without an import: fails on main, import-on-miss in this change
        first = await self.send(sid, "launch", "New Browser    chromium    headless=True")
        rep["failures"]["new_browser_without_import"] = dict(status=first["status"], seconds=first["seconds"],
                                                             tail=first["output"][-200:])
        rep["timing"]["first_new_browser_s"] = first["seconds"]
        if first["status"] != "passed":
            await self.send(sid, "setup", "Import Library    Browser")
            await self.send(sid, "launch", "New Browser    chromium    headless=True")
        await self.send(sid, "launch", "New Context")
        row = await self.send(sid, "launch", f"New Page    {LOGIN}")
        rep["timing"]["new_page_saucedemo_s"] = row["seconds"]
        await self.snapshot(sid, "saucedemo-login", "css=body")
        await self.send(sid, "fill", "Fill Text    css=#user-name    standard_user")
        await self.send(sid, "fill", "Fill Text    css=#password    secret_sauce")
        await self.send(sid, "click", "Click    css=#login-button")
        await self.send(sid, "click", "Click    css=#add-to-cart-sauce-labs-backpack")
        await self.send(sid, "log", "${count}=    Get Text    css=.shopping_cart_badge\nLog    cart has ${count}")
        await self.snapshot(sid, "saucedemo-inventory", "css=body")
        await self.large(sid, "saucedemo-inventory", "Get Page Source")
        row = await self.send(sid, "launch", f"Go To    {TRICENTIS}")
        rep["timing"]["go_to_tricentis_s"] = row["seconds"]
        for sel in ("css=body", "css=#insurance-form", "css=main"):
            await self.snapshot(sid, "tricentis-vehicle", sel)
        await self.large(sid, "tricentis-vehicle", "Get Page Source")
        await self.large(sid, "tricentis-vehicle", "${rows}=    Evaluate JavaScript    ${None}    () => [...document."
                         "querySelectorAll('input,select,textarea')].map(e => ({tag: e.tagName, id: e.id, name: e.name, "
                         "type: e.type}))")
        await self.send(sid, "fill", "Select Options By    css=#make    text    Audi")
        await self.send(sid, "fill", "Fill Text    css=#engineperformance    120")
        await self.send(sid, "launch", f"Go To    {widget_url}")
        await self.snapshot(sid, "widget-lab", "css=body")
        # 2. the avoidable failures
        for key, stmt in (("hash_argument", "Get Element Count    #make"), ("unknown_dot_command", ".lib Browser")):
            row = await self.send(sid, "failure", stmt)
            rep["failures"][key] = dict(status=row["status"], tool_error=row["tool_error"], seconds=row["seconds"],
                                        tail=row["output"][-240:])
        # 3. a radio button covered by a styled span, with a short timeout
        await self.send(sid, "setup", f"Go To    {TRICENTIS}\nClick    css=#enterinsurantdata\nSet Browser Timeout    2s")
        for how, stmt in (("input click", "Click    css=#gendermale"),
                          ("role=radio click", 'Click    role=radio[name="Male"]'),
                          ("label click", "Click    css=label:has(#gendermale)"),
                          ('text="Male" click', 'Click    text="Male"'),
                          ("force click", "Click With Options    css=#gendermale    force=True")):
            row = await self.send(sid, "radio", stmt)
            rep["styled_radio"].append(dict(how=how, status=row["status"], seconds=row["seconds"],
                                            hint="pointer" in json.dumps(row["data"].get("hints") or "")))
        await self.repl(action="stop", session_id=sid)
        classes: dict[str, dict] = {}
        for r in rep["statements"]:
            c = classes.setdefault(r["cls"], {"statements": 0, "chars": 0})
            c["statements"] += 1
            c["chars"] += r["chars"]
        rep["classes"] = classes
        return rep


async def main_async(args: argparse.Namespace) -> dict:
    root = Path(tempfile.mkdtemp(prefix="rf-e0-"))
    (root / "robot.toml").write_text('paths = ["tests"]\n', encoding="utf-8")
    port = free_port()
    web = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory",
                            str(WIDGET_DIR)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore",
               VIRTUAL_ENV=str(Path(args.python).resolve().parent.parent))
    env.pop("PYTHONPATH", None)
    if args.checkout:
        env["PYTHONPATH"] = str(Path(args.checkout).resolve() / "src")
    transport = StdioTransport(args.python, ["-m", "robotmcp", "--mode", "server", "--root", str(root)], env=env,
                               cwd=str(root))
    try:
        async with Client(transport, timeout=300) as client:
            tools = {t.name: t for t in await client.list_tools()}
            schema = getattr(tools["rf_repl"], "input_schema", None) or tools["rf_repl"].inputSchema
            full = "output" in (schema.get("properties") or {})
            rep = await Spike(client, full).run(f"http://127.0.0.1:{port}/index.html")
    finally:
        web.terminate()
    rev = subprocess.run(["git", "-C", str(args.checkout or REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(args.checkout or REPO), "status", "--porcelain", "src"], capture_output=True,
                           text=True, check=False).stdout.strip()
    return {"rf_mcp": str(Path(args.checkout or REPO).resolve()), "rev": rev + ("+dirty" if dirty else ""),
            "output_param": full, "date": time.strftime("%Y-%m-%d %H:%M"), **rep}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", required=True, help="interpreter of a project env with Browser and rf-mcp installed")
    ap.add_argument("--checkout", default=None, help="rf-mcp source tree to serve instead of the installed one")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rep = asyncio.run(main_async(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("rev", "classes", "timing")}, indent=1))
    for s in rep["snapshots"]:
        print(f"{s['page']:20} {s['selector']:22} returned={s['returned_chars']:6} full={s['full_chars']:6} "
              f"controls {s['controls_returned']}/{s['controls_full']}")
    print(json.dumps(rep["failures"], indent=1))
    for r in rep["large"]:
        print(f"large {r['page']:20} {r['statement'][:24]:24} {r['status']:8} {r['seconds']:5}s "
              f"returned={r['returned_chars']:6} cut_echo={r['cut_echo']} files={r['files']}")
    for r in rep["styled_radio"]:
        print(f"radio {r['how']:20} {r['status']:8} {r['seconds']:5}s hint={r['hint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
