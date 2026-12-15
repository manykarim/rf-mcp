"""End-to-end tests for the FastMCP server tools (`rf_*`) in both `server` and `client` modes."""

from __future__ import annotations

import inspect
import json
import sys
import threading
from pathlib import Path

import pytest
from fastmcp.client import Client
from fastmcp.exceptions import ToolError

from robotmcp.client_roots import choose_root, file_uri_to_path
from robotmcp.config import ServerConfig
from robotmcp.server import create_server


async def test_server_exposes_8_rf_tools_and_skills_resources(tmp_path: Path) -> None:
    cfg = ServerConfig(execution_mode="client", workspace_root=tmp_path)
    mcp = create_server(cfg)

    async with Client(mcp) as client:
        tools = await client.list_tools()
        tool_names = {t.name for t in tools}
        expected = {
            "rf_discover",
            "rf_analyze",
            "rf_doc",
            "rf_run",
            "rf_results",
            "rf_repl",
            "rf_debug",
            "rf_diagnose",
            "list_resources",
            "read_resource",
        }
        assert expected.issubset(tool_names)

        # Call rf_discover in client mode
        disc = await client.call_tool("rf_discover", {"action": "tests"})
        assert disc.data["mode"] == "client"
        assert "discover tests" in disc.data["shell_command"]

        # Call rf_repl in client mode
        repl_res = await client.call_tool(
            "rf_repl",
            {
                "action": "send",
                "session_id": "repl-11223344",
                "statement": "Log    ${user_id}",
            },
        )
        assert repl_res.data["mode"] == "client"
        assert "'Log    ${user_id}'" in repl_res.data["shell_command"]
        assert "fallback_command" not in repl_res.data

        # Call rf_diagnose
        diag = await client.call_tool(
            "rf_diagnose",
            {
                "keyword": "Evaluate JavaScript    () => document.title",
                "error_text": "Unexpected token '='",
            },
        )
        assert diag.data["hints_count"] >= 1
        assert "Evaluate JavaScript    ${None}    () => document.title" in diag.data["hints"][0]["fix_examples"]


async def test_session_tools_ignore_the_retired_output_argument(tmp_path: Path) -> None:
    # repl-output-files: `output` is no longer published; agents that still send it get the same call
    async with Client(create_server(ServerConfig(execution_mode="client", workspace_root=tmp_path))) as client:
        tools = {t.name: t for t in await client.list_tools()}
        for name in ("rf_repl", "rf_debug"):
            schema = getattr(tools[name], "input_schema", None) or tools[name].inputSchema
            assert "output" not in schema["properties"]
        plain = await client.call_tool("rf_repl", {"action": "send", "session_id": "repl-1", "statement": "Log    a"})
        for value in ("full", "FULL", "concise"):
            res = await client.call_tool("rf_repl", {"action": "send", "session_id": "repl-1", "statement": "Log    a",
                                                     "output": value})
            assert res.data == plain.data
        dbg = await client.call_tool("rf_debug", {"action": "send", "session_id": "dbg-1", "command": ".where",
                                                  "output": "full"})
    assert dbg.data["command"][-1] == ".where"


async def test_server_mode_end_to_end_workflow(tmp_path: Path) -> None:
    cfg = ServerConfig(execution_mode="server", workspace_root=tmp_path)
    mcp = create_server(cfg)

    async with Client(mcp) as client:
        # 1. rf_analyze with inline file sync (Mode 2 remote runner pattern)
        an_res = await client.call_tool(
            "rf_analyze",
            {
                "files": {
                    "tests/demo.robot": (
                        "*** Settings ***\n"
                        "Metadata    Issue    4409\n\n"
                        "*** Test Cases ***\n"
                        "Passing Case\n"
                        "    Log    Synced via MCP\n"
                    )
                },
                "paths": ["tests/demo.robot"],
            },
        )
        assert an_res.data["mode"] == "server"
        assert an_res.data["synced_files"] == ["tests/demo.robot"]
        assert an_res.data["data"]["summary"]["errors"] == 0

        # 2. rf_discover metadata --values
        meta_res = await client.call_tool(
            "rf_discover",
            {"action": "metadata", "include_values": True, "paths": ["tests/demo.robot"]},
        )
        assert meta_res.data["exit_code"] == 0
        assert "stdout" not in meta_res.data
        assert "4409" in str(meta_res.data["data"])

        # 3. rf_doc keyword lookup
        doc_res = await client.call_tool(
            "rf_doc",
            {"action": "keyword", "library": "BuiltIn", "pattern": "Should Be Equal"},
        )
        assert doc_res.data["exit_code"] == 0

        # 4. rf_run + rf_results summary
        run_res = await client.call_tool(
            "rf_run",
            {"paths": ["tests/demo.robot"], "by_longname": ["Demo.Passing Case"]},
        )
        assert run_res.data["exit_code"] == 0

        res_summary = await client.call_tool(
            "rf_results",
            {"action": "summary"},
        )
        assert res_summary.data["exit_code"] == 0

        # 5. rf_repl start -> send -> stop via MCP tool calls
        start_res = await client.call_tool("rf_repl", {"action": "start"})
        sid = start_res.data["session_id"]
        assert sid and sid.startswith("repl-")

        try:
            send_res = await client.call_tool(
                "rf_repl",
                {
                    "action": "send",
                    "session_id": sid,
                    "statement": "${greeting}=    Set Variable    Hello from MCP tool",
                },
            )
            assert send_res.data["exit_code"] == 0
            assert "${greeting} = Hello from MCP tool" in send_res.data["output"]
        finally:
            await client.call_tool(
                "rf_repl", {"action": "stop", "session_id": sid}
            )


# --- the client's MCP roots (project-independent-server, task 1.2) ---------------------------

_LEGACY = {"mode": "legacy"} if "mode" in inspect.signature(Client.__init__).parameters else {}


def _project(path: Path, name: str) -> Path:
    path.mkdir(parents=True)
    (path / "robot.toml").write_text("", encoding="utf-8")
    (path / "which.txt").write_text(name, encoding="utf-8")
    return path


async def _which(client: Client) -> str:
    res = await client.call_tool("rf_discover", {"action": "read", "paths": ["which.txt"]})
    return res.data["files"]["which.txt"]


@pytest.fixture
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    found = {"api": _project(tmp_path / "api", "api"), "web": _project(tmp_path / "web", "web"),
             "home": _project(tmp_path / "home", "home")}
    monkeypatch.chdir(found["home"])
    return found


def _unpinned_server():
    return create_server(ServerConfig(execution_mode="server"))


async def test_the_clients_single_root_is_used(projects: dict[str, Path]) -> None:
    async with Client(_unpinned_server(), roots=[projects["api"].as_uri()], **_LEGACY) as client:
        assert await _which(client) == "api"


async def test_the_working_directory_picks_one_of_several_roots(projects, monkeypatch) -> None:
    monkeypatch.chdir(projects["web"])
    async with Client(_unpinned_server(), roots=[projects["api"].as_uri(), projects["web"].as_uri()], **_LEGACY) as client:
        assert await _which(client) == "web"


async def test_several_roots_without_a_match_ask_for_root(projects: dict[str, Path]) -> None:
    async with Client(_unpinned_server(), roots=[projects["api"].as_uri(), projects["web"].as_uri()], **_LEGACY) as client:
        with pytest.raises(ToolError, match="several workspace folders") as err:
            await _which(client)
        assert str(projects["api"]) in str(err.value) and str(projects["web"]) in str(err.value)
        res = await client.call_tool("rf_discover", {"action": "read", "paths": ["which.txt"], "root": str(projects["web"])})
        assert res.data["files"]["which.txt"] == "web"


async def test_a_client_without_roots_falls_back_to_the_working_directory(projects: dict[str, Path]) -> None:
    async with Client(_unpinned_server(), **_LEGACY) as client:
        assert await _which(client) == "home"


async def test_a_pinned_root_beats_the_clients_roots(projects: dict[str, Path]) -> None:
    server = create_server(ServerConfig(execution_mode="server", workspace_root=projects["web"]))
    async with Client(server, roots=[projects["api"].as_uri()], **_LEGACY) as client:
        assert await _which(client) == "web"


@pytest.mark.skipif(not _LEGACY, reason="FastMCP 3 has only the handshake-era protocol")
async def test_new_protocol_clients_are_not_asked_for_roots(projects: dict[str, Path]) -> None:
    async with Client(_unpinned_server(), roots=[projects["api"].as_uri()]) as client:
        assert await _which(client) == "home"


async def test_client_mode_never_injects_a_server_side_root(projects: dict[str, Path]) -> None:
    async with Client(create_server(ServerConfig(execution_mode="client")), roots=[projects["api"].as_uri()], **_LEGACY) as client:
        res = await client.call_tool("rf_run", {"by_longname": ["S.T"]})
        assert "-r" not in res.data["command"]


async def test_the_roots_are_asked_once_per_session(projects: dict[str, Path]) -> None:
    asked: list[str] = []

    async def roots(_context) -> list[str]:
        asked.append("roots/list")
        return [projects["api"].as_uri()]

    server = _unpinned_server()
    async with Client(server, roots=roots, **_LEGACY) as client:
        for _ in range(3):
            assert await _which(client) == "api"
        assert len(asked) == 1
        await client.send_roots_list_changed()
        assert await _which(client) == "api"
        assert len(asked) == 2
    async with Client(server, roots=roots, **_LEGACY) as client:  # a new session asks again
        assert await _which(client) == "api"
        assert len(asked) == 3


def test_only_file_uris_become_roots(tmp_path: Path) -> None:
    assert file_uri_to_path(tmp_path.as_uri()) == tmp_path
    assert file_uri_to_path("https://example.com/repo") is None
    assert choose_root([], tmp_path) is None


@pytest.mark.skipif(sys.platform != "win32", reason="drive letters are Windows paths")
def test_vscode_root_uri_with_encoded_drive_colon() -> None:
    # VS Code 1.145 sends workspace folders as file:///c%3A/... (lowercase drive, encoded colon).
    assert file_uri_to_path("file:///c%3A/work/my%20shop") == Path("C:/work/my shop")


_PUBLISHED_ANNOTATIONS = {  # as published before require-fastmcp-4-2 moved to MCP SDK v2 field names
    "list_resources": {"readOnlyHint": True},
    "read_resource": {"readOnlyHint": True},
    "rf_analyze": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
    "rf_debug": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    "rf_diagnose": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    "rf_discover": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    "rf_doc": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    "rf_repl": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
    "rf_report": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    "rf_results": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
    "rf_run": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
}


async def test_tool_annotations_are_published_with_their_mcp_names(tmp_path: Path) -> None:
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=tmp_path))) as client:
        published = {
            t.name: t.annotations.model_dump(by_alias=True, exclude_none=True)
            for t in await client.list_tools()
            if t.annotations
        }
    assert published == _PUBLISHED_ANNOTATIONS


# --- secure-remote-http: client-mode lock and root confinement on HTTP ---


def _no_process(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record every robotcode process start instead of running it."""
    import robotmcp.runner.cli_runner as cr
    import robotmcp.runner.session_runner as sr

    from robotmcp.runner.process import ProcessOutcome

    calls: list = []

    def fake(cmd, *args, **kwargs):
        if "stop" in cmd and "--project" in cmd:  # the server's own session cleanup at shutdown
            return ProcessOutcome(status="ok", returncode=0, stdout="", stderr="")
        if threading.current_thread().name == "rf-mcp-sweep":  # its sweep of saved output at start
            return ProcessOutcome(status="error", returncode=1, stdout="", stderr="")
        calls.append(cmd)
        raise AssertionError("no robotcode process may start")

    monkeypatch.setattr(cr, "run_process", fake)
    monkeypatch.setattr(sr, "run_process", fake)
    return calls


def _confined_project(tmp_path: Path) -> tuple[Path, ServerConfig]:
    root = (tmp_path / "proj").resolve()
    (root / "packages" / "web").mkdir(parents=True)
    (root / "robot.toml").write_text('paths = ["tests"]\n', encoding="utf-8")
    cfg = ServerConfig.from_env_and_args(
        argv=["--transport", "http", "--mode", "server", "--root", str(root)], env={}
    )
    return root, cfg


OUTSIDE_CALLS = [
    ("rf_discover", {"action": "read", "paths": ["../secret.txt"]}, "paths"),
    ("rf_discover", {"action": "tests", "paths": ["../other"]}, "paths"),
    ("rf_analyze", {"paths": ["../other"]}, "paths"),
    ("rf_run", {"paths": ["../other"]}, "paths"),
    ("rf_run", {"outputdir": "../out"}, "outputdir"),
    ("rf_run", {"output": "../../out.xml"}, "output"),
    ("rf_run", {"rerunfailed": "../full.xml"}, "rerunfailed"),
    ("rf_results", {"action": "summary", "output_path": "../x.xml"}, "output_path"),
    ("rf_results", {"action": "diff", "baseline": "../b.xml"}, "baseline"),
    ("rf_results", {"action": "merge", "merge_inputs": ["a.xml", "../b.xml"]}, "merge_inputs"),
    ("rf_results", {"action": "log", "extract_dir": "../../tmp/x"}, "extract_dir"),
    ("rf_repl", {"action": "save", "session_id": "repl-1", "save_path": "../x.robot"}, "save_path"),
    ("rf_repl", {"action": "start", "source": "../x.resource"}, "source"),
    ("rf_repl", {"action": "start", "variable_files": ["vars.py", "../v.py"]}, "variable_files"),
    ("rf_debug", {"action": "start", "breakpoints": ["../x.robot:3"]}, "breakpoints"),
    ("rf_debug", {"action": "start", "paths": ["../other"]}, "paths"),
    ("rf_doc", {"action": "lib", "library": "../lib.py"}, "library"),
]


@pytest.mark.parametrize(("tool", "args", "name"), OUTSIDE_CALLS, ids=[f"{t}-{n}" for t, _, n in OUTSIDE_CALLS])
async def test_http_path_outside_root_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, args: dict, name: str
) -> None:
    calls = _no_process(monkeypatch)
    _, cfg = _confined_project(tmp_path)
    async with Client(create_server(cfg)) as client:
        with pytest.raises(ToolError, match=f"`{name}`"):
            await client.call_tool(tool, args)
    assert calls == []


async def test_http_root_outside_startup_root_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _no_process(monkeypatch)
    _, cfg = _confined_project(tmp_path)
    async with Client(create_server(cfg)) as client:
        with pytest.raises(ToolError, match="`root`"):
            await client.call_tool("rf_discover", {"action": "read", "root": str(tmp_path), "paths": ["x"]})
        with pytest.raises(ToolError, match="`root`"):
            await client.call_tool("rf_run", {"root": str(tmp_path / "elsewhere"), "files": {"x.robot": "x"}})
    assert calls == []
    assert not (tmp_path / "elsewhere" / "x.robot").exists()


async def test_http_keyword_breakpoint_and_library_name_pass(tmp_path: Path) -> None:
    from robotmcp.guards import ToolGuards

    root, cfg = _confined_project(tmp_path)
    guards = ToolGuards(cfg)
    guards.check("rf_debug", {"breakpoints": ["Open Login Page", "tests/a.robot:12"]})
    guards.check("rf_doc", {"library": "Browser"})
    guards.check("rf_run", {"root": str(root / "packages" / "web"), "outputdir": "results"})


async def test_stdio_paths_are_not_confined(tmp_path: Path) -> None:
    from robotmcp.guards import ToolGuards

    cfg = ServerConfig.from_env_and_args(argv=["--mode", "server", "--root", str(tmp_path / "a")], env={})
    ToolGuards(cfg).check("rf_run", {"root": str(tmp_path / "b"), "outputdir": "../../out"})


async def test_client_mode_server_refuses_target_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _no_process(monkeypatch)
    cfg = ServerConfig.from_env_and_args(argv=["--mode", "client", "--root", str(tmp_path)], env={})
    async with Client(create_server(cfg)) as client:
        for tool, args in [
            ("rf_run", {"by_longname": ["T.A"]}),
            ("rf_repl", {"action": "start"}),
            ("rf_debug", {"action": "start"}),
            ("rf_discover", {"action": "tests"}),
            ("rf_analyze", {}),
            ("rf_doc", {"library": "Browser"}),
            ("rf_results", {"action": "summary"}),
        ]:
            with pytest.raises(ToolError, match="client mode"):
                await client.call_tool(tool, {**args, "target": "server"})
        res = await client.call_tool("rf_run", {"by_longname": ["T.A"]})
        assert res.data["mode"] == "client"
    assert calls == []


async def test_client_mode_paths_are_not_confined_on_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _no_process(monkeypatch)
    cfg = ServerConfig.from_env_and_args(
        argv=["--transport", "http", "--mode", "client", "--root", str(tmp_path)], env={}
    )
    async with Client(create_server(cfg)) as client:
        res = await client.call_tool("rf_run", {"root": "C:/Users/dev/shop", "outputdir": "../out"})
    assert res.data["mode"] == "client"
    assert "C:/Users/dev/shop" in res.data["shell_command"]
    assert calls == []


async def test_server_mode_still_returns_command_on_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _no_process(monkeypatch)
    cfg = ServerConfig.from_env_and_args(argv=["--mode", "server", "--root", str(tmp_path)], env={})
    async with Client(create_server(cfg)) as client:
        res = await client.call_tool("rf_run", {"by_longname": ["T.A"], "target": "client"})
    assert res.data["mode"] == "client"
    assert calls == []


def test_confined_server_ignores_outside_mcp_roots(tmp_path: Path) -> None:
    from robotmcp.guards import jail_roots

    root, cfg = _confined_project(tmp_path)
    inside = root / "packages" / "web"
    assert jail_roots(cfg, [Path("C:/Users/dev/shop") if sys.platform == "win32" else Path("/home/dev/shop"), inside]) == [inside]
    stdio = ServerConfig.from_env_and_args(argv=["--root", str(root)], env={})
    assert jail_roots(stdio, [tmp_path]) == [tmp_path]


# --- fix-command-and-hint-bugs section 3: a merge with failed tests is a completed merge ---


async def test_merge_with_failed_tests_is_completed(tmp_path: Path) -> None:
    (tmp_path / "robot.toml").write_text('paths = ["tests"]\n', encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "shop.robot").write_text(
        "*** Test Cases ***\nOk One\n    Log    ok\nBroken One\n    Fail    first\nBroken Two\n    Fail    second\n",
        encoding="utf-8",
    )
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=tmp_path))) as client:
        full = await client.call_tool("rf_run", {"outputdir": "results", "output": "full.xml"})
        assert full.data["exit_code"] == 2, full.data
        rerun = await client.call_tool(
            "rf_run", {"outputdir": "results", "output": "rerun1.xml", "rerunfailed": "results/full.xml"}
        )
        assert rerun.data["exit_code"] == 2, rerun.data
        merged = await client.call_tool(
            "rf_results",
            {"action": "merge", "merge_inputs": ["results/full.xml", "results/rerun1.xml"],
             "output_path": "results/merged.xml"},
        )
        data = merged.data
        assert data["exit_code"] == 2
        assert "Merged into 'results/merged.xml'" in data["instruction"] and "rf_results(output_path=" in data["instruction"]
        assert "It holds 2 failed tests." in data["instruction"]
        assert not data.get("hints")
        assert (tmp_path / "results" / "merged.xml").is_file()

        (tmp_path / "results" / "notes.xml").write_text("not a result", encoding="utf-8")
        bad = await client.call_tool(
            "rf_results",
            {"action": "merge", "merge_inputs": ["results/full.xml", "results/notes.xml"],
             "output_path": "results/merged2.xml"},
        )
        assert bad.data["exit_code"] == 252, bad.data
        assert "Merged into" not in (bad.data.get("instruction") or "")
        assert bad.data.get("hints")


# --- central-client-mode: rf_report ---------------------------------------------------------------

# Console output of a real client-mode run, as Copilot CLI reported it in the 2026-12-12 round-3 experiment.
REPORTED_FAIL = r"""==============================================================================
Demo
==============================================================================
Report Back Check                                                     | FAIL |
MARK-c9bfdaa9
------------------------------------------------------------------------------
Demo                                                                  | FAIL |
1 test, 0 passed, 1 failed
==============================================================================
Output: C:\Users\dev\shop\results\output.xml
Log: C:\Users\dev\shop\results\log.html
Report: C:\Users\dev\shop\results\report.html"""

REPORTED_PASS = """==============================================================================
Shop
==============================================================================
Checkout                                                              | PASS |
------------------------------------------------------------------------------
Login                                                                 | PASS |
------------------------------------------------------------------------------
Shop                                                                  | PASS |
2 tests, 2 passed, 0 failed
=============================================================================="""


def _client_server(tmp_path: Path, **kwargs):
    return create_server(ServerConfig(execution_mode="client", workspace_root=tmp_path, **kwargs))


async def test_report_failing_run(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path)) as client:
        res = await client.call_tool("rf_report", {"exit_code": 1, "output": REPORTED_FAIL})
    data = res.data
    assert data["outcome"].startswith("FAIL: 1 test, 0 passed, 1 failed.")
    assert data["failures"] == ["Report Back Check: MARK-c9bfdaa9"]
    assert data["reported_by_client"] is True and data["mode"] == "client"
    assert "Report Back Check" not in json.dumps({k: v for k, v in data.items() if k != "failures"})  # no echo


async def test_report_passing_run(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path)) as client:
        res = await client.call_tool("rf_report", {"exit_code": 0, "output": REPORTED_PASS})
    assert res.data["outcome"] == "PASS: 2 tests, 2 passed, 0 failed"
    assert "failures" not in res.data and "hints" not in res.data


async def test_report_dry_run(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path)) as client:
        res = await client.call_tool(
            "rf_report", {"exit_code": 0, "output": REPORTED_PASS, "command": "robotcode robot --dryrun -bl Shop"}
        )
    assert res.data["outcome"].startswith("PASS (dry run")


async def test_report_failed_repl_send_gets_server_mode_hints(tmp_path: Path) -> None:
    from robotmcp.hints import HintContext
    from robotmcp.runner.cli_runner import CliRunner

    text = "[ FAIL ] No keyword with name 'Clik' found."
    async with Client(_client_server(tmp_path)) as client:
        res = await client.call_tool("rf_report", {"exit_code": 1, "output": text, "operation": "repl", "command": "Clik"})
    server_mode = CliRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path)).hints_for(None).diagnose(
        HintContext(keyword="Clik", error_text=text), kind="runtime"
    )
    assert [h["id"] for h in res.data["hints"]] == [h.id for h in server_mode]
    assert res.data["hints"]


async def test_report_streak_after_three_failing_runs(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path)) as client:
        for _ in range(2):
            res = await client.call_tool("rf_report", {"exit_code": 1, "output": REPORTED_FAIL})
            assert "instruction" not in res.data
        third = await client.call_tool("rf_report", {"exit_code": 1, "output": REPORTED_FAIL})
    assert "Report Back Check failed in 3 runs in a row" in third.data["instruction"]
    assert "rf_debug" in third.data["instruction"]


async def test_report_streaks_are_per_developer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import robotmcp.server as server_module

    who = {"id": "alice"}
    monkeypatch.setattr(server_module, "caller_identity", lambda: who["id"])
    async with Client(_client_server(tmp_path)) as client:
        for dev in ("alice", "alice", "bob"):
            who["id"] = dev
            res = await client.call_tool("rf_report", {"exit_code": 1, "output": REPORTED_FAIL})
            assert "instruction" not in res.data, dev
        who["id"] = "alice"
        third = await client.call_tool("rf_report", {"exit_code": 1, "output": REPORTED_FAIL})
    assert "3 runs in a row" in third.data["instruction"]


async def test_report_uses_the_central_hints_file(tmp_path: Path) -> None:
    team = tmp_path / "team-hints.toml"
    team.write_text(
        '[[hints]]\nid = "team-mark"\ntitle = "Team rule"\nerror_pattern = "MARK-[0-9a-f]+"\n'
        'message = "Ask the team."\nrelevance = 99\n',
        encoding="utf-8",
    )
    async with Client(_client_server(tmp_path, hints_file=team)) as client:
        res = await client.call_tool("rf_report", {"exit_code": 1, "output": REPORTED_FAIL})
    assert res.data["hints"][0]["id"] == "team-mark"


async def test_report_parses_the_ends_of_a_huge_output(tmp_path: Path) -> None:
    from robotmcp.server import REPORT_HEAD_CHARS, REPORT_TAIL_CHARS

    filler = ("x" * 99 + "\n") * ((REPORT_HEAD_CHARS + REPORT_TAIL_CHARS) // 100 + 30_000)
    huge = REPORTED_FAIL.split("Demo                                                                  | FAIL |")[0] + filler + (
        "Demo                                                                  | FAIL |\n1 test, 0 passed, 1 failed\n"
    )
    assert len(huge) > 5_000_000
    async with Client(_client_server(tmp_path)) as client:
        res = await client.call_tool("rf_report", {"exit_code": 1, "output": huge})
    assert res.data["outcome"].startswith("FAIL: 1 test, 0 passed, 1 failed.")
    assert "skipped" in res.data["note"]
    assert res.data["failures"] == ["Report Back Check: MARK-c9bfdaa9"]


async def test_client_mode_instructions_name_the_environment_report_and_stop(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path)) as client:
        run = (await client.call_tool("rf_run", {"by_longname": ["Shop.Checkout"]})).data["instruction"]
        repl_start = (await client.call_tool("rf_repl", {"action": "start"})).data["instruction"]
        repl_send = (await client.call_tool("rf_repl", {"action": "send", "session_id": "repl-1",
                                                       "statement": "Log    x"})).data["instruction"]
        debug_start = (await client.call_tool("rf_debug", {"action": "start", "by_longname": ["Shop.Checkout"]})).data
        debug_send = (await client.call_tool("rf_debug", {"action": "send", "session_id": "debug-1",
                                                         "command": ".vars --user"})).data["instruction"]
        discover = (await client.call_tool("rf_discover", {"action": "tests"})).data["instruction"]
    for text in (run, repl_start, repl_send, debug_start["instruction"], debug_send, discover):
        assert ".venv/bin/robotcode" in text and r".venv\Scripts\robotcode.exe" in text and "uv run robotcode" in text
        assert "Never install or upgrade packages" in text and "pip install" in text and "older than 2.9.0" in text and "dev230" not in text
    assert "rf_report" in run and "operation='run'" in run
    assert "operation='repl'" in repl_send and "operation='debug'" in debug_send
    assert "rf_repl action='stop'" in repl_start
    debug_text = debug_start["instruction"]
    assert "rf_debug action='stop'" in debug_text
    assert "Can't create the files of the session" in debug_text and "No session '<id>' is open" in debug_text
    assert "robotcode session list" in debug_text and debug_start.get("fallback_command")
    assert "rf_diagnose" in discover


# --- central-client-mode 4.3: the container argument -------------------------------------------


CONTAINER_CALLS = [
    ("rf_discover", {"action": "tests"}),
    ("rf_analyze", {}),
    ("rf_doc", {"library": "Browser"}),
    ("rf_run", {"by_longname": ["Shop.Checkout"]}),
    ("rf_results", {"action": "summary"}),
    ("rf_repl", {"action": "start"}),
    ("rf_debug", {"action": "start", "by_longname": ["Shop.Checkout"]}),
]


@pytest.mark.parametrize(("tool", "args"), CONTAINER_CALLS, ids=[t for t, _ in CONTAINER_CALLS])
async def test_container_argument_wraps_client_commands(tmp_path: Path, tool: str, args: dict) -> None:
    async with Client(_client_server(tmp_path, default_shell="bash")) as client:
        res = await client.call_tool(tool, {**args, "container": "rf-shop", "root": "/work/packages/web"})
    cmd = res.data["shell_command"]
    assert cmd.startswith("docker exec -e 'ROBOTCODE_FORCE_AI_AGENT=1'"), cmd
    assert "-w /work/packages/web rf-shop robotcode" in cmd and " -r " not in cmd


async def test_container_default_workdir_and_batched_send(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path, default_shell="powershell")) as client:
        res = await client.call_tool("rf_repl", {"action": "send", "session_id": "repl-1", "container": "wsl-docker:rf",
                                                 "statement": "${x}=    Set Variable    1\n.vars --user"})
    cmd = res.data["shell_command"]
    assert cmd.count("wsl --exec docker exec") == 2 and " && " in cmd and "$env:" not in cmd
    assert "-w /work rf robotcode" in cmd


async def test_container_in_server_mode_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _no_process(monkeypatch)
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=tmp_path))) as client:
        with pytest.raises(ToolError, match="client mode only"):
            await client.call_tool("rf_run", {"container": "rf-shop"})
    assert calls == []


async def test_invalid_container_is_refused(tmp_path: Path) -> None:
    async with Client(_client_server(tmp_path)) as client:
        with pytest.raises(ToolError, match="container"):
            await client.call_tool("rf_run", {"container": "--privileged"})
