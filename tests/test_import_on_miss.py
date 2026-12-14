"""Import on a missing keyword (repl-web-exploration D4): the keyword index and the REPL retry."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from robotmcp.config import ServerConfig
from robotmcp.runner import session_runner as sr
from robotmcp.runner.keyword_index import STANDARD_LIBRARIES, KeywordIndex, candidate_libraries, normalize, run_libdoc
from robotmcp.runner.process import ProcessOutcome
from robotmcp.runner.session_runner import SessionRunner

DOCS = {"Browser": ["New Browser", "New Page", "Go To", "Get Text"], "SeleniumLibrary": ["Open Browser", "Go To", "Get Text"],
        "String": ["Get Line Count"]}


def _index(calls: list, result: dict | None = DOCS) -> KeywordIndex:
    def runner(interpreter, libraries, cwd, budget):
        calls.append((interpreter, tuple(libraries), budget))
        return None if result is None else {lib: result.get(lib) for lib in libraries}

    return KeywordIndex(runner=runner, budget=5)


def _providers(index: KeywordIndex, keyword: str, fingerprint: tuple = ("a",)) -> list[str] | None:
    return index.providers(keyword, interpreter=Path("py"), libraries=["Browser", "SeleniumLibrary", "String"],
                           fingerprint=fingerprint, cwd=Path("."))


def test_index_finds_providers_by_normalized_name_and_caches() -> None:
    calls: list = []
    index = _index(calls)
    assert _providers(index, "new_browser") == ["Browser"]
    assert _providers(index, "GO TO") == ["Browser", "SeleniumLibrary"]
    assert _providers(index, "Add Numbrs") == []
    assert _providers(index, "Browser.Get Text") == ["Browser"]  # the library is named
    assert len(calls) == 1  # built once
    _providers(index, "New Page", fingerprint=("b",))  # a package was installed or removed
    assert len(calls) == 2


def test_index_past_the_budget_gives_no_answer_and_is_not_retried() -> None:
    calls: list = []
    index = _index(calls, result=None)
    assert _providers(index, "New Browser") is None
    assert _providers(index, "New Page") is None
    assert len(calls) == 1 and calls[0][2] == 5


def test_candidates_are_catalogue_libraries_of_installed_packages_and_standard_ones() -> None:
    catalog = [("Browser", "robotframework-browser"), ("SeleniumLibrary", "robotframework-seleniumlibrary"),
               ("AppiumLibrary", "robotframework-appiumlibrary")]
    found = candidate_libraries({"robotframework_browser": "21.0.0", "robotframework-seleniumlibrary": "6.9"}, catalog)
    assert found == ["Browser", "SeleniumLibrary", *STANDARD_LIBRARIES]
    assert normalize("New_Browser ") == "newbrowser"


# ------------------------------------------------------------------------------------- the REPL retry


class FakeSession:
    """`robotcode session send` answers: a missing keyword fails until its library was imported."""

    def __init__(self, provides: dict[str, str]):
        self.provides = provides  # keyword -> library
        self.imported: set[str] = set()
        self.sent: list[str] = []

    def __call__(self, args, **kwargs):
        statement = args[-1]
        self.sent.append(statement)
        if statement.startswith("Import Library"):
            self.imported.add(statement.split()[-1])
            return self._answer("passed", "")
        for line in statement.split("\n"):
            kw = line.split("    ")[0].strip()
            if kw in self.provides and self.provides[kw] not in self.imported:
                return self._answer("failed", f"[ FAIL ] No keyword with name '{kw}' found.")
        return self._answer("passed", f"[ INFO ] ran {statement.splitlines()[0]}")

    @staticmethod
    def _answer(status: str, output: str) -> ProcessOutcome:
        return ProcessOutcome("ok", 0 if status == "passed" else 1,
                              json.dumps({"id": "repl-1", "status": status, "output": output}), "")


def _runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session: FakeSession, providers: dict) -> SessionRunner:
    monkeypatch.setattr(sr, "run_process", session)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    monkeypatch.setattr(runner, "keyword_providers", lambda kw, root=None: providers.get(kw, []))
    return runner


def test_new_browser_imports_browser_and_sends_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession({"New Browser": "Browser"})
    runner = _runner(tmp_path, monkeypatch, session, {"New Browser": ["Browser"]})
    res = runner.run_repl("send", session_id="repl-1", statement="Log    hi\nNew Browser    chromium    headless=True")
    assert res.status == "passed", res
    statement = "Log    hi\nNew Browser    chromium    headless=True"
    assert session.sent == [statement, "Import Library    Browser", statement]  # the whole send again: `.save` keeps it
    assert "rf-mcp imported Browser for 'New Browser'" in (res.instruction or "")
    assert "`Library    Browser` in *** Settings ***" in (res.instruction or "")


def test_ambiguous_keyword_names_the_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession({"Go To": "Browser"})
    runner = _runner(tmp_path, monkeypatch, session, {"Go To": ["Browser", "SeleniumLibrary"]})
    res = runner.run_repl("send", session_id="repl-1", statement="Go To    https://example.com")
    assert res.status == "failed" and session.sent == ["Go To    https://example.com"]
    assert "Browser, SeleniumLibrary" in (res.instruction or "")


def test_unknown_keyword_is_returned_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession({"Add Numbrs": "nowhere"})
    runner = _runner(tmp_path, monkeypatch, session, {})
    res = runner.run_repl("send", session_id="repl-1", statement="Add Numbrs    1    2")
    assert res.status == "failed" and len(session.sent) == 1 and "imported" not in (res.instruction or "")


def test_second_failure_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the index says Browser, but the session still has no such keyword after the import
    session = FakeSession({"New Browser": "NotReallyBrowser"})
    runner = _runner(tmp_path, monkeypatch, session, {"New Browser": ["Browser"]})
    res = runner.run_repl("send", session_id="repl-1", statement="New Browser    chromium")
    assert res.status == "failed"
    assert session.sent == ["New Browser    chromium", "Import Library    Browser", "New Browser    chromium"]


def test_batch_parts_import_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession({"New Browser": "Browser", "New Page": "Browser"})
    runner = _runner(tmp_path, monkeypatch, session, {"New Browser": ["Browser"], "New Page": ["Browser"]})
    res = runner.run_repl("send", session_id="repl-1", statement="New Browser    chromium\n.vars --user\nNew Page    x")
    assert res.status == "passed", res
    assert session.sent.count("Import Library    Browser") == 1


def test_client_mode_does_not_import(tmp_path: Path) -> None:
    runner = SessionRunner(ServerConfig(execution_mode="client", workspace_root=tmp_path))
    res = runner.run_repl("send", session_id="repl-1", statement="New Browser")
    assert res.mode == "client" and res.command[-1] == "New Browser"


# ------------------------------------------------------------------------------------- real libdoc

PARITY_PYTHON = os.environ.get("RF_MCP_WEB_PYTHON")


@pytest.mark.skipif(not PARITY_PYTHON, reason="set RF_MCP_WEB_PYTHON to a Python with Browser and SeleniumLibrary")
def test_libdoc_index_on_a_web_environment(tmp_path: Path) -> None:
    index = KeywordIndex()
    libs = ["Browser", "SeleniumLibrary", *STANDARD_LIBRARIES]
    kw = dict(interpreter=Path(PARITY_PYTHON or ""), libraries=libs, fingerprint=("web",), cwd=tmp_path)
    assert index.providers("New Browser", **kw) == ["Browser"]
    assert index.providers("Go To", **kw) == ["Browser", "SeleniumLibrary"]
    assert index.providers("Get Line Count", **kw) == ["String"]


@pytest.mark.skipif(not (shutil.which("robotcode", path=str(Path(sys.executable).parent)) or shutil.which("robotcode")),
                    reason="needs robotcode")
def test_libdoc_runner_documents_standard_libraries(tmp_path: Path) -> None:
    data = run_libdoc(Path(sys.executable), ["String", "NoSuchLibraryXyz"], tmp_path, 60)
    assert data is not None and "Get Line Count" in (data["String"] or []) and data["NoSuchLibraryXyz"] is None


@pytest.mark.skipif(not (shutil.which("robotcode", path=str(Path(sys.executable).parent)) or shutil.which("robotcode")),
                    reason="needs robotcode")
def test_save_after_import_on_miss_puts_the_library_in_settings(tmp_path: Path) -> None:
    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=tmp_path))
    start = runner.run_repl("start", root=str(tmp_path))
    assert start.status == "passed" and start.session_id, start.output
    try:
        sent = runner.run_repl("send", session_id=start.session_id, root=str(tmp_path),
                               statement="Log    before\n${n}=    Get Line Count    one")
        assert sent.status == "passed", (sent.output, sent.instruction)
        assert "rf-mcp imported String for 'Get Line Count'" in (sent.instruction or "")
        saved = runner.run_repl("save", session_id=start.session_id, save_path=str(tmp_path / "saved.robot"),
                                test_name="Saved", root=str(tmp_path))
        assert saved.status == "passed", saved.output
    finally:
        runner.run_repl("stop", session_id=start.session_id, root=str(tmp_path))
    text = (tmp_path / "saved.robot").read_text(encoding="utf-8")
    settings, _, tests = text.partition("*** Test Cases ***")
    assert "Library    String" in settings and "Import Library" not in text
    assert "Log    before" in tests and "Get Line Count" in tests
