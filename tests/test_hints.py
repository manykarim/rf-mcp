"""Unit tests for the RobotCode-native error hinting engine."""

from __future__ import annotations

import os
from pathlib import Path

from fastmcp.client import Client

from robotmcp.config import ServerConfig
from robotmcp.hints import HintContext, HintEngine
from robotmcp.server import create_server


def test_browser_evaluate_js_single_arg_hint() -> None:
    engine = HintEngine()
    hints = engine.diagnose(
        HintContext(
            keyword="Evaluate JavaScript    () => document.title",
            error_text="[ FAIL ] Error: Evaluating JavaScript: Unexpected token '=' in selector",
        )
    )
    assert len(hints) >= 1
    assert "Evaluate JavaScript    ${None}    () => document.title" in hints[0].fix_examples


def test_browser_strict_mode_violation_hint() -> None:
    engine = HintEngine()
    hints = engine.diagnose(
        HintContext(
            keyword="Click    css=.btn",
            error_text="Error: locator.click: Error: strict mode violation: locator('.btn') resolved to 3 elements",
        )
    )
    assert len(hints) >= 1
    assert hints[0].id == "browser-strict-mode-violation"
    assert any("Get Aria Snapshot" in ex for ex in hints[0].fix_examples)
    assert any("nth=0" in ex for ex in hints[0].fix_examples)


def test_repl_section_header_hint() -> None:
    engine = HintEngine()
    hints = engine.diagnose(
        HintContext(
            keyword="*** Settings ***",
            error_text="[ FAIL ] No keyword with name '*** Settings ***' found.",
        )
    )
    assert len(hints) >= 1
    assert hints[0].id == "repl-section-header"
    assert any("Import Library" in ex for ex in hints[0].fix_examples)


def test_requests_and_dict_bracket_hint() -> None:
    engine = HintEngine()
    hints = engine.diagnose(
        HintContext(
            keyword="Log    ${resp.body}",
            error_text="Resolving variable '${resp.body}' failed: AttributeError: 'dict' object has no attribute 'body'",
        )
    )
    assert len(hints) >= 1
    assert hints[0].id == "rf-dict-bracket-access"
    assert any("${data}[key]" in ex for ex in hints[0].fix_examples)


def test_custom_project_hints_toml_override(tmp_path: Path) -> None:
    hints_toml = tmp_path / "hints.toml"
    hints_toml.write_text(
        """
[[hints]]
id = "corp-sso-expired"
title = "Corporate SSO token expired"
error_pattern = "CorpAuthExpiredError"
keyword_pattern = ".*"
message = "Refresh the SSO token using the Auth resource."
fix_examples = ["Import Resource    resources/auth.resource", "Refresh SSO Token"]
relevance = 99
""",
        encoding="utf-8",
    )
    engine = HintEngine(hints_file=hints_toml)
    hints = engine.diagnose(
        HintContext(
            keyword="Call Internal Endpoint",
            error_text="[ FAIL ] CorpAuthExpiredError: token TTL exceeded",
        )
    )
    assert len(hints) >= 1
    assert hints[0].id == "corp-sso-expired"
    assert hints[0].relevance == 99
    assert "Refresh SSO Token" in hints[0].fix_examples


# --- fix-command-and-hint-bugs section 4: hints come from the call's project ---------------------

_RULE = """
[[hints]]
id = "{id}"
title = "{title}"
error_pattern = "{pattern}"
message = "{message}"
relevance = 99
"""


def _project(root: Path, failure: str, rule_id: str | None = None, pattern: str = "CorpAuthExpiredError") -> Path:
    (root / "tests").mkdir(parents=True)
    (root / "robot.toml").write_text('paths = ["tests"]\n', encoding="utf-8")
    (root / "tests" / "t.robot").write_text(f"*** Test Cases ***\nBroken\n    Fail    {failure}\n", encoding="utf-8")
    if rule_id:
        _write_rule(root, rule_id, pattern)
    return root


def _write_rule(root: Path, rule_id: str, pattern: str) -> None:
    (root / ".robotframework").mkdir(exist_ok=True)
    (root / ".robotframework" / "hints.toml").write_text(
        _RULE.format(id=rule_id, title=f"Rule {rule_id}", pattern=pattern, message=f"Hint from {rule_id}."),
        encoding="utf-8",
    )


def _ids(data: dict) -> list[str]:
    return [h["id"] for h in data.get("hints") or []]


async def test_rf_run_into_a_second_project_uses_its_hints(tmp_path: Path) -> None:
    a = _project(tmp_path / "a", "CorpAuthExpiredError: token TTL", rule_id="a-rule", pattern="NothingMatches")
    b = _project(tmp_path / "b", "CorpAuthExpiredError: token TTL", rule_id="b-rule")
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=a))) as client:
        res = await client.call_tool("rf_run", {"root": str(b)})
    assert "b-rule" in _ids(res.data) and "a-rule" not in _ids(res.data)


async def test_edited_hints_file_applies_on_the_next_call(tmp_path: Path) -> None:
    root = _project(tmp_path / "p", "CorpAuthExpiredError: token TTL")
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=root))) as client:
        first = await client.call_tool("rf_run", {})
        assert "late-rule" not in _ids(first.data)
        _write_rule(root, "late-rule", "CorpAuthExpiredError")
        second = await client.call_tool("rf_run", {})
    assert "late-rule" in _ids(second.data)


async def test_broken_project_hints_warn_once_and_keep_builtin_hints(tmp_path: Path) -> None:
    root = _project(tmp_path / "p", "Keyword 'Clik' not found.")
    (root / ".robotframework").mkdir()
    (root / ".robotframework" / "hints.toml").write_text('[[hints]]\nerror_pattern = "(?i)!=\\s*180"\n', encoding="utf-8")
    async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=root))) as client:
        first = await client.call_tool("rf_diagnose", {"error_text": "No keyword with name 'Clik' found.", "root": str(root)})
        second = await client.call_tool("rf_diagnose", {"error_text": "No keyword with name 'Clik' found.", "root": str(root)})
    assert "hints.toml" in first.data["warning"]
    assert "warning" not in second.data
    assert first.data["hints_count"] >= 1  # built-in rules still apply


async def test_hints_file_option_wins_over_project_file(tmp_path: Path) -> None:
    root = _project(tmp_path / "p", "CorpAuthExpiredError: token TTL", rule_id="project-rule")
    team = tmp_path / "team-hints.toml"
    team.write_text(
        _RULE.format(id="team-rule", title="Team", pattern="CorpAuthExpiredError", message="Team hint."),
        encoding="utf-8",
    )
    cfg = ServerConfig(execution_mode="server", workspace_root=root, hints_file=team)
    async with Client(create_server(cfg)) as client:
        res = await client.call_tool("rf_run", {})
    assert "team-rule" in _ids(res.data) and "project-rule" not in _ids(res.data)


def test_hint_engine_cache_follows_file_version(tmp_path: Path) -> None:
    from robotmcp.runner.cli_runner import CliRunner

    root = _project(tmp_path / "p", "x", rule_id="v1")
    runner = CliRunner(ServerConfig(execution_mode="server", workspace_root=root))
    first = runner.hints_for(root)
    assert runner.hints_for(root) is first  # unchanged file: cached
    hints_file = root / ".robotframework" / "hints.toml"
    hints_file.write_text(hints_file.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    os.utime(hints_file, ns=(hints_file.stat().st_atime_ns, hints_file.stat().st_mtime_ns + 1_000_000))
    assert runner.hints_for(root) is not first
    no_file = _project(tmp_path / "q", "x")
    assert runner.hints_for(no_file) is runner.hints_for(tmp_path)  # shared built-in engine


# --- central-client-mode 3.3: too-old and missing robotcode -------------------------------------


def test_robotcode_too_old_hint() -> None:
    from robotmcp.runner.environment import MIN_ROBOTCODE

    engine = HintEngine()
    for text in ("Error: No such command 'session'.", "Error: No such command 'repl'."):
        hints = engine.diagnose(HintContext(keyword="robotcode", error_text=text))
        assert hints and hints[0].id == "robotcode-too-old", text
        assert f"older than {MIN_ROBOTCODE} " in hints[0].message and f'>={MIN_ROBOTCODE}"' in hints[0].message
        assert "Do not install or upgrade it yourself" in hints[0].message


def test_robotcode_not_on_path_hint_matches_bash_and_forbids_installing() -> None:
    hints = HintEngine().diagnose(
        HintContext(keyword="robotcode", error_text="/usr/bin/bash: line 1: robotcode: command not found")
    )
    assert hints and hints[0].id == "rf-robotcode-not-on-path"
    assert "Do not install or upgrade packages" in hints[0].message and "uv run robotcode" in hints[0].message


# --- repl-web-exploration D7: styled inputs and exploration timeouts -------------------------

STYLED_RADIO = """[ FAIL ] TimeoutError: locator.click: Timeout 10000ms exceeded.
Call log:
  - waiting for locator('#gendermale')
    - locator resolved to <input value="Male" type="radio" id="gendermale" name="Gender"/>
  - attempting click action
    - element is visible, enabled and stable
    - <span class="ideal-radio"></span> intercepts pointer events
  - retrying click action"""
OVERLAY = """[ FAIL ] TimeoutError: locator.click: Timeout 10000ms exceeded.
Call log:
    - <div class="modal-backdrop fade show"></div> intercepts pointer events"""
TIMEOUT = """[ FAIL ] TimeoutError: locator.click: Timeout 10000ms exceeded.
Call log:
  - waiting for locator('#no-such-button')"""


def _hint_ids(error_text: str, kind: str) -> list[str]:
    return [h.id for h in HintEngine().diagnose(HintContext(keyword="Click    css=#gendermale", error_text=error_text),
                                                kind=kind)]  # type: ignore[arg-type]


def test_styled_radio_gets_the_label_text_and_force_alternatives() -> None:
    hints = HintEngine().diagnose(HintContext(keyword="Click    css=#gendermale", error_text=STYLED_RADIO), kind="session")
    assert hints[0].id == "browser-pointer-intercepted"
    text = hints[0].message + " ".join(hints[0].fix_examples)
    assert "css=label:has(#" in text and 'text="' in text and "force=True" in text and "role=radio" in text
    assert "browser-click-intercepted" not in _hint_ids(STYLED_RADIO, "session")  # not the overlay advice as well


def test_overlay_keeps_the_overlay_hint() -> None:
    assert _hint_ids(OVERLAY, "runtime")[0] == "browser-click-intercepted"
    assert "browser-pointer-intercepted" not in _hint_ids(OVERLAY, "runtime")


def test_exploration_timeout_hint_only_for_sessions() -> None:
    assert "browser-explore-timeout" in _hint_ids(TIMEOUT, "session")
    assert "browser-explore-timeout" not in _hint_ids(TIMEOUT, "runtime")  # rf_run output
    session_hint = next(h for h in HintEngine().diagnose(HintContext(keyword="Click", error_text=TIMEOUT), kind="session")
                        if h.id == "browser-explore-timeout")
    assert "Set Browser Timeout    3s" in session_hint.fix_examples and "saved test" in session_hint.message
    # session output still gets the runtime rules
    assert "browser-locator-timeout" in _hint_ids(TIMEOUT, "session")


def test_no_builtin_hint_teaches_a_whole_page_snapshot() -> None:
    from robotmcp.hints.builtin_rules import BUILTIN_HINT_RULES

    for rule in BUILTIN_HINT_RULES:
        text = rule.message + " ".join(rule.fix_examples)
        assert "Get Aria Snapshot    css=body" not in " ".join(rule.fix_examples), rule.id
        assert "css=main" not in text, rule.id


def test_builtin_guidance_teaches_scoped_snapshots() -> None:
    import re as _re

    from robotmcp.hints.builtin_rules import BUILTIN_HINT_RULES

    skills = Path(__file__).resolve().parents[1] / "src" / "robotmcp" / "skills" / "builtin"
    texts = {str(p.relative_to(skills)): p.read_text(encoding="utf-8") for p in skills.rglob("*.md")}
    texts.update({r.id: r.message + "\n" + "\n".join(r.fix_examples) for r in BUILTIN_HINT_RULES})
    for name, text in texts.items():
        assert "css=main" not in text, name
        for m in _re.finditer(r"css=body", text):
            around = text[max(0, m.start() - 160):m.end() + 160]
            assert "first look" in around, (name, around)
    locators = texts[str(Path("rf-locators") / "SKILL.md")]
    assert 'rf_repl action="find"' in locators and "id=<form id>" in locators


def test_builtin_guidance_teaches_searching_saved_output() -> None:
    # repl-output-files: large output goes to files; no guidance mentions the retired `output` argument
    from robotmcp.hints.builtin_rules import BUILTIN_HINT_RULES

    skills = Path(__file__).resolve().parents[1] / "src" / "robotmcp" / "skills" / "builtin"
    texts = {str(p.relative_to(skills)): p.read_text(encoding="utf-8") for p in skills.rglob("*.md")}
    texts.update({r.id: r.message + "\n" + "\n".join(r.fix_examples) for r in BUILTIN_HINT_RULES})
    for name, text in texts.items():
        assert 'output="full"' not in text and "output='full'" not in text, name
    locators = texts[str(Path("rf-locators") / "SKILL.md")]
    assert "grep -n -i" in locators and "Select-String" in locators and "output_files" in locators
    authoring = texts[str(Path("rf-robotcode") / "references" / "repl-authoring.md")]
    assert "### Large output" in authoring and "${source}=    Get Page Source" in authoring
