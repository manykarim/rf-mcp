"""robotcode-project-config: robotcode resolves the project configuration; rf-mcp passes `-dp .`, not its own `.`."""

from __future__ import annotations

from pathlib import Path

import pytest

from robotmcp.config import ServerConfig
from robotmcp.runner.cli_runner import CliRunner
from robotmcp.runner.session_runner import SessionRunner

SUITE = "*** Test Cases ***\n{name}\n    [Tags]    {tag}\n    Log    x\n"


def _project(root: Path, config: dict[str, str]) -> Path:
    """A project with `suites/a.robot` (test `T`) and a stray `stray.robot` (test `Stray`) next to `config` files."""
    (root / "suites").mkdir(parents=True)
    (root / "suites" / "a.robot").write_text(SUITE.format(name="T", tag="configured"), encoding="utf-8")
    (root / "stray.robot").write_text(SUITE.format(name="Stray", tag="stray"), encoding="utf-8")
    for name, text in config.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


PYPROJECT_ONLY = {"pyproject.toml": '[tool.robot]\npaths = ["suites"]\n'}
DEFAULT_PROFILE_ONLY = {"robot.toml": 'default-profiles = ["ci"]\n[profiles.ci]\npaths = ["suites"]\n'}


def _discover(root: Path, action: str = "tests", **kwargs) -> dict:
    runner = CliRunner(ServerConfig(execution_mode="server", workspace_root=root))
    res = runner.execute(runner.build_discover_args(action, **kwargs))
    assert res.exit_code == 0, res
    assert isinstance(res.data, dict)
    return res.data


def _longnames(data: dict) -> set[str]:
    return {item["longname"].rsplit(".", 1)[-1] for item in data["items"]}


@pytest.mark.parametrize("config", [PYPROJECT_ONLY, DEFAULT_PROFILE_ONLY], ids=["pyproject", "default-profile"])
def test_configured_paths_are_honoured_without_agent_paths(tmp_path: Path, config: dict[str, str]) -> None:
    root = _project(tmp_path / "p", config)
    assert _longnames(_discover(root)) == {"T"}
    assert set(_discover(root, "tags")["tags"]) == {"configured"}


def test_no_configured_paths_uses_the_root(tmp_path: Path) -> None:
    root = _project(tmp_path / "p", {})
    assert _longnames(_discover(root)) == {"T", "Stray"}
    assert set(_discover(root, "tags")["tags"]) == {"configured", "stray"}


def test_agent_paths_replace_the_configured_ones(tmp_path: Path) -> None:
    root = _project(tmp_path / "p", PYPROJECT_ONLY)
    assert _longnames(_discover(root, paths=["stray.robot"])) == {"Stray"}


def test_debug_session_without_paths_runs_the_configured_suite(tmp_path: Path) -> None:
    """robotcode passes the global `-dp .` on to the session process."""
    root = _project(tmp_path / "p", PYPROJECT_ONLY)
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    start = runner.run_debug("start")
    assert start.session_id, start
    try:
        assert start.command[3:5] == ["-dp", "."]
        assert "Suites.A" in start.output and "1 test, 1 passed" in start.output, start.output
        assert "Stray" not in start.output, start.output
    finally:
        runner.run_debug("stop", session_id=start.session_id)


# --- settings rf-mcp uses itself: `robotcode profiles show` (D2, D3) ---------------------------------------------


@pytest.fixture
def user_config() -> None:
    """Skip when the user-level robot.toml changes `output-dir` from robotcode's default `results`.

    It can't be redirected for the test: on Windows platformdirs asks the shell, not the environment.
    """
    import tomllib

    from robotcode.robot.config.utils import get_user_config_file

    path = get_user_config_file(create=False)
    if path is not None and path.is_file():
        output_dir = tomllib.loads(path.read_text(encoding="utf-8")).get("output-dir", "results")
        if output_dir != "results":
            pytest.skip(f"{path} sets output-dir = {output_dir!r}")


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Every `robotcode` command the lookup runs."""
    from robotmcp.runner import cli_runner

    seen: list[list[str]] = []
    real = cli_runner.run_process

    def counting(args, **kwargs):
        seen.append(list(args))
        return real(args, **kwargs)

    monkeypatch.setattr(cli_runner, "run_process", counting)
    return seen


def _runner(root: Path) -> CliRunner:
    return CliRunner(ServerConfig(execution_mode="server", workspace_root=root))


def test_robotcode_default_output_folder(tmp_path: Path, user_config: None) -> None:
    root = _project(tmp_path / "p", {})
    settings = _runner(root).project_settings()
    assert settings is not None
    assert settings.output_folder(root) == root / "results"
    assert settings.merge_output() == "results/merged.xml"


def test_output_folder_follows_the_profile(tmp_path: Path, user_config: None) -> None:
    root = _project(
        tmp_path / "p",
        {"robot.toml": 'output-dir = "res"\n[profiles.ci]\noutput-dir = "ci-out"\n[profiles.fast]\nmode = "x"\n'},
    )
    runner = _runner(root)
    assert runner.project_settings().output_folder(root) == root / "res"
    assert runner.project_settings(profile="ci").output_folder(root) == root / "ci-out"
    assert runner.project_settings(profile="fast").output_folder(root) == root / "res"
    (root / "robot.toml").write_text(
        'default-profiles = ["ci"]\noutput-dir = "res"\n[profiles.ci]\noutput-dir = "ci-out"\n', encoding="utf-8"
    )
    assert runner.project_settings().output_folder(root) == root / "ci-out"


def test_output_folder_from_pyproject_and_expr(tmp_path: Path, user_config: None) -> None:
    root = _project(tmp_path / "p", {"pyproject.toml": "[tool.robot]\noutput-dir = { expr = \"'out' + '1'\" }\n"})
    settings = _runner(root).project_settings()
    assert settings.output_folder(root) == root / "out1" and settings.paths == ()


def test_a_failing_expr_counts_as_unset(tmp_path: Path, user_config: None) -> None:
    root = _project(tmp_path / "p", {"pyproject.toml": '[tool.robot]\noutput-dir = { expr = "1/0" }\n'})
    settings = _runner(root).project_settings()
    assert settings is not None and settings.output_dir is None
    assert settings.merge_output() == "merged.xml"
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    runner._ensure_output_dir(None, None, None)
    assert sorted(p.name for p in root.iterdir()) == ["pyproject.toml", "stray.robot", "suites"]


def test_rebot_output_folder_wins_for_the_merge_default(tmp_path: Path, user_config: None) -> None:
    root = _project(tmp_path / "p", {"robot.toml": 'output-dir = "res"\n[rebot]\noutput-dir = "rebot-out"\n'})
    assert _runner(root).default_merge_output(None) == "rebot-out/merged.xml"


def test_paths_from_pyproject_and_profiles(tmp_path: Path, user_config: None) -> None:
    assert _runner(_project(tmp_path / "a", PYPROJECT_ONLY)).project_settings().paths == ("suites",)
    runner = _runner(_project(tmp_path / "b", {"robot.toml": '[profiles.ci]\npaths = "suites"\n'}))
    assert runner.project_settings().paths == ()
    assert runner.project_settings(profile="ci").paths == ("suites",)


def test_the_lookup_is_kept_until_a_config_file_changes(
    tmp_path: Path, user_config: None, lookups: list[list[str]]
) -> None:
    root = _project(tmp_path / "p", {"robot.toml": 'output-dir = "res"\n'})
    runner = _runner(root)
    assert runner.project_settings().output_dir == "res"
    assert runner.project_settings().output_dir == "res"
    assert len(lookups) == 1 and lookups[0][-2:] == ["profiles", "show"]
    (root / "robot.toml").write_text('output-dir = "results-2"\n', encoding="utf-8")
    assert runner.project_settings().output_dir == "results-2"
    (root / ".robot.toml").write_text('output-dir = "local"\n', encoding="utf-8")
    assert runner.project_settings().output_dir == "local"
    assert len(lookups) == 3


def test_invalid_toml_gives_no_settings_and_is_retried(
    tmp_path: Path, user_config: None, lookups: list[list[str]]
) -> None:
    root = _project(tmp_path / "p", {"robot.toml": "output-dir = \n"})
    runner = _runner(root)
    assert runner.project_settings() is None
    assert runner.project_settings() is None
    assert len(lookups) == 2  # a failure is not kept
    assert runner.default_merge_output(None) == "merged.xml"
    assert runner.selection_warning(root=None, paths=["suites/a.robot"], by_longname=None) is None


# --- the spec scenarios end to end in server mode -----------------------------------------------------------------


def test_repl_in_a_project_without_output_dir_gets_results(tmp_path: Path, user_config: None) -> None:
    root = _project(tmp_path / "p", {})
    runner = SessionRunner(ServerConfig(execution_mode="server", workspace_root=root))
    start = runner.run_repl("start")
    assert start.session_id, start
    try:
        assert (root / "results").is_dir()
        sent = runner.run_repl("send", session_id=start.session_id, statement="Log To Console    ${OUTPUT DIR}")
        assert str(root / "results") in sent.output, sent.output
    finally:
        runner.run_repl("stop", session_id=start.session_id)


def test_merge_without_output_path_writes_into_results(tmp_path: Path, user_config: None) -> None:
    root = _project(tmp_path / "p", {})
    runner = _runner(root)
    for name in ("full.xml", "rerun.xml"):
        assert runner.execute(runner.build_run_args(output=name, paths=["suites"])).exit_code == 0
    args = runner.build_results_args("merge", merge_inputs=["results/full.xml", "results/rerun.xml"])
    assert args[args.index("--output") + 1] == "results/merged.xml"
    assert runner.execute(args).exit_code == 0
    assert (root / "results" / "merged.xml").is_file()


@pytest.mark.parametrize(
    ("config", "profile"), [(PYPROJECT_ONLY, None), ({"robot.toml": '[profiles.ci]\npaths = ["suites"]\n'}, "ci")]
)
def test_selection_warning_sees_paths_robotcode_resolves(
    tmp_path: Path, config: dict[str, str], profile: str | None
) -> None:
    root = _project(tmp_path / "p", config)
    warning = _runner(root).selection_warning(root=None, paths=["suites/a.robot"], by_longname=None, profile=profile)
    assert warning and "by_longname=['Suites.A.T']" in warning, warning


# --- one minimum robotcode version (D4) ---------------------------------------------------------------------------


def test_the_package_floor_is_the_minimum_robotcode() -> None:
    import re
    import tomllib

    from robotmcp.runner.environment import INSTALL_HINT, MIN_ROBOTCODE

    pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    floors = [m.group(1) for dep in pyproject["project"]["dependencies"] if (m := re.match(r"robotcode\[all\]>=(\S+)", dep))]
    assert floors == [MIN_ROBOTCODE]
    assert INSTALL_HINT == f'uv add --dev "robotcode[all]>={MIN_ROBOTCODE}"'


@pytest.mark.parametrize(("version", "meets"), [("2.9.0-dev.229", False), ("2.9.0-dev.230", True), ("2.9.1", True)])
def test_doctor_checks_the_minimum_robotcode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, meets: bool
) -> None:
    from types import SimpleNamespace

    from robotmcp.onboarding import cli as doctor

    every = set(doctor.REQUIRED_COMMANDS) | set(doctor.REQUIRED_SESSION_COMMANDS)
    monkeypatch.setattr(doctor, "_run_help", lambda *_a: "")
    monkeypatch.setattr(doctor, "_help_commands", lambda _text: every)
    monkeypatch.setattr(
        doctor.subprocess, "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=f"robotcode, version {version}\n", stderr=""),
    )
    status = doctor._check_robotcode_status(tmp_path, ["robotcode"])
    assert status["meets_min_version"] is meets
    assert status["install_hint"] == (None if meets else 'uv add --dev "robotcode[all]>=2.9.0.dev230"')


def test_doctor_text_names_the_minimum_and_the_environment_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from robotmcp.onboarding import cli as doctor

    def old_robotcode(root: Path, rc_exec: list[str] | None = None) -> dict:
        return {
            "installed": True, "version": "robotcode, version 2.9.0-dev.229", "meets_min_version": False,
            "commands": {}, "session_commands": {}, "install_hint": 'uv add --dev "robotcode[all]>=2.9.0.dev230"',
        }

    monkeypatch.setattr(doctor, "_check_robotcode_status", old_robotcode)
    doctor.run_doctor(root=tmp_path, as_json=False)
    out = capsys.readouterr().out
    assert "Version        : robotcode, version 2.9.0-dev.229 (rf-mcp needs robotcode 2.9.0.dev230 or newer)" in out
    assert "(NEEDS ATTENTION)" in out

    # a project .venv with robotcode below the minimum: rf-mcp layers its own, and the note says which one was there
    from robotmcp.runner.environment import EnvironmentResolver
    from tests.test_environment import make_venv

    project = tmp_path / "shop"
    python = make_venv(project / ".venv")
    (project / "robot.toml").write_text("", encoding="utf-8")
    resolver = EnvironmentResolver(
        own_prefix=Path("/nonexistent/rf-mcp-tool-env"), uv="uv", pin="2.9.0.dev230",
        version_probe=lambda _p: "2.9.0.dev229", command_probe=lambda _prefix: (True, "robotcode, version 2.9.0-dev.230"),
        environ={"PATH": str(tmp_path / "nothing")},
    )
    doctor.run_doctor(root=project, as_json=False, resolver=resolver)
    out = capsys.readouterr().out
    assert f"  Note         : {python} has robotcode 2.9.0.dev229; rf-mcp adds robotcode 2.9.0.dev230 with uv." in out
