"""Unit tests for src/robotmcp/config.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from robotmcp.config import ServerConfig, find_project_root


def test_default_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = ServerConfig.from_env_and_args(argv=[], env={})
    assert cfg.execution_mode == "auto"
    assert cfg.workspace_root is None
    assert cfg.resolve_root() == tmp_path.resolve()
    assert cfg.profile is None
    assert cfg.skills_dirs == []
    assert cfg.hints_file is None
    assert cfg.otel_endpoint is None
    assert cfg.transport == "stdio"
    assert cfg.port == 8000


def test_cli_flags_override_env(tmp_path: Path) -> None:
    skill_dir_env = tmp_path / "env_skills"
    skill_dir_cli = tmp_path / "cli_skills"
    hints_path = tmp_path / "custom_hints.toml"
    hints_path.write_text("[[hints]]\nid = 'test'\n", encoding="utf-8")

    env = {
        "RF_MCP_MODE": "server",
        "RF_MCP_ROOT": str(tmp_path),
        "RF_MCP_PROFILE": "default-prof",
        "RF_MCP_SKILLS_DIR": str(skill_dir_env),
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://localhost:4317",
        "RF_MCP_TRANSPORT": "stdio",
        "RF_MCP_PORT": "8000",
    }
    argv = [
        "--mode",
        "client",
        "--profile",
        "ci",
        "--skills-dir",
        str(skill_dir_cli),
        "--hints-file",
        str(hints_path),
        "--otel-endpoint",
        "http://collector:4318",
        "--shell",
        "bash",
        "--transport",
        "http",
        "--host",
        "0.0.0.0",
        "--port",
        "9100",
        "--idle-timeout",
        "30",
        "--timeout",
        "120",
    ]
    cfg = ServerConfig.from_env_and_args(argv=argv, env=env)
    assert cfg.execution_mode == "client"
    assert cfg.resolved_mode() == "client"
    assert cfg.resolved_mode(override="server") == "client"  # --mode client is locked
    assert cfg.profile == "ci"
    assert cfg.skills_dirs == [skill_dir_env.resolve(), skill_dir_cli.resolve()]
    assert cfg.resolve_hints_file() == hints_path.resolve()
    assert cfg.otel_endpoint == "http://collector:4318"
    assert cfg.default_shell == "bash"
    assert cfg.transport == "http"
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9100
    assert cfg.session_idle_timeout_minutes == 30
    assert cfg.session_command_timeout_seconds == 120


def test_workspace_hints_file_discovery(tmp_path: Path) -> None:
    rf_dir = tmp_path / ".robotframework"
    rf_dir.mkdir(parents=True)
    hints_file = rf_dir / "hints.toml"
    hints_file.write_text("[[hints]]\nid = 'ws'\n", encoding="utf-8")

    cfg = ServerConfig(workspace_root=tmp_path)
    assert cfg.resolve_hints_file() == hints_file.resolve()


def test_auto_mode_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ServerConfig(execution_mode="auto")
    monkeypatch.setattr("shutil.which", lambda _cmd: "/usr/bin/robotcode")
    assert cfg.resolved_mode() == "server"

    # A global install has no robotcode on PATH; the one next to rf-mcp still means server mode.
    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    monkeypatch.setattr("robotmcp.runner.environment.own_robotcode_available", lambda: True)
    assert cfg.resolved_mode() == "server"

    monkeypatch.setattr("robotmcp.runner.environment.own_robotcode_available", lambda: False)
    assert cfg.resolved_mode() == "client"


# --- project root discovery (project-independent-server, task 1.1) -----------------------------


def test_pinned_root_wins_over_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    cfg = ServerConfig.from_env_and_args(argv=["--root", str(tmp_path)], env={})
    assert cfg.startup_root() == (tmp_path.resolve(), "pinned")
    assert cfg.resolve_root("other") == Path("other").resolve()


def test_root_argument_wins_over_the_pinned_root(tmp_path: Path) -> None:
    cfg = ServerConfig(workspace_root=tmp_path / "a")
    assert cfg.resolve_root(tmp_path / "b") == (tmp_path / "b").resolve()


def test_start_in_a_subfolder_finds_the_robot_toml_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    sub = tmp_path / "tests" / "ui"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    cfg = ServerConfig.from_env_and_args(argv=[], env={})
    assert cfg.startup_root() == (tmp_path.resolve(), "marker:robot.toml")


def test_each_folder_is_checked_for_all_markers_before_its_parent(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    project = tmp_path / "api"
    project.mkdir()
    (project / "pyproject.toml").write_text("", encoding="utf-8")
    (project / "src").mkdir()
    assert find_project_root(project / "src") == (project.resolve(), "pyproject.toml")
    assert find_project_root(tmp_path) == (tmp_path.resolve(), "robot.toml")


def test_git_file_of_a_worktree_counts_as_a_marker(tmp_path: Path) -> None:
    (tmp_path / ".git").write_text("gitdir: /elsewhere", encoding="utf-8")
    (tmp_path / "suite").mkdir()
    assert find_project_root(tmp_path / "suite") == (tmp_path.resolve(), ".git")


def test_no_marker_means_the_working_directory_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = tmp_path / "plain"
    start.mkdir()
    monkeypatch.setattr("robotmcp.config._has_marker", lambda directory, marker: False)
    monkeypatch.chdir(start)
    assert ServerConfig().startup_root() == (start.resolve(), "cwd")


# --- official-skills-source: the official skills channel -------------------------------------


def test_official_skills_channel_defaults_to_bundled() -> None:
    cfg = ServerConfig.from_env_and_args(argv=[], env={})
    assert cfg.official_skills == "bundled"
    assert cfg.official_skills_refresh_hours == 24


def test_official_skills_channel_from_the_environment() -> None:
    assert ServerConfig.from_env_and_args(argv=[], env={"RF_MCP_OFFICIAL_SKILLS": "latest"}).official_skills == "latest"


def test_official_skills_option_overrides_the_environment() -> None:
    cfg = ServerConfig.from_env_and_args(["--official-skills", "bundled"], env={"RF_MCP_OFFICIAL_SKILLS": "latest"})
    assert cfg.official_skills == "bundled"


@pytest.mark.parametrize(("raw", "hours"), [("0", 0), ("6", 6), ("1.5", 1.5), ("", 24), ("soon", 24), ("-3", 24)])
def test_official_skills_refresh_interval(raw: str, hours: float, caplog: pytest.LogCaptureFixture) -> None:
    cfg = ServerConfig.from_env_and_args(argv=[], env={"RF_MCP_OFFICIAL_SKILLS_REFRESH": raw})
    assert cfg.official_skills_refresh_hours == hours
    if raw in ("soon", "-3"):
        assert "RF_MCP_OFFICIAL_SKILLS_REFRESH" in caplog.text


# --- secure-remote-http: authentication settings, allowlists, root jail, client-mode lock ---


def test_token_file_wins_over_env_and_is_stripped(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("  from-file \n", encoding="utf-8")
    cfg = ServerConfig.from_env_and_args(argv=["--token-file", str(token_file)], env={"RF_MCP_TOKEN": "from-env"})
    assert cfg.token == "from-file"
    assert "from-file" not in repr(cfg)


def test_token_from_env_and_absent(tmp_path: Path) -> None:
    assert ServerConfig.from_env_and_args(argv=[], env={"RF_MCP_TOKEN": " t1 "}).token == "t1"
    cfg = ServerConfig.from_env_and_args(argv=[], env={})
    assert cfg.token is None
    assert not cfg.has_auth


def test_empty_token_file_stops_the_start(tmp_path: Path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="empty"):
        ServerConfig.from_env_and_args(argv=["--token-file", str(token_file)], env={})


def test_auth_settings_from_flags_and_env(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens"
    cfg = ServerConfig.from_env_and_args(
        argv=["--tokens-file", str(tokens), "--jwt-issuer", "https://idp", "--jwt-required-scope", "mcp"],
        env={
            "RF_MCP_JWT_JWKS_URI": "https://idp/jwks",
            "RF_MCP_JWT_AUDIENCE": "rf-mcp",
            "RF_MCP_JWT_REQUIRED_SCOPES": "read, run",
            "RF_MCP_IDENTITY_CLAIM": "preferred_username",
            "RF_MCP_ALLOW_UNAUTHENTICATED": "1",
        },
    )
    assert cfg.tokens_file == tokens.resolve()
    assert cfg.jwt_jwks_uri == "https://idp/jwks"
    assert cfg.jwt_issuer == "https://idp"
    assert cfg.jwt_audience == "rf-mcp"
    assert cfg.jwt_required_scopes == ["read", "run", "mcp"]
    assert cfg.identity_claim == "preferred_username"
    assert cfg.allow_unauthenticated is True
    assert cfg.has_auth


def test_allowed_hosts_and_origins_parsing() -> None:
    cfg = ServerConfig.from_env_and_args(
        argv=["--allowed-host", "runner", "--allowed-host", "api", "--allowed-origin", "https://ui.example"],
        env={"RF_MCP_ALLOWED_HOSTS": "a.example, runner,", "RF_MCP_ALLOWED_ORIGINS": "https://x.example"},
    )
    assert cfg.allowed_hosts == ["a.example", "runner", "api"]
    assert cfg.allowed_origins == ["https://x.example", "https://ui.example"]


def _http_cfg(root: Path) -> ServerConfig:
    return ServerConfig.from_env_and_args(argv=["--transport", "http", "--root", str(root)], env={})


def test_jail_accepts_root_and_subproject(tmp_path: Path) -> None:
    (tmp_path / "packages" / "web").mkdir(parents=True)
    cfg = _http_cfg(tmp_path)
    assert cfg.confined
    assert cfg.resolve_root() == tmp_path.resolve()
    assert cfg.resolve_root(str(tmp_path)) == tmp_path.resolve()
    assert cfg.resolve_root(str(tmp_path / "packages" / "web")) == (tmp_path / "packages" / "web").resolve()


def test_jail_rejects_outside_root_and_dotdot(tmp_path: Path) -> None:
    from robotmcp.config import RootOutsideJail

    proj = tmp_path / "proj"
    proj.mkdir()
    cfg = _http_cfg(proj)
    with pytest.raises(RootOutsideJail, match="`root`"):
        cfg.resolve_root(str(tmp_path / "other"))
    with pytest.raises(RootOutsideJail):
        cfg.resolve_root(str(proj / ".." / "other"))


def test_jail_is_computed_once_at_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "robot.toml").write_text("", encoding="utf-8")
    (tmp_path / "b").mkdir()
    monkeypatch.chdir(tmp_path / "a")
    cfg = ServerConfig.from_env_and_args(argv=["--transport", "http"], env={})
    monkeypatch.chdir(tmp_path / "b")
    assert cfg.resolve_root() == (tmp_path / "a").resolve()


def test_check_inside(tmp_path: Path) -> None:
    from robotmcp.config import RootOutsideJail

    root = tmp_path.resolve()
    cfg = _http_cfg(root)
    assert cfg.check_inside(root, "results/out", "outputdir") == root / "results" / "out"
    assert cfg.check_inside(root, str(root / "tests" / "a.robot"), "paths") == root / "tests" / "a.robot"
    with pytest.raises(RootOutsideJail, match="`extract_dir`"):
        cfg.check_inside(root, "../../tmp/x", "extract_dir")
    with pytest.raises(RootOutsideJail, match="`save_path`"):
        cfg.check_inside(root, str(root.parent / "x.robot"), "save_path")


def test_check_inside_rejects_symlink_out(tmp_path: Path) -> None:
    from robotmcp.config import RootOutsideJail

    root = (tmp_path / "proj").resolve()
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted here")
    cfg = _http_cfg(root)
    with pytest.raises(RootOutsideJail):
        cfg.check_inside(root, "link/x.robot", "paths")


def test_stdio_is_not_confined(tmp_path: Path) -> None:
    cfg = ServerConfig.from_env_and_args(argv=["--root", str(tmp_path / "a")], env={})
    assert not cfg.confined
    assert cfg.resolve_root(str(tmp_path / "b")) == (tmp_path / "b").resolve()
    assert cfg.check_inside(tmp_path, "../x", "paths") == (tmp_path / ".." / "x").resolve()


def test_client_mode_is_locked() -> None:
    cfg = ServerConfig.from_env_and_args(argv=["--mode", "client"], env={})
    assert cfg.resolved_mode() == "client"
    assert cfg.resolved_mode("server") == "client"
    server_cfg = ServerConfig.from_env_and_args(argv=["--mode", "server"], env={})
    assert server_cfg.resolved_mode("client") == "client"


def test_hints_file_falls_back_for_client_paths(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    (root / ".robotframework").mkdir(parents=True)
    hints = root / ".robotframework" / "hints.toml"
    hints.write_text("", encoding="utf-8")
    cfg = ServerConfig.from_env_and_args(argv=["--transport", "http", "--mode", "client", "--root", str(root)], env={})
    assert cfg.resolve_hints_file(str(tmp_path / "client-side-shop")) == hints.resolve()


def test_container_root_setting() -> None:
    assert ServerConfig.from_env_and_args(argv=[], env={}).container_root == "/work"
    assert ServerConfig.from_env_and_args(argv=[], env={"RF_MCP_CONTAINER_ROOT": "/src"}).container_root == "/src"
    cfg = ServerConfig.from_env_and_args(argv=["--container-root", "/app"], env={"RF_MCP_CONTAINER_ROOT": "/src"})
    assert cfg.container_root == "/app"


@pytest.mark.parametrize(("argv", "env", "expected"), [
    ([], {}, True),  # stdio: the agent shares the server's disk
    # HTTP, even on loopback: a proxy on the same host may serve other machines, and nobody would read the files
    (["--transport", "http", "--host", "127.0.0.1"], {}, False),
    (["--transport", "http", "--host", "localhost"], {}, False),
    (["--transport", "sse", "--host", "::1"], {}, False),
    (["--transport", "http", "--host", "0.0.0.0", "--allow-unauthenticated"], {}, False),
    (["--transport", "http", "--host", "127.0.0.1", "--output-files", "on"], {}, True),
    (["--transport", "http", "--host", "0.0.0.0", "--output-files", "on"], {}, True),  # a shared volume
    (["--output-files", "off"], {}, False),
    ([], {"RF_MCP_OUTPUT_FILES": "OFF"}, False),
    (["--output-files", "auto"], {"RF_MCP_OUTPUT_FILES": "off"}, True),  # the flag wins over the environment
    ([], {"RF_MCP_OUTPUT_FILES": "sometimes"}, True),  # unknown value: auto
])
def test_output_files_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], env: dict[str, str],
                              expected: bool) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = ServerConfig.from_env_and_args(argv=argv, env=env)
    assert cfg.saves_output_files is expected
