"""Unit and integration tests for Skills over MCP (fastmcp's skills API + `ResourcesAsTools`)."""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import anyio
import pytest

from fastmcp import FastMCP
from fastmcp.client import Client

from robotmcp.config import ServerConfig
from robotmcp.skills import (
    BUILTIN_SKILLS_ROOT,
    build_server_instructions,
    mount_skills_provider,
    resolve_skill_roots,
)


async def test_skills_provider_mounts_builtin_external_and_project_skills(
    tmp_path: Path,
) -> None:
    # 1. Create a project-local skill in <workspace>/.robotframework/skills/project-conventions/SKILL.md
    proj_skill_dir = (
        tmp_path / ".robotframework" / "skills" / "project-conventions"
    )
    proj_skill_dir.mkdir(parents=True)
    (proj_skill_dir / "SKILL.md").write_text(
        """---
name: project-conventions
description: Custom project locator and login conventions.
---

# Project Conventions
Always use `resources/auth.resource` for login.
""",
        encoding="utf-8",
    )

    # 2. Create an external plugin layout (`plugins/ext-plugin/skills/ext-skill/SKILL.md`)
    ext_repo = tmp_path / "external_plugins"
    ext_skill_dir = ext_repo / "plugins" / "ext-plugin" / "skills" / "ext-skill"
    ext_skill_dir.mkdir(parents=True)
    (ext_skill_dir / "SKILL.md").write_text(
        """---
name: ext-skill
description: External ecosystem plugin skill.
---

# External Skill
External workflow guidance.
""",
        encoding="utf-8",
    )

    cfg = ServerConfig(
        workspace_root=tmp_path,
        skills_dirs=[ext_repo],
    )
    roots = resolve_skill_roots(cfg)
    assert len(roots) == 3

    mcp = FastMCP("skills-test")
    summaries = mount_skills_provider(mcp, cfg)
    skill_names = [s["name"] for s in summaries]
    assert "project-conventions" in skill_names
    assert "ext-skill" in skill_names
    assert "rf-robotcode" in skill_names

    instructions = build_server_instructions(cfg, summaries)
    assert "skill://rf-robotcode/SKILL.md" in instructions
    assert "skill://project-conventions/SKILL.md" in instructions

    async with Client(mcp) as client:
        # Verify native MCP resource listing
        resources = await client.list_resources()
        uris = {str(r.uri) for r in resources}
        assert "skill://rf-robotcode/SKILL.md" in uris
        assert "skill://project-conventions/SKILL.md" in uris
        assert "skill://ext-skill/SKILL.md" in uris

        # Verify ResourcesAsTools (`read_resource` tool) for tools-only coding agents
        tools = await client.list_tools()
        tool_names = {t.name for t in tools}
        assert "list_resources" in tool_names
        assert "read_resource" in tool_names

        read_res = await client.call_tool(
            "read_resource", {"uri": "skill://project-conventions/SKILL.md"}
        )
        assert "resources/auth.resource" in str(read_res.data)


async def test_server_started_in_a_subfolder_serves_the_project_skills(tmp_path: Path, monkeypatch) -> None:
    """project-independent-server 1.3: the startup root is the working directory walked up to robot.toml."""
    from robotmcp.server import create_server

    (tmp_path / "robot.toml").write_text("", encoding="utf-8")
    (tmp_path / ".robotframework" / "hints.toml").parent.mkdir(parents=True)
    skill = tmp_path / ".robotframework" / "skills" / "shop-conventions"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: shop-conventions\ndescription: Shop rules.\n---\n\n# Shop\n", encoding="utf-8")
    (tmp_path / "tests" / "ui").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "tests" / "ui")

    mcp = create_server(ServerConfig(execution_mode="server"))
    assert "skill://shop-conventions/SKILL.md" in (mcp.instructions or "")
    async with Client(mcp) as client:
        uris = {str(r.uri) for r in await client.list_resources()}
        assert "skill://shop-conventions/SKILL.md" in uris


# project-skills-follow-client-roots: project skills follow the call's root, including the client's MCP roots.

_LEGACY = {"mode": "legacy"} if "mode" in inspect.signature(Client.__init__).parameters else {}


def _skill_project(path: Path, *skills: str, body: str = "") -> Path:
    (path / ".robotframework" / "skills").mkdir(parents=True)
    (path / "robot.toml").write_text("", encoding="utf-8")
    for name in skills:
        folder = path / ".robotframework" / "skills" / name
        folder.mkdir()
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} of {path.name}.\n---\n\n# {name}\nFrom {path.name}. {body}\n",
            encoding="utf-8",
        )
    return path


async def _skill_uris(client: Client) -> set[str]:
    return {str(r.uri) for r in await client.list_resources()}


async def _read(client: Client, uri: str) -> str:
    return "".join(getattr(c, "text", "") for c in await client.read_resource(uri))


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A server started in a folder outside any project, like VS Code's user entries in the home folder."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(home)
    return tmp_path


def _server(**kwargs):
    from robotmcp.server import create_server

    return create_server(ServerConfig(execution_mode="server", **kwargs))


def test_resolve_skill_roots_takes_the_project_roots_in_order(tmp_path: Path) -> None:
    shop = _skill_project(tmp_path / "shop", "a")
    api = _skill_project(tmp_path / "api", "b")
    cfg = ServerConfig(workspace_root=tmp_path / "pinned")
    assert resolve_skill_roots(cfg)[0] == BUILTIN_SKILLS_ROOT  # pinned root without skills
    roots = resolve_skill_roots(cfg, project_roots=[shop])
    assert roots == [(shop / ".robotframework" / "skills").resolve(), BUILTIN_SKILLS_ROOT]
    roots = resolve_skill_roots(cfg, project_roots=[api, shop, api])
    assert roots[:2] == [(api / ".robotframework" / "skills").resolve(), (shop / ".robotframework" / "skills").resolve()]
    assert len(roots) == 3


async def test_a_client_root_outside_the_startup_folder_serves_its_skills(outside: Path) -> None:
    shop = _skill_project(outside / "shop", "shop-conventions")
    async with Client(_server(), roots=[shop.as_uri()], **_LEGACY) as client:
        assert "skill://shop-conventions/SKILL.md" in await _skill_uris(client)
        assert "From shop." in await _read(client, "skill://shop-conventions/SKILL.md")
        listed = await client.call_tool("list_resources", {})
        assert "skill://shop-conventions/SKILL.md" in str(listed.data)
        read = await client.call_tool("read_resource", {"uri": "skill://shop-conventions/SKILL.md"})
        assert "From shop." in str(read.data)


async def test_several_client_roots_serve_every_projects_skills(outside: Path) -> None:
    shop = _skill_project(outside / "shop", "shared", "shop-only")
    api = _skill_project(outside / "api", "shared", "api-only")
    async with Client(_server(), roots=[shop.as_uri(), api.as_uri()], **_LEGACY) as client:
        uris = await _skill_uris(client)
        assert {"skill://shop-only/SKILL.md", "skill://api-only/SKILL.md", "skill://shared/SKILL.md"} <= uris
        assert "From shop." in await _read(client, "skill://shared/SKILL.md")


async def test_a_pinned_root_ignores_the_client_roots_for_skills(outside: Path) -> None:
    pinned = _skill_project(outside / "pinned", "pinned-skill")
    shop = _skill_project(outside / "shop", "shop-conventions")
    async with Client(_server(workspace_root=pinned), roots=[shop.as_uri()], **_LEGACY) as client:
        uris = await _skill_uris(client)
        assert "skill://pinned-skill/SKILL.md" in uris
        assert "skill://shop-conventions/SKILL.md" not in uris


async def test_a_project_skill_wins_over_the_builtin_of_the_same_name(outside: Path) -> None:
    shop = _skill_project(outside / "shop", "rf-locators", body="Project locators.")
    async with Client(_server(), roots=[shop.as_uri()], **_LEGACY) as client:
        assert "Project locators." in await _read(client, "skill://rf-locators/SKILL.md")


async def test_changed_client_roots_change_the_skills(outside: Path) -> None:
    shop = _skill_project(outside / "shop", "shop-conventions")
    api = _skill_project(outside / "api", "api-conventions")
    current = [shop.as_uri()]  # Client.set_roots only affects later sessions, so answer from a list we change
    async with Client(_server(), roots=lambda _ctx: list(current), **_LEGACY) as client:
        assert "skill://shop-conventions/SKILL.md" in await _skill_uris(client)
        current[:] = [api.as_uri()]
        with warnings.catch_warnings():  # MCPDeprecationWarning: roots are deprecated in the 2026-07-28 protocol
            warnings.simplefilter("ignore")
            await client.send_roots_list_changed()
        await anyio.sleep(0.1)  # the notification is processed asynchronously
        uris = await _skill_uris(client)
        assert "skill://api-conventions/SKILL.md" in uris
        assert "skill://shop-conventions/SKILL.md" not in uris


async def test_concurrent_clients_see_only_their_own_project_skills(outside: Path) -> None:
    shop = _skill_project(outside / "shop", "shop-conventions")
    api = _skill_project(outside / "api", "api-conventions")
    server = _server()
    results: dict[str, set[str]] = {}

    async def session(name: str, root: Path) -> None:
        async with Client(server, roots=[root.as_uri()], **_LEGACY) as client:
            for _ in range(3):
                results[name] = await _skill_uris(client)
                await anyio.sleep(0)

    async with anyio.create_task_group() as tg:
        tg.start_soon(session, "shop", shop)
        tg.start_soon(session, "api", api)
    assert "skill://shop-conventions/SKILL.md" in results["shop"]
    assert "skill://api-conventions/SKILL.md" not in results["shop"]
    assert "skill://api-conventions/SKILL.md" in results["api"]
    assert "skill://shop-conventions/SKILL.md" not in results["api"]


async def test_a_client_without_roots_gets_the_startup_folders_skills(outside: Path, monkeypatch) -> None:
    shop = _skill_project(outside / "shop", "shop-conventions")
    monkeypatch.chdir(shop)
    async with Client(_server(), **_LEGACY) as client:
        assert "skill://shop-conventions/SKILL.md" in await _skill_uris(client)


async def test_client_mode_ignores_the_client_roots_for_skills(outside: Path) -> None:
    from robotmcp.server import create_server

    shop = _skill_project(outside / "shop", "shop-conventions")
    async with Client(create_server(ServerConfig(execution_mode="client")), roots=[shop.as_uri()], **_LEGACY) as client:
        assert "skill://shop-conventions/SKILL.md" not in await _skill_uris(client)


def test_instructions_point_to_project_skills_when_started_outside_a_project(outside: Path, monkeypatch) -> None:
    note = "Project skills: list_resources shows them once your workspace is known."
    mcp = _server()
    assert note in (mcp.instructions or "")
    assert len(mcp.instructions or "") <= 2500
    assert "skill://rf-robotcode/SKILL.md" in (mcp.instructions or "")

    shop = _skill_project(outside / "shop", "shop-conventions")
    monkeypatch.chdir(shop)
    in_project = _server().instructions or ""
    assert note not in in_project
    assert "skill://shop-conventions/SKILL.md" in in_project
    assert note not in (_server(workspace_root=outside / "home").instructions or "")


# library-aware-skill-retrieval: the official robotframework-plugins skills as a layer (fake package in conftest).


async def test_official_skills_are_served_when_the_package_is_installed(outside: Path, fake_bundle) -> None:
    async with Client(_server(), **_LEGACY) as client:
        uris = await _skill_uris(client)
        assert {"skill://rf-browser/SKILL.md", "skill://rf-selenium/SKILL.md", "skill://rf-language/SKILL.md"} <= uris
        assert "skill://rf-robotcode/SKILL.md" in uris
        assert "From rf-web." in await _read(client, "skill://rf-browser/SKILL.md")


async def test_an_official_skill_wins_over_the_builtin_of_the_same_name(outside: Path, fake_bundle) -> None:
    assert (BUILTIN_SKILLS_ROOT / "rf-requests" / "SKILL.md").is_file()
    async with Client(_server(), **_LEGACY) as client:
        assert "From rf-api." in await _read(client, "skill://rf-requests/SKILL.md")


async def test_a_company_skills_folder_wins_over_an_official_skill(outside: Path, fake_bundle) -> None:
    from tests.conftest import make_skill

    company = outside / "acme-skills"
    make_skill(company, "rf-browser", body="Company rules.")
    async with Client(_server(skills_dirs=[company]), **_LEGACY) as client:
        assert "Company rules." in await _read(client, "skill://rf-browser/SKILL.md")


async def test_an_unsupported_catalogue_format_is_skipped(outside: Path, tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    from tests.conftest import install_fake_bundle
    from robotmcp.onboarding.cli import run_doctor

    install_fake_bundle(monkeypatch, tmp_path / "official", catalog_format=2)
    with caplog.at_level(logging.WARNING):
        server = _server()
    assert "catalogue format 2" in caplog.text and "supports 1" in caplog.text
    async with Client(server, **_LEGACY) as client:
        uris = await _skill_uris(client)
        assert "skill://rf-browser/SKILL.md" not in uris
        assert "skill://rf-robotcode/SKILL.md" in uris
    report = run_doctor(root=outside / "home", as_json=True)
    assert report["official_skills"]["catalog_format"] == 2
    assert "supports 1" in report["official_skills"]["warning"]


def test_doctor_reports_the_official_package(outside: Path, fake_bundle, capsys) -> None:
    from robotmcp.onboarding.cli import run_doctor

    report = run_doctor(root=outside / "home", official_skills="bundled")
    assert report["official_skills"] == {
        "version": "2026.11.0", "catalog_format": 1, "skills": 4, "warning": None,
        # official-skills-source: the channel and what it serves
        "channel": "bundled", "served": "bundled", "commit": None, "fetched_at": None, "path": None,
        "fallback_reason": None,
    }
    assert "Official Skills: robotframework-plugins 2026.11.0 (catalogue format 1, 4 skills)" in capsys.readouterr().out


def test_doctor_without_the_official_package(outside: Path, capsys) -> None:
    from robotmcp.onboarding.cli import run_doctor

    assert run_doctor(root=outside / "home")["official_skills"] is None
    assert "Official Skills: robotframework-plugins not installed" in capsys.readouterr().out


# library-aware-skill-retrieval 7.1: the instructions with official skills.

_MAPPING = "repl=rf_repl"
_NINE = {
    "rf-core": {"skills": {"rf-language": (), "rf-python-library": (), "rf-setup": ()}, "libraries": []},
    "rf-web": {"skills": {"rf-browser": (), "rf-selenium": ()}, "libraries": []},
    "rf-api": {"skills": {"rf-requests": (), "rf-restinstance": ()}, "libraries": []},
    "rf-mobile": {"skills": {"rf-appium": ()}, "libraries": []},
    "rf-desktop": {"skills": {"rf-platynui": ()}, "libraries": []},
}


def test_instructions_with_official_skills(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_NINE)
    shop = _skill_project(outside / "shop", "shop-conventions", "shop-data")
    monkeypatch.chdir(shop)
    text = _server().instructions or ""
    assert len(text) <= 2500
    assert _MAPPING in text and "debug=rf_debug" in text
    assert "Their robotcode skill is skill://rf-robotcode/SKILL.md." in text
    assert "Official skills (9, robotframework-plugins): list_resources" in text and "library skills" not in text
    assert "| rf-robotcode | skill://rf-robotcode/SKILL.md |" in text
    assert "skill://shop-conventions/SKILL.md" in text and "skill://shop-data/SKILL.md" in text
    assert "skill://rf-browser/SKILL.md" not in text  # one line, not a row each
    assert "skill://rf-requests/SKILL.md" not in text  # the official rf-requests shadows the built-in row too


def test_instructions_without_official_skills(outside: Path) -> None:
    text = _server().instructions or ""
    assert _MAPPING not in text and "Official skills" not in text and "robotcode skill is" not in text
    assert "| rf-requests | skill://rf-requests/SKILL.md |" in text


# rf-bdd-routing: the rf-bdd row (D1, D2) and a catalogue that keeps every name (D4).

_BDD_ROW = "| Gherkin or Given/When/Then given as input | read skill://rf-bdd/SKILL.md first |"
_TEN = {**_NINE, "rf-core": {"skills": {**_NINE["rf-core"]["skills"], "rf-bdd": ()}, "libraries": []}}
_LIMIT = 2500


def _long_skill_project(path: Path, *skills: str) -> Path:
    """A project whose skills have descriptions longer than a catalogue row keeps (110 characters)."""
    _skill_project(path, *skills)
    for name in skills:
        long = f"{name}: " + "conventions for this project's suites, resources, data and naming, " * 2
        (path / ".robotframework" / "skills" / name / "SKILL.md").write_text(
            f'---\nname: {name}\ndescription: "{long.strip()}"\n---\n\n# {name}\n', encoding="utf-8"
        )
    return path


def _instructions(cfg: ServerConfig, **kwargs) -> str:
    from robotmcp.skills.provider import discover_skill_summaries

    return build_server_instructions(cfg, discover_skill_summaries(resolve_skill_roots(cfg)), **kwargs)


def _assert_catalogue_head(text: str) -> None:
    assert len(text) <= _LIMIT
    assert "## Skills (read with read_resource)" in text
    assert "| rf-robotcode | skill://rf-robotcode/SKILL.md |" in text


def _named(text: str, name: str) -> bool:
    """`name` has a row or is named in the final `more skills` row."""
    if f"| {name} | skill://{name}/SKILL.md |" in text:
        return True
    prefix = "| more skills | list_resources | "
    more = [line for line in text.splitlines() if line.startswith(prefix)]
    return bool(more) and name in more[-1].removeprefix(prefix).removesuffix(" |").split(", ")


def test_bdd_row_with_rf_bdd(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    text = _server().instructions or ""
    assert _BDD_ROW in text
    assert "Official skills (10, robotframework-plugins)" in text
    _assert_catalogue_head(text)


def test_no_bdd_row_without_rf_bdd(outside: Path, tmp_path: Path, monkeypatch) -> None:
    assert "rf-bdd" not in (_server().instructions or "")  # no package
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_NINE)
    assert "rf-bdd" not in (_server().instructions or "")


def test_bdd_row_from_a_ref_snapshot(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from robotmcp.skills import official
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_NINE)
    from robotframework_plugins import bundle as fake

    fake.remote.publish("latest", "1" * 40, _TEN)  # a snapshot that adds rf-bdd to a bundle without it
    snap = fake.fetch("latest")
    official.record_fetch("latest", snap, catalog_format=1, package_version="2026.11.0")
    official.load_official_skills.cache_clear()
    assert "rf-bdd" not in (_server(official_skills="bundled").instructions or "")
    text = _server(official_skills="latest").instructions or ""
    assert _BDD_ROW in text and "Official skills (10, robotframework-plugins)" in text


def test_bdd_row_from_a_project_skill_shadowing_the_official_one(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    shop = _skill_project(outside / "shop", "rf-bdd")
    monkeypatch.chdir(shop)
    text = _server().instructions or ""
    assert _BDD_ROW in text
    assert "Official skills (9, robotframework-plugins)" in text  # the project's rf-bdd is served instead
    assert _named(text, "rf-bdd")
    _assert_catalogue_head(text)


def test_catalogue_names_project_skills_next_to_ten_official_skills(
    outside: Path, tmp_path: Path, monkeypatch
) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    shop = _long_skill_project(outside / "shop", "team-conventions", "test-data")
    monkeypatch.chdir(shop)
    text = _server().instructions or ""
    _assert_catalogue_head(text)
    assert _BDD_ROW in text
    assert _named(text, "team-conventions") and _named(text, "test-data")
    assert "| ... | list_resources |" not in text


def test_catalogue_keeps_its_head_when_custom_hints_fail(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    errors = [f"hints.toml:{n}: rule 'r{n}': " + "x" * 100 for n in range(3)]
    assert all(len(e) >= 120 for e in errors)
    text = _instructions(ServerConfig(execution_mode="server"), hint_load_errors=errors)
    _assert_catalogue_head(text)
    assert _BDD_ROW in text and "Official skills (10, robotframework-plugins)" in text
    assert "Custom hints not loaded" in text and "rf-mcp doctor" in text
    assert "Project skills: list_resources shows them" in text  # started outside any project


def test_catalogue_in_client_mode(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    shop = _long_skill_project(outside / "shop", "team-conventions", "test-data")
    text = _instructions(ServerConfig(execution_mode="client", workspace_root=shop))
    _assert_catalogue_head(text)
    assert _BDD_ROW in text
    assert _named(text, "team-conventions") and _named(text, "test-data")


def test_catalogue_cuts_names_only_when_they_do_not_fit(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    names = [f"project-skill-with-a-long-name-{n:02d}" for n in range(12)]
    shop = _long_skill_project(outside / "shop", *names)
    monkeypatch.chdir(shop)
    for errors in ((), ["hints.toml:1: " + "y" * 400]):
        text = _instructions(ServerConfig(execution_mode="server"), hint_load_errors=errors)
        _assert_catalogue_head(text)
        last = text.splitlines()[-1]
        assert last.startswith("| more skills | list_resources | ") and last.endswith(", ... |")
        if errors:
            assert "rf-mcp doctor" in text


# require-fastmcp-4-2: skills through fastmcp 4.2's skills API; invalid folders are skipped, listings stay compact.


def _invalid_skill(folder: Path, frontmatter: str) -> Path:
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n\n# Invalid\n", encoding="utf-8")
    return folder


def test_scan_skips_a_folder_whose_name_differs_from_its_skill(tmp_path: Path) -> None:
    from robotmcp.skills.provider import scan_skills
    from tests.conftest import make_skill

    make_skill(tmp_path, "team-data")
    bad = _invalid_skill(tmp_path / "team_conventions", "name: team-conventions\ndescription: Team rules.")
    scan = scan_skills([tmp_path])
    assert list(scan.skills) == ["team-data"]
    assert [folder for folder, _ in scan.invalid] == [bad]
    assert "must match its SKILL.md name" in scan.invalid[0][1]


def test_scan_skips_a_skill_without_a_description(tmp_path: Path) -> None:
    from robotmcp.skills.provider import scan_skills

    _invalid_skill(tmp_path / "no-desc", "name: no-desc")
    scan = scan_skills([tmp_path])
    assert scan.skills == {}
    assert scan.invalid[0][1].startswith("description")


def test_scan_reports_frontmatter_that_is_not_yaml(tmp_path: Path) -> None:
    from robotmcp.skills.provider import scan_skills

    _invalid_skill(tmp_path / "colon", "name: colon\ndescription: Use when: writing tests")
    assert "not valid YAML" in scan_skills([tmp_path]).invalid[0][1]


async def test_an_invalid_project_skill_falls_back_to_the_official_one(
    outside: Path, tmp_path: Path, monkeypatch
) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    shop = _skill_project(outside / "shop")
    _invalid_skill(shop / ".robotframework" / "skills" / "rf-bdd", "name: rf-bdd")
    async with Client(_server(workspace_root=shop), **_LEGACY) as client:
        assert "From rf-core." in await _read(client, "skill://rf-bdd/SKILL.md")


async def test_one_invalid_project_skill_does_not_hide_the_others(outside: Path, fake_bundle, caplog) -> None:
    import logging

    shop = _skill_project(outside / "shop", "team-data")
    bad = _invalid_skill(shop / ".robotframework" / "skills" / "team_conventions", "name: team-conventions\ndescription: x")
    with caplog.at_level(logging.WARNING, logger="robotmcp.skills.provider"):
        async with Client(_server(workspace_root=shop), **_LEGACY) as client:
            uris = await _skill_uris(client)
            await _skill_uris(client)
            assert {"skill://team-data/SKILL.md", "skill://rf-browser/SKILL.md", "skill://rf-robotcode/SKILL.md"} <= uris
            assert not any("team_conventions" in u or "team-conventions" in u for u in uris)
            assert "rf-robotcode" in await _read(client, "skill://rf-robotcode/SKILL.md")
    assert sum(str(bad) in r.getMessage() for r in caplog.records) == 1  # once, not per request


async def test_listing_names_each_skill_twice_and_files_read_by_uri(outside: Path) -> None:
    from tests.conftest import make_skill

    shop = _skill_project(outside / "shop")
    make_skill(shop / ".robotframework" / "skills", "team-data", "fixtures.md", "naming.md")
    async with Client(_server(workspace_root=shop), **_LEGACY) as client:
        uris = await _skill_uris(client)
        assert {u for u in uris if u.startswith("skill://team-data/")} == {
            "skill://team-data/SKILL.md",
            "skill://team-data/_manifest",
        }
        assert await client.list_resource_templates() == []
        manifest = await _read(client, "skill://team-data/_manifest")
        assert "references/naming.md" in manifest
        assert (await _read(client, "skill://team-data/references/naming.md")).strip() == "# naming.md"


def test_the_server_starts_without_deprecation_warnings(outside: Path, fake_bundle) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _server()


def test_the_catalogue_leaves_an_invalid_project_skill_out(outside: Path, tmp_path: Path, monkeypatch) -> None:
    from tests.conftest import install_fake_bundle

    install_fake_bundle(monkeypatch, tmp_path / "official", plugins=_TEN)
    shop = _skill_project(outside / "shop")
    _invalid_skill(shop / ".robotframework" / "skills" / "team_conventions", "name: team-conventions\ndescription: x")
    monkeypatch.chdir(shop)
    text = _server().instructions or ""
    _assert_catalogue_head(text)
    assert "team_conventions" not in text and "team-conventions" not in text
