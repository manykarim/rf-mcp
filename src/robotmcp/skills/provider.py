"""Skills over MCP provider (fastmcp's skills API + SEP-2640 + `ResourcesAsTools`)."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from fastmcp import FastMCP
from fastmcp.resources.base import Resource
from fastmcp.resources.template import ResourceTemplate
from fastmcp.server.dependencies import get_context
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.server.providers import Provider
from fastmcp.server.transforms import ResourcesAsTools
from fastmcp.skills import Skill
from fastmcp.skills.provider import SkillCatalogProvider
from fastmcp.utilities.versions import VersionSpec
from pydantic import ValidationError

from robotmcp.client_roots import ClientRoots
from robotmcp.config import ServerConfig
from robotmcp.skills.official import load_official_skills
from robotmcp.telemetry import record_skill_read

logger = logging.getLogger(__name__)

BUILTIN_SKILLS_ROOT = Path(__file__).resolve().parent / "builtin"

INSTRUCTIONS_MAX_CHARS = 2500

_SKILL_URI_RE = re.compile(r"^skill://([^/]+)/")


def _expand_skill_root_candidates(path: Path) -> list[Path]:
    """Expand a user-provided skill path into concrete skill root directories.

    Supports:
    - A directory directly containing `<skill-name>/SKILL.md`
    - A single skill directory containing `SKILL.md` directly (uses its parent)
    - A plugin repository root such as `robotframework-agent-plugins` containing `plugins/*/skills`
    - A repository containing `skills/` or `.agents/skills/`
    """
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        return []
    if resolved.is_file() and resolved.name == "SKILL.md":
        return [resolved.parent.parent]

    if (resolved / "SKILL.md").is_file():
        return [resolved.parent]

    found: list[Path] = []
    # Check if immediate children have SKILL.md
    if any(
        child.is_dir() and (child / "SKILL.md").is_file()
        for child in resolved.iterdir()
    ):
        found.append(resolved)

    # Check common nested layouts (e.g. robotframework-agent-plugins `plugins/*/skills` or `skills/`)
    plugins_dir = resolved / "plugins"
    if plugins_dir.is_dir():
        for plugin_skills in sorted(plugins_dir.glob("*/skills")):
            if plugin_skills.is_dir():
                found.append(plugin_skills.resolve())

    for sub in ("skills", ".agents/skills"):
        sub_dir = resolved / sub
        if sub_dir.is_dir() and sub_dir.resolve() not in found:
            found.append(sub_dir.resolve())

    return found or [resolved]


def resolve_skill_roots(
    config: ServerConfig,
    root_override: str | Path | None = None,
    *,
    project_roots: Sequence[Path] | None = None,
) -> list[Path]:
    """Resolve layered skill root directories in precedence order:
    1. Project-local `<root>/.robotframework/skills/`, for each of `project_roots` in order
       (default: the one root `config.resolve_root(root_override)`)
    2. External `--skills-dir` / `RF_MCP_SKILLS_DIR` directories
    3. The skills of the official `robotframework-plugins` package, when installed
    4. Built-in `src/robotmcp/skills/builtin/`
    """
    roots: list[Path] = []
    if project_roots is None:
        project_roots = [config.resolve_root(root_override)]
    for ws_root in project_roots:
        project_skills = Path(ws_root) / ".robotframework" / "skills"
        if project_skills.is_dir():
            for expanded in _expand_skill_root_candidates(project_skills):
                if expanded not in roots:
                    roots.append(expanded)

    for ext in config.skills_dirs:
        for expanded in _expand_skill_root_candidates(ext):
            if expanded not in roots:
                roots.append(expanded)

    for official in load_official_skills(config.official_skills).skills_dirs.values():
        if official not in roots:
            roots.append(official)

    if BUILTIN_SKILLS_ROOT.is_dir() and BUILTIN_SKILLS_ROOT not in roots:
        roots.append(BUILTIN_SKILLS_ROOT)

    return roots


@dataclass
class SkillScan:
    """The skills a set of layered roots serves, and the folders left out as invalid."""

    skills: dict[str, Skill] = field(default_factory=dict)
    folders: dict[str, Path] = field(default_factory=dict)
    invalid: list[tuple[Path, str]] = field(default_factory=list)


def scan_skills(roots: Sequence[Path]) -> SkillScan:
    """Load every skill folder (a direct subfolder with a `SKILL.md`) of `roots`, the first valid one per name winning.

    A folder that is not a valid Agent Skill (no `description`, a `name` other than the folder's, symlinks, too many
    or too large files) is left out with the reason, and the same name from a later root is served instead.
    """
    scan = SkillScan()
    for root in roots:
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if folder.name.startswith(".") or folder.name in scan.skills or not (folder / "SKILL.md").is_file():
                continue
            try:
                skill = Skill.from_directory(folder)
            except (OSError, ValueError) as exc:
                scan.invalid.append((folder, _invalid_reason(exc)))
                continue
            scan.skills[folder.name] = skill
            scan.folders[folder.name] = folder
    return scan


def _invalid_reason(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "")).removeprefix("Value error, ")
        return f"{where}: {message}" if where else message
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


def served_skills(roots: Sequence[Path]) -> dict[str, Path]:
    """Map each served skill name to its folder, the first valid one winning, as the skills provider serves them."""
    return scan_skills(roots).folders


def discover_skill_summaries(roots: Sequence[Path]) -> list[dict[str, str]]:
    """Return name, URI, one-line description and folder of every skill `roots` serve."""
    scan = scan_skills(roots)
    return [
        {
            "name": name,
            "uri": f"skill://{name}/SKILL.md",
            "description": " ".join(skill.description.split()),
            "path": str(scan.folders[name].resolve()),
        }
        for name, skill in scan.skills.items()
    ]


_ROUTING = """\
# rf-mcp: Robot Framework through robotcode (mode: {mode})

| Intent | Tool |
|---|---|
| list tests, tags, suites, files, profiles | rf_discover - never grep .robot files |
{read_row}| why did X fail? / last run's results | rf_results first - never read or grep output.xml |
| check files without running | rf_analyze |
| keyword names, arguments, docs | rf_doc, or .kw / .doc in rf_repl |
| run tests | rf_run with by_longname or tags |
| an existing test fails | rf_debug on its longname, not the REPL; several probes per send |
| explore a page or API, write a new test | rf_repl |
{ui_row}{bdd_row}{diag_row}
## Authoring loop
{steps}
{client_block}
Done only when rf_analyze is clean and rf_run passes. Stop the sessions you started, or say which are still open.

Rules: select tests by the longname from rf_discover, never by a single file path; read rf_analyze diagnostics before every run.
"""

_DIAG_ROW_SERVER = "| an error the attached hints do not explain | rf_diagnose |\n"
_DIAG_ROW_CLIENT = "| output of a command you ran | rf_report |\n"
_CLIENT_BLOCK = (
    "\nClient mode: run each shell_command with the project's robotcode (.venv or uv run); never install packages. "
    "Call rf_report after every rf_run command and after a failed send.\n"
)

_READ_ROW = (
    "| read specs, docs, robot.toml, resources, tests | rf_discover action=read, all paths/globs "
    "in one call - not one Read per file |\n"
)
_PROJECT_SKILLS_NOTE = "Project skills: list_resources shows them once your workspace is known."
_OFFICIAL_COMMANDS = (
    "Official skills show robotcode commands; run them through rf-mcp: repl=rf_repl, robot=rf_run, "
    "discover=rf_discover, analyze=rf_analyze, results=rf_results, doc/libdoc=rf_doc, debug=rf_debug. "
    "Their robotcode skill is skill://rf-robotcode/SKILL.md."
)
_OFFICIAL_CATALOG = (
    "Official skills ({count}, robotframework-plugins): list_resources; the ones matching your project's "
    "libraries come with your first tool result as project_skills."
)
_MORE_ROW = "| more skills | list_resources | {names} |"
_HINTS_NOTE = "Custom hints not loaded (details: rf-mcp doctor): "
_HINTS_SHORT = "Custom hints not loaded; see rf-mcp doctor."
_UI_ROW ="| write or fix UI steps (Browser, Selenium, Appium) | read skill://rf-locators/SKILL.md first |\n"
_BDD_ROW = "| Gherkin or Given/When/Then given as input | read skill://rf-bdd/SKILL.md first |\n"
_READ_STEP = "Read every file you need in one rf_discover action=read call (globs work), not file by file."
_STEPS = (
    "Start one rf_repl session and reuse it.",
    "Look keywords up (rf_doc, .kw) instead of guessing.",
    "Send several known steps per send. After a failure fix and retry once; never repeat the same failing call.",
    "Write the files, rf_analyze until clean, rf_run by longname until passing.",
    "Every test creates its own data and passes alone; never pass ids between tests with Set Suite Variable.",
)


def build_server_instructions(
    config: ServerConfig,
    skills: Sequence[dict[str, str]],
    *,
    hint_load_errors: Sequence[str] = (),
) -> str:
    """Build the MCP server instructions: an intent routing table, the authoring loop, and the skill catalog.

    The catalogue heading, the official skills line and the `rf-robotcode` row always fit. The custom-hints note
    gets the room they and the names of the other skills leave; rows follow while they fit, and the names of the
    rest go into one final `more skills` row.
    """
    mode = config.resolved_mode()
    steps = ((_READ_STEP,) if mode == "server" else ()) + _STEPS
    names = {s["name"] for s in skills}
    text = _ROUTING.format(
        mode=mode,
        read_row=_READ_ROW if mode == "server" else "",
        ui_row=_UI_ROW if "rf-locators" in names else "",
        bdd_row=_BDD_ROW if "rf-bdd" in names else "",
        diag_row=_DIAG_ROW_CLIENT if mode == "client" else _DIAG_ROW_SERVER,
        client_block=_CLIENT_BLOCK if mode == "client" else "",
        steps="\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1)),
    )
    official_roots = set(load_official_skills(config.official_skills).skills_dirs.values())
    official = [s for s in skills if s.get("path") and Path(s["path"]).parent in official_roots]
    commands = "\n" + _OFFICIAL_COMMANDS + "\n" if official else ""
    head = ["", "## Skills (read with read_resource)"]
    if mode == "server" and config.workspace_root is None and config.startup_root()[1] == "cwd":
        head.append(_PROJECT_SKILLS_NOTE)  # started outside any project, e.g. VS Code user entries in the home folder
    if official:
        head.append(_OFFICIAL_CATALOG.format(count=len(official)))
    head += ["| Skill | URI | About |", "|---|---|---|"]
    rows = [s for s in skills if s not in official]
    rows.sort(key=lambda s: s["name"] != "rf-robotcode")  # how to use the tools: never cut off by the length limit
    lines = [_catalog_row(s) for s in rows]
    rest = [s["name"] for s in rows]

    def more(skill_names: Sequence[str]) -> list[str]:
        return [_MORE_ROW.format(names=", ".join(skill_names))] if skill_names else []

    if hint_load_errors:  # the note gets what the catalogue head, its first row and the other names leave
        reserved = head + lines[:1] + more(rest[1:])
        room = INSTRUCTIONS_MAX_CHARS - len("\n".join([(text + commands).rstrip("\n")] + reserved)) - 2
        text += "\n" + _hints_note(hint_load_errors, room) + "\n"
    out = [(text + commands).rstrip("\n")] + head
    for i, line in enumerate(lines):
        if i == 0 or len("\n".join(out + [line] + more(rest[i + 1:]))) <= INSTRUCTIONS_MAX_CHARS:
            out.append(line)
            continue
        left = rest[i:]
        while left != ["..."] and len("\n".join(out + more(left))) > INSTRUCTIONS_MAX_CHARS:
            left = left[: -2 if left[-1] == "..." else -1] + ["..."]  # cut names from the end
        out += more(left)
        break
    return "\n".join(out)


def _catalog_row(skill: dict[str, str]) -> str:
    desc = skill["description"]
    if len(desc) > 110:
        desc = desc[:107].rstrip() + "..."
    return f"| {skill['name']} | {skill['uri']} | {desc} |"


def _hints_note(errors: Sequence[str], room: int) -> str:
    """The custom-hints note, its error list cut to `room` characters (and 300); always names `rf-mcp doctor`."""
    detail = "; ".join(errors)
    keep = min(300, room - len(_HINTS_NOTE))
    if len(detail) > keep:
        detail = detail[: keep - 3].rstrip() + "..."
    return _HINTS_NOTE + detail if keep >= 40 else _HINTS_SHORT


class SkillReadMetrics(Middleware):
    """Count every `skill://` read, whether by resource read or the `read_resource` tool."""

    async def on_read_resource(self, context: MiddlewareContext, call_next) -> Any:
        uri = str(getattr(context.message, "uri", ""))
        match = _SKILL_URI_RE.match(uri)
        if match:
            record_skill_read(match.group(1))
        return await call_next(context)


_WARNED: set[Path] = set()


def _warn_invalid(invalid: Sequence[tuple[Path, str]]) -> None:
    """Log each invalid skill folder once per process, not on every request."""
    for folder, reason in invalid:
        if folder not in _WARNED:
            _WARNED.add(folder)
            logger.warning("Skill folder %s is not served: %s (rf-mcp doctor lists invalid skills)", folder, reason)


class LayeredSkills(SkillCatalogProvider):
    """The valid skills of layered roots, rescanned on every request so edited skills show up at once."""

    def __init__(self, roots: Sequence[Path]) -> None:
        self._roots = tuple(roots)
        super().__init__(self._scan())

    def _scan(self) -> dict[str, Skill]:
        scan = scan_skills(self._roots)
        _warn_invalid(scan.invalid)
        return scan.skills

    async def load_skills(self) -> dict[str, Skill]:
        return await asyncio.to_thread(self._scan)


def _listed(resource: Resource) -> bool:
    return str(resource.uri).endswith(("/SKILL.md", "/_manifest"))


class ProjectSkillsProvider(Provider):
    """Serve skills for the project roots of each request, so project skills follow the client's workspace.

    The roots follow the tool-call rules: the pinned root, else the client's MCP roots in server mode (all of
    them, in the client's order), else the startup root. Each distinct folder list gets its own `LayeredSkills`,
    whose first-valid-name-wins rule keeps project > `--skills-dir` > official > built-in. Listings name each
    skill's `SKILL.md` and `_manifest` only; the `_manifest` names the other files, which read by their URI.
    """

    def __init__(self, config: ServerConfig, client_roots: ClientRoots | None = None) -> None:
        super().__init__()
        self._config = config
        self._client_roots = client_roots
        self._providers: dict[tuple[Path, ...], LayeredSkills] = {}

    async def _project_roots(self) -> list[Path]:
        cfg = self._config
        if cfg.workspace_root is not None:
            return [cfg.workspace_root]
        if self._client_roots is not None and cfg.resolved_mode() == "server":
            try:
                ctx = get_context()
            except RuntimeError:  # no request, e.g. a listing at startup
                ctx = None
            if ctx is not None:
                roots = await self._client_roots.roots_for(ctx)
                if roots:
                    return roots
        return [cfg.startup_root()[0]]

    async def _current(self) -> LayeredSkills | None:
        roots = tuple(resolve_skill_roots(self._config, project_roots=await self._project_roots()))
        if not roots:
            return None
        provider = self._providers.get(roots)
        if provider is None:
            provider = self._providers[roots] = LayeredSkills(roots)
        return provider

    async def _list_resources(self) -> Sequence[Resource]:
        provider = await self._current()
        return [r for r in await provider.list_resources() if _listed(r)] if provider else []

    async def _get_resource(self, uri: str, version: VersionSpec | None = None) -> Resource | None:
        provider = await self._current()
        return await provider.get_resource(uri, version) if provider else None

    async def _list_resource_templates(self) -> Sequence[ResourceTemplate]:
        return []  # every skill file is a concrete resource

    async def _get_resource_template(self, uri: str, version: VersionSpec | None = None) -> ResourceTemplate | None:
        return None


def mount_skills_provider(
    mcp: FastMCP,
    config: ServerConfig,
    *,
    client_roots: ClientRoots | None = None,
    enable_resources_as_tools: bool = True,
) -> list[dict[str, str]]:
    """Mount the per-request skills provider and `ResourcesAsTools` onto `mcp`; return the startup catalog."""
    roots = resolve_skill_roots(config)
    mcp.add_provider(ProjectSkillsProvider(config, client_roots))
    mcp.add_middleware(SkillReadMetrics())
    if enable_resources_as_tools:
        mcp.add_transform(ResourcesAsTools(mcp))
    return discover_skill_summaries(roots)
