"""The server instructions each arm gets.

- `before`: rf-mcp's builder before rf-bdd-routing (arms A and B; B adds a row to the finished text);
- `build`: the rf-bdd-routing builder (arms C, D and E), with the broad row (C), no row (D) or the narrow row (E).

Both leave out the custom-hints note: the evaluation projects have no custom hints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from robotmcp.config import ServerConfig
from robotmcp.skills import provider as P
from robotmcp.skills.official import load_official_skills

BROAD_ROW = "| Given/When/Then, Gherkin, acceptance criteria | read skill://rf-bdd/SKILL.md first |\n"
NARROW_ROW = "| Gherkin or Given/When/Then given as input | read skill://rf-bdd/SKILL.md first |\n"

BEFORE_COMMANDS = (
    "Official skills (robotframework-plugins) show robotcode commands; run them through rf-mcp: robotcode repl = "
    "rf_repl, robot = rf_run, discover = rf_discover, analyze = rf_analyze, results = rf_results, doc/libdoc = "
    "rf_doc, debug = rf_debug."
)
BEFORE_CATALOG = (
    "Official library skills ({count}, robotframework-plugins): list_resources; the ones matching your project's "
    "libraries come with your first tool result as project_skills."
)
COMMANDS = (
    "Official skills show robotcode commands; run them through rf-mcp: repl=rf_repl, robot=rf_run, "
    "discover=rf_discover, analyze=rf_analyze, results=rf_results, doc/libdoc=rf_doc, debug=rf_debug. "
    "Their robotcode skill is skill://rf-robotcode/SKILL.md."
)
CATALOG = (
    "Official skills ({count}, robotframework-plugins): list_resources; the ones matching your project's libraries "
    "come with your first tool result as project_skills."
)
MORE = "| more skills | list_resources | {names} |"
LIMIT = 2500


def _routing(config: ServerConfig, skills: Sequence[dict[str, str]], bdd_row: str) -> str:
    mode = config.resolved_mode()
    steps = ((P._READ_STEP,) if mode == "server" else ()) + P._STEPS
    names = {s["name"] for s in skills}
    return P._ROUTING.format(
        mode=mode,
        read_row=P._READ_ROW if mode == "server" else "",
        ui_row=P._UI_ROW if "rf-locators" in names else "",
        bdd_row=bdd_row if "rf-bdd" in names else "",
        steps="\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1)),
    )


def _split(config: ServerConfig, skills: Sequence[dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    """The official skills, and the catalogue rows of the others with rf-robotcode first."""
    official_roots = set(load_official_skills(config.official_skills).skills_dirs.values())
    official = [s for s in skills if s.get("path") and Path(s["path"]).parent in official_roots]
    rows = [s for s in skills if s not in official]
    rows.sort(key=lambda s: s["name"] != "rf-robotcode")
    return official, rows


def _row(skill: dict[str, str]) -> str:
    desc = skill["description"]
    if len(desc) > 110:
        desc = desc[:107].rstrip() + "..."
    return f"| {skill['name']} | {skill['uri']} | {desc} |"


def _head(config: ServerConfig, official: list[dict[str, str]], catalog: str) -> list[str]:
    head = ["", "## Skills (read with read_resource)"]
    if config.resolved_mode() == "server" and config.workspace_root is None and config.startup_root()[1] == "cwd":
        head.append(P._PROJECT_SKILLS_NOTE)
    if official:
        head.append(catalog.format(count=len(official)))
    return head + ["| Skill | URI | About |", "|---|---|---|"]


def before(config: ServerConfig, skills: Sequence[dict[str, str]], extra_row: str = "") -> str:
    """rf-mcp's instructions before rf-bdd-routing; `extra_row` goes in after the routing rows (arm B)."""
    official, rows = _split(config, skills)
    text = _routing(config, skills, "")
    if official:
        text += "\n" + BEFORE_COMMANDS + "\n"
    lines = [text.rstrip("\n")]
    for line in _head(config, official, BEFORE_CATALOG) + [_row(s) for s in rows]:
        if len("\n".join(lines + [line])) > LIMIT - 40:
            lines.append("| ... | list_resources | more skills |")
            break
        lines.append(line)
    out = "\n".join(lines)
    if extra_row:
        anchor = "| an error the attached hints"
        out = out.replace(anchor, extra_row + anchor, 1)
    return out


def build(config: ServerConfig, skills: Sequence[dict[str, str]], row: str = NARROW_ROW) -> str:
    """The rf-bdd-routing instructions with `row` as the rf-bdd row ("" for none)."""
    official, rows = _split(config, skills)
    text = _routing(config, skills, row)
    if official:
        text += "\n" + COMMANDS + "\n"
    out = [text.rstrip("\n")] + _head(config, official, CATALOG)
    names = [s["name"] for s in rows]
    for i, line in enumerate(_row(s) for s in rows):
        tail = [MORE.format(names=", ".join(names[i + 1:]))] if names[i + 1:] else []
        if i == 0 or len("\n".join(out + [line] + tail)) <= LIMIT:
            out.append(line)
            continue
        left = names[i:]
        while left != ["..."] and len("\n".join(out + [MORE.format(names=", ".join(left))])) > LIMIT:
            left = left[: -2 if left[-1] == "..." else -1] + ["..."]
        out.append(MORE.format(names=", ".join(left)))
        break
    return "\n".join(out)
