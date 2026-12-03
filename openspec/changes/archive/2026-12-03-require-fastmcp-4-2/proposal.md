# Proposal

## Why

rf-mcp allows `fastmcp>=3.0,<5` and locks 4.1.8, but new installs already get fastmcp 4.2.6: `uv tool install` from GitHub ignores `uv.lock`. In 4.2 the skills provider that rf-mcp uses on 4.1, `fastmcp.server.providers.skills`, is deprecated, and fastmcp says it will be removed in 4.3. On 4.2, rf-mcp's import switches to the new `fastmcp.skills.provider` automatically, and that provider behaves differently. Spikes on 2026-12-03 with today's code and fastmcp 4.2.6 found:

- **One invalid skill folder takes down every skill.** A project skill whose folder name does not match its `SKILL.md` name, or whose frontmatter has no `description`, makes `SkillsDirectoryProvider` raise `ValueError`. rf-mcp serves the project, `--skills-dir`, official and built-in skills through one provider, so none of them can be read any more. On 4.1.8 the same folder is served.
- **The resource listing grows almost fivefold.** Every supporting file is listed as its own resource:

  | fastmcp | Listed resources | Resource templates | `list_resources` result |
  | --- | --- | --- | --- |
  | 4.1.8 | 26 | 13 | 7,552 characters |
  | 4.2.6 | 178 | 0 | 35,622 characters |

  Tools-only clients pay that cost in context on every `list_resources` call.

`mypy src` reports 47 errors, and none of them is a runtime bug today:

- 14 come from MCP SDK 2's snake_case `ToolAnnotations` fields.
- 1 comes from the two-path provider import.
- The other 32 are typing patterns from the rebuild in #142.

Nothing enforces mypy: CI doesn't run it and `pyproject.toml` has no `[tool.mypy]` section. The non-deprecated provider path needs fastmcp 4.2, and fastmcp 4.2 requires Python 3.11. Python 3.10 reached end of life in October 2026. So this change requires fastmcp 4.2 and Python 3.11.

## What Changes

- **BREAKING:** `requires-python` becomes `>=3.11`. Python 3.10 leaves CI, ruff's target and the docs.
- **Dependency:** `fastmcp>=4.2,<5`, locked at 4.2.6. fastmcp-slim moves with it, and the lock's Python 3.10 splits disappear.
- **Skills API:** skills are served through fastmcp 4.2's public skills API. There is no fallback to the deprecated provider path.
- **Invalid skill folders:** a folder that isn't a valid Agent Skill is skipped instead of failing the whole set.
  - The same name from the next skill layer is served instead.
  - The server logs a warning, `rf-mcp doctor` lists the folder and the reason, and the instructions catalogue and library pointers name only skills that are served.
- **Listing:** `list_resources` lists each skill's `SKILL.md` and `_manifest` only. Supporting files stay readable by their `skill://<name>/<path>` URI, and `_manifest` names them.
- **Tool annotations:** written with MCP SDK 2 field names. The published annotations are unchanged.
- **Case-insensitive enums:** an `Annotated[Literal[...], CaseInsensitive()]` marker replaces the `tolerant_literal(...)` function, with the same tool schemas and the same tolerant behaviour.
- **Type checking:** the keyword-argument dicts get types and the remaining inference errors are fixed, so `mypy src` passes. A `[tool.mypy]` section and a CI type-check job keep it that way.
- **Tool reference:** `docs/MCP_TOOLS.md` is regenerated where the fastmcp upgrade changes it.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `mcp-skills-provider`:
  - serving skills names fastmcp 4.2's skills API;
  - new requirements:
    - the listing stays compact;
    - invalid skill folders are skipped instead of failing every skill;
    - invalid skill folders are reported.
- `ci-quality-scanning`: a new requirement makes the type check a build gate, separate from the findings-only quality analysis.

## Impact

- **Code:**
  - `src/robotmcp/skills/provider.py`: provider, skill scan, catalogue and `served_skills`.
  - `src/robotmcp/skills/pointers.py`: through `served_skills`.
  - `src/robotmcp/onboarding/cli.py`: doctor.
  - `src/robotmcp/server.py`: annotations and `CaseInsensitive`.
  - `src/robotmcp/args.py`.
  - `src/robotmcp/runner/session_runner.py` and `src/robotmcp/runner/cli_runner.py`: typing.
  - `src/robotmcp/hints/engine.py` and `src/robotmcp/hints/loader.py`: typing.
- **Tests:** new tests for invalid skill folders, the compact listing and reading an unlisted file. The tool reference test follows the regenerated docs.
- **Dependencies:** `pyproject.toml` (`requires-python`, fastmcp, `[tool.mypy]`, ruff `target-version`) and `uv.lock`.
- **CI:** `.github/workflows/ci.yml` (matrix without 3.10, a type-check job).
- **Docs:** `README.md`, `docs/GETTING_STARTED.md` and `docs/MCP_TOOLS.md`.
- **Users:**
  - Python 3.10 installs can't install this version.
  - Project skills that fastmcp 4.2 rejects are no longer served. `rf-mcp doctor` says why, where 4.1 served them silently.
- **Branch:** this change builds on `feature/rf-bdd-routing` (#167), which also changes `provider.py`.
