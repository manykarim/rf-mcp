# Proposal

## Why

robotcode 2.9.0 is released. rf-mcp still requires the pre-release `robotcode[all]>=2.9.0.dev230`, tells users to install a pre-release, and pins every robotcode sub-package exactly so uv accepts pre-releases. The upstream `robotcode` skill was released with it as plugin 2.9.0 (`robotframework-agent-plugins` `next` at a6198b2), and nine commits since rf-mcp mapped practices P1-P46 are not reflected in the built-in `rf-robotcode` skill. rf-mcp's tests pass unchanged against 2.9.0 (649 passed, 36 skipped), so the update is safe now.

## What Changes

- **BREAKING**: the minimum robotcode becomes the release `robotcode[all]>=2.9.0`. A project whose own robotcode is a 2.9.0 pre-release no longer runs it directly; rf-mcp layers its own robotcode onto the project interpreter instead, as it already does for older versions. `rf-mcp doctor`, the install hint and the "robotcode too old" hint name 2.9.0.
- `uv.lock` resolves the robotcode 2.9.0 release. Install instructions in README and docs drop the pre-release wording (`--prerelease`, `dev230`, "release candidate").
- The `rf-robotcode` skill's practice checklist is re-synced with plugin 2.9.0 and pinned to that commit: new rows for `results compare`, the `diff --exit-code` gate, isolated runners without project libraries, project rules defined elsewhere first, resource imports, messages cut to whole lines, and `.set` scopes with typed values; changed rows for another run's results and debug runs started again.
- The skill's debugging reference documents `.set --test`, `--suite` and `--global` and typed values; the REPL reference notes that a bare `${x}` now prints its value.
- `rf_results action="summary"` accepts `message_chars`, which robotcode 2.9.0 supports for `summary` as well as `show`.
- The single-file selection warning of `rf_run` and `rf_debug` also covers `.robot.md` suite files.

Not in this change: `rf_results action="compare"` (several runs side by side) is a new tool action and gets its own change; until then the checklist lists it as not available in rf-mcp, with pairwise `diff` as the way.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `hybrid-execution-modes`: the minimum robotcode version named by the project-robotcode check, doctor and the hints becomes 2.9.0.
- `mcp-skills-provider`: the built-in `rf-robotcode` skill covers the upstream practices of plugin 2.9.0, pinned to a commit, instead of P1-P46 of an unpinned `next`.
- `robotcode-mcp-tools`: `rf_results` passes `message_chars` for `summary`; the selection warning covers `.robot.md` files.

## Impact

- `pyproject.toml`, `uv.lock`: robotcode requirement and lock.
- `src/robotmcp/runner/environment.py` (`MIN_ROBOTCODE`, `INSTALL_HINT`, `own_robotcode_requirements`), `src/robotmcp/hints/builtin_rules.py` (too-old hint), `src/robotmcp/runner/cli_runner.py` (`message_chars`, `selection_warning`), `src/robotmcp/server.py` (`message_chars` description).
- `src/robotmcp/skills/builtin/rf-robotcode/` (`references/practices.md`, `debugging.md`, `repl-authoring.md`, `results.md`, `config-profiles.md`).
- Tests: `test_environment.py`, `test_builtin_skills.py`, `test_cli_fixes.py`, `test_server_tools.py`, `test_project_config.py`.
- Docs: `README.md`, `docs/GETTING_STARTED.md`, `docs/CONFIGURATION.md`, `docs/DOCKER.md`, release notes.
- Users: projects that pin a 2.9.0 pre-release keep working through the layered robotcode; doctor tells them to update.
