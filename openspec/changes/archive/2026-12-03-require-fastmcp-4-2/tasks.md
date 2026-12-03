# Tasks

## 1. Dependency floors

- [x] 1.1 In `pyproject.toml`, set `requires-python = ">=3.11"`, `fastmcp>=4.2,<5` and ruff `target-version = "py311"`. Run `uv lock` and `uv sync --group dev` (D1, D8).

  Verify:
  - `uv.lock` holds fastmcp and fastmcp-slim 4.2.6 and no `python_full_version < '3.11'` markers;
  - `uv run python -c "import fastmcp; print(fastmcp.__version__)"` prints 4.2.6;
  - `uv run ruff check .` passes.

## 2. Skills through fastmcp 4.2's public API

- [x] 2.1 In `src/robotmcp/skills/provider.py`, add `scan_skills(roots)` returning the served skills, their folders and the invalid folders with reasons. It walks the layers in order, takes only direct subfolders with a `SKILL.md`, skips hidden folders, uses `fastmcp.skills.Skill.from_directory`, and lets an invalid folder's name fall to the next layer (D2). `served_skills` and `discover_skill_summaries` take their names, folders and descriptions from it.

  Verify: new tests in `tests/test_skills_provider.py` for:
  - a mismatched folder name;
  - a missing `description`;
  - an invalid project `rf-bdd` that falls back to the official one;
  - a valid project skill next to an invalid one.
- [x] 2.2 Replace the fastmcp `SkillsDirectoryProvider` delegate with a `SkillCatalogProvider` subclass whose `load_skills()` returns `scan_skills(roots).skills`, and remove the import fallback.
  - Log one warning per invalid folder the first time it is seen.
  - `ProjectSkillsProvider._list_resources` keeps only `/SKILL.md` and `/_manifest` URIs, and `_list_resource_templates` returns none (D3).

  Verify: tests that through an in-memory client:
  - `list_resources` with the official package has `skill://rf-bdd/SKILL.md` and `skill://rf-bdd/_manifest` and no other `skill://rf-bdd/` entry;
  - a file named in `skill://rf-bdd/_manifest` reads by its URI;
  - with one invalid project skill, `skill://rf-robotcode/SKILL.md` still reads and the invalid one is not listed;
  - starting the server under `-W error::DeprecationWarning` raises no fastmcp deprecation warning.
- [x] 2.3 Show invalid skill folders in `rf-mcp doctor`: text output and the JSON field `invalid_skills` (folder and reason).

  Verify: a test in `tests/test_onboarding_cli.py` with a `team_conventions` folder named `team-conventions` checks both outputs.
- [x] 2.4 Check the instructions catalogue and the library pointers against invalid skills.

  Verify:
  - a project whose only project skill is invalid gets no catalogue row and no `more skills` name for it;
  - a pointer test in `tests/test_hint_skill_links.py` or `tests/test_skills_provider.py` shows an invalid library skill is not pointed to.
- [x] 2.5 In `scripts/generate_tool_reference.py`, say in the skills paragraph that each skill's `_manifest` names its files and that `read_resource` reads them by URI. Drop the now-empty templates line and regenerate `docs/MCP_TOOLS.md`.

  Verify: `uv run pytest tests/test_tool_reference.py -q`.

## 3. Tool annotations and case-insensitive enums

- [x] 3.1 Write the four `ToolAnnotations` constants in `src/robotmcp/server.py` with SDK v2 names (D4).

  Verify: a test that compares each tool's published annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) with the values before the change.
- [x] 3.2 Replace `tolerant_literal` with `args.CaseInsensitive` and use `Annotated[Literal[...], CaseInsensitive()]` for `Target`, `Shell`, `StopScope` and the five `action` parameters (D5).

  Verify:
  - the existing case-insensitive tests pass (`rf_results action="Summary"`);
  - a new test checks that `"ID"` maps to `"id"` and `"nope"` is rejected;
  - the tool reference test shows unchanged schemas.

## 4. Type checking

- [x] 4.1 Fix the remaining errors (D6):
  - the typed `kw` and `run_options` dicts and the second `instruction` assignment in `session_runner.py`;
  - `profiles`, `children` and the filtered notes in `cli_runner.py`;
  - `applies_to` in `hints/engine.py` and `hints/loader.py`, where the loader rejects values other than `runtime` and `static` through the custom-hint error path.

  Verify:
  - `uv run mypy src` reports no errors;
  - a loader test with `applies_to = ["bogus"]` gets the custom-hint error that names the rule.
- [x] 4.2 Add `[tool.mypy]` to `pyproject.toml` (`files = ["src"]`, `python_version = "3.11"`, `warn_unused_ignores = true`). Add a `typecheck` job to `.github/workflows/ci.yml` (ubuntu-latest, Python 3.11, `uv sync --group dev`, `uv run mypy`) that fails on any error (D7).

  Verify:
  - `uv run mypy` with no arguments passes;
  - the workflow YAML parses;
  - adding `ToolAnnotations(readOnlyHint=True)` to a scratch copy of `server.py` makes `uv run mypy` fail.

## 5. Python 3.11 floor in CI and docs

- [x] 5.1 Drop `'3.10'` from the CI test matrix. In `README.md` and `docs/GETTING_STARTED.md` say "Python 3.11+", and in `docs/RELEASE_NOTES_v2.0.0.md` "3.11 to 3.12 are tested". Replace the `# noqa: UP017 (Python 3.10)` uses in `src/robotmcp/skills/official.py` with `datetime.UTC` (D8).

  Verify:
  - `grep -rn "3\.10" README.md docs .github src pyproject.toml` finds no Python 3.10 support claims;
  - `uv run pytest tests/test_official_channel.py tests/test_official_package.py -q` passes.

## 6. Integration

- [x] 6.1 Run `uv run ruff check .`, `uv run mypy` and `uv run pytest -q`; all must pass. Then run `openspec validate require-fastmcp-4-2 --strict`.
- [x] 6.2 Measure through an in-memory client in a project with one valid and one invalid project skill:
  - the number of listed resources;
  - the length of the `list_resources` tool result;
  - the time of `list_resources`.

  Verify: about 26 resources (the official, built-in and valid project skills, two each), a tool result near 7,500 characters, and a time within 20% of the 80 ms measured before. Record the numbers in the PR description.

  Measured on 2026-12-03 with fastmcp 4.2.6:
  - 26 resources for 13 skills, because the invalid `team_conventions` folder is left out;
  - a `list_resources` result of 5,609 characters, against 7,552 on 4.1.8 (which also listed 13 resource templates) and 35,622 on 4.2.6 without the filter;
  - a median of 74 ms over 10 calls (66 to 88 ms).

## Workflow follow-up

- Open a PR stacked on #167 (`feature/rf-bdd-routing`). Merge only after #167, after CI passes and when the user asks.
- Archive the change after merge.
