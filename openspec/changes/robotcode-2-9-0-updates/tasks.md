# Tasks

## 1. Minimum robotcode 2.9.0

- [x] 1.1 Set `robotcode[all]>=2.9.0` in `pyproject.toml` and `MIN_ROBOTCODE = "2.9.0"` in `src/robotmcp/runner/environment.py`; run `uv lock --upgrade-package robotcode` (plus its `robotcode-*` sub-packages) and `uv sync`; verify `uv.lock` lists every `robotcode*` package at 2.9.0 and `uv run robotcode --version` prints 2.9.0
- [x] 1.2 Update the `own_robotcode_requirements` docstring to say the exact sub-package pins keep the layer equal to rf-mcp's own robotcode (design D2), and the rule-27 comment in `src/robotmcp/hints/builtin_rules.py`; verify `test_environment.py` passes
- [x] 1.3 Update tests that name dev229/dev230: doctor and project-robotcode scenarios use 2.9.0.dev230 as the version below the minimum (hybrid-execution-modes spec), the install hint asserts `>=2.9.0` with no pre-release flag; verify `test_environment.py`, `test_project_config.py`, `test_hints.py`, `test_cli_fixes.py` and `test_server_tools.py` pass
- [x] 1.4 Remove the pre-release wording and set the floor to 2.9.0 in `README.md`, `docs/GETTING_STARTED.md`, `docs/CONFIGURATION.md`, `docs/DOCKER.md` and `docs/RELEASE_NOTES_v2.0.0.md` (no "currently a pre-release", no `--prerelease=allow` / `pip --pre` advice; the layering paragraph in CONFIGURATION.md keeps the exact-pin reason from D2); add a release-notes line that a project robotcode 2.9.0 pre-release is now layered over; verify `test_docs_versions.py` passes and `grep -rn "dev230\|prerelease" README.md docs` finds nothing outdated

## 2. rf_results and rf_run

- [x] 2.1 Pass `--message-chars` for `summary` as well as `show` and `diff` in `cli_runner.py`, and change the `message_chars` description in `server.py` to name all three; add a test that `action="summary", message_chars=400` emits `results summary ... --message-chars 400`; verify it passes
- [x] 2.2 Let `selection_warning` treat a single `.robot.md` path like a `.robot` path; add a test with a project whose `paths` hold `tests/login.robot.md` and verify the warning names the `by_longname` selection; verify the existing `.robot` warning tests still pass

## 3. rf-robotcode skill re-sync with plugin 2.9.0

- [x] 3.1 Fetch the upstream history (`git fetch --unshallow` in a scratch clone of `robotframework-agent-plugins`, branch `next`) and diff `plugins/robotcode/skills/robotcode` from the last commit before 2026-11-10 to a6198b2; confirm or correct the P47-P53 rows and changed rows of design D3, and record the outcome in this task's note in the change
  - Note: rf-mcp's checklist (2026-11-11) matches upstream 3a16265 (2026-11-02). Commits since then: 7335cc8 (restructure, no new practice), 3adc5de, c8369eb, 833e4b2, 230ce27, c32a101, 95dcbc0, 3c8cb90, 63bc6bf, a6198b2. P47-P53 confirmed. Changed rows: P29 (a new run is a new session; give the next run's breakpoints to `start`). P19 and P30 already say what upstream now says; P33 has no upstream change (the bare `${x}` print is a robotcode 2.9.0 behaviour, documented in 3.3 without a row change).
- [x] 3.2 Update `references/practices.md`: header names plugin 2.9.0 and commit a6198b2; add rows P47-P53; update P29 as recorded in 3.1; extend `test_every_upstream_practice_is_mapped` to P1-P53 and verify it passes
- [x] 3.3 Document `.set --test/--suite/--global` and typed values in `references/debugging.md`, the bare `${x}` value print in `references/repl-authoring.md`, whole-line message cuts and `message_chars` for summary in `references/results.md`, isolated runners in `references/config-profiles.md`, and project rules first plus resource imports in `references/repl-authoring.md`; add the new key rules to `KEY_RULES` in `test_builtin_skills.py` and verify the skill tests pass
- [x] 3.4 Check `REPL_DOT_COMMANDS` in `runner/send_checks.py` against `.help` of a robotcode 2.9.0 REPL session; add any new command and a test for it, or note that the list is unchanged; verify `test_send_checks.py` passes
  - Note: unchanged; the 39 commands and their aliases equal robotcode 2.9.0's `.help` (with and without `.debug on`).

## 4. Integration

- [x] 4.1 Run the full suite including the e2e REPL and debug tests against the locked 2.9.0, plus ruff and mypy; verify all pass
- [x] 4.2 Run `rf-mcp doctor` in this repository and in a scratch project whose `.venv` holds robotcode 2.9.0.dev230; verify the first reports 2.9.0 as meeting the minimum and the second reports it below 2.9.0 with rf-mcp's robotcode layered onto it
- [x] 4.3 Run `openspec validate robotcode-2-9-0-updates --strict`; verify it is valid

## Workflow follow-up

- `rf_results action="compare"` (practice P47) as its own change.
- Archive this change after review; `repl-web-exploration` and `repl-output-files` are archived first.
