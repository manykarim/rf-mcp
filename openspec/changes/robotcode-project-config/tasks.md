# Tasks

## 1. robotcode decides the paths (D1, D5)

- [x] 1.1 In server mode without agent `paths`, emit the global `-dp .` and no positional path for `rf_run`, every path-taking `rf_discover` action (`tests`, `tasks`, `suites`, `tags`, `metadata`, `all`, `files`) and `rf_debug` session start; keep client mode and the `robot-debug --plain` fallback unchanged; update `tests/test_runner.py` (asserts `disc_args[-1] == "."`) and any other command-building test that expects `.`
- [x] 1.2 Add tests that run the locked robotcode through rf-mcp's discover on three temporary projects: `paths` only in `pyproject.toml` `[tool.robot]` plus a stray `.robot` file, `paths` only in a `default-profiles` profile plus a stray file, and no configuration (also `action='tags'`); verify the first two list only the configured suite and the third lists the root's tests and tags
- [x] 1.3 Verify a server-mode `rf_debug` session started without `paths` in the pyproject-only project runs only the configured suite (robotcode passes `-dp` on to the session process)

## 2. Settings rf-mcp uses itself come from robotcode (D2, D3)

- [x] 2.1 Replace `_load_project_config`, `configured_paths`, `_has_configured_paths` and `configured_output_dir` with one lookup on the `CliRunner` instance: run `robotcode -r <root> [-p <effective profile>] -f json profiles show` through `robotcode_command` with `cwd=<root>` and `build_agent_env()`; strip a BOM; accept `output-dir` only as a non-empty string and `paths` as a string or list of non-empty strings; return nothing (logged at info) when the process can't start, exits non-zero, times out after 30 s or prints no JSON object; cache successes only, keyed by root, effective profile, command prefix and `st_size`/`st_mtime_ns` of `pyproject.toml`, `robot.toml` and `.robot.toml`
- [x] 2.2 Use the lookup in `_ensure_output_dir` (session profile; create `<root>/<output-dir>` or the absolute folder), `default_merge_output` (call profile; root-relative `PurePosixPath(output-dir) / "merged.xml"`, preferring a `rebot` table's `output-dir`) and `selection_warning`; add `profile` to `selection_warning` and `_longnames_for_file` (which also gets `-dp .`), and pass it from `rf_run` and `rf_debug` in `server.py`
- [x] 2.3 Rewrite `test_configured_output_dir_follows_the_profile` against the lookup and add cases for robotcode's default `results`, an `expr` folder, a failing `expr` (`{"expr": ...}` in the output, no folder created), `pyproject.toml` `[tool.robot]`, a `rebot` output folder for the merge default, a cache hit, a new lookup after a config edit, no caching after a failure, and invalid TOML; skip tests that expect `results` when the user-level `robot.toml` sets another `output-dir` (platformdirs asks the Windows shell, so the folder can't be redirected through the environment)
- [x] 2.4 Verify the spec scenarios end to end in server mode: a REPL in a project without `output-dir` has `results` created and `${OUTPUT DIR}` naming it; merge without `output_path` writes `results/merged.xml`; the selection warning appears for `paths=["suites/a.robot"]` when `suites` is configured only in `pyproject.toml`, and with `profile="ci"` when it is configured only in `[profiles.ci]`

## 3. Minimum robotcode 2.9.0.dev230 (D4)

- [x] 3.1 Raise the floor to `robotcode[all]>=2.9.0.dev230` in `pyproject.toml` (refresh `uv.lock`) and `MIN_ROBOTCODE`; build the install hints in `onboarding/cli.py` and `environment.py` and the doctor help text from `MIN_ROBOTCODE`; remove the unused `cli_runner.ROBOTCODE_INSTALL_HINT`; update README, `docs/GETTING_STARTED.md` (including the sample doctor output) and `docs/CONFIGURATION.md`
- [x] 3.2 Add a test that the robotcode floor in `pyproject.toml` equals `MIN_ROBOTCODE`
- [x] 3.3 Make doctor's `meets_min_version` use `environment.supported()` on the version from `robotcode --version` (still requiring the `session` subcommands), and print the environment notes in doctor's text output; add tests that 2.9.0-dev.229 fails and 2.9.0-dev.230 passes and that a project `.venv` reporting dev229 is layered with a note naming it
- [x] 3.4 Update the tests in `tests/test_environment.py` and `tests/test_cli_fixes.py` that use robotcode versions below dev230 as supported, and the doctor test for the "Sessions are reloaded by stop and start" scenario, to dev230

## 4. Docs and cleanup

- [x] 4.1 Correct the installability job's comment in `.github/workflows/ci.yml` (no `prerelease = "allow"` in `pyproject.toml`)
- [x] 4.2 Document in `docs/CONFIGURATION.md` that robotcode resolves paths and the output folder (all three files, profiles, user-level config), that the merge default follows the output folder, that a setting robotcode can't evaluate counts as unset, and that edits to the user-level `robot.toml` take effect after a project config change or a restart

## 5. Verification

- [x] 5.1 Run `uv run ruff check .`, `uv run mypy` and `uv run pytest -q`; all pass (ruff and mypy clean; 450 passed, 32 skipped)
- [x] 5.2 Run `openspec validate robotcode-project-config --strict`; it passes

## Workflow follow-up

- Open a PR; after it merges, close PR #154 as superseded (ask before commenting on it), then archive the change with spec sync.
