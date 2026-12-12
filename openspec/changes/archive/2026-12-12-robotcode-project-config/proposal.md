# Proposal

## Why

rf-mcp reads a project's robotcode settings itself, and it reads them differently from robotcode. It takes
`pyproject.toml` `[tool.robotcode]`, but robotcode reads `[tool.robot]`, as `docs/CONFIGURATION.md` says. It reads
only the first of `robot.toml`, `.robot.toml` and `pyproject.toml`, while robotcode merges them. It ignores paths set
in profiles, and the user-level `robot.toml` whose default sets `output-dir = "results"`. When rf-mcp finds no `paths`,
it adds `.` to the command line, and a path given on the command line replaces the configured ones. So in a project
that sets `paths` only in `pyproject.toml` or only in a profile, `rf_run`, `rf_discover` and `rf_debug` run or list
the whole project instead of the configured suites.

The same reader decides which output folder exists before a session starts. In a project without `output-dir`, a
REPL session's `${OUTPUT DIR}` is `<root>/results` (checked with robotcode 2.9.0.dev230), but rf-mcp creates no folder,
so Browser's `New Browser` still fails there. That is the failure the earlier output-folder fix was for.

Separately, rf-mcp accepts robotcode from 2.9.0.dev115, but CI tests only the locked 2.9.0.dev230. A project
environment with dev115 to dev229 is used directly although that range is never tested. Dependabot PR #154 raises
the floor in `pyproject.toml` only, so the version check, `rf-mcp doctor` and the install hints would still say dev115.

## What Changes

- In server mode, when the agent gives no `paths`, rf-mcp no longer adds `.`. It passes robotcode's global
  `--default-path .` (`-dp .`) instead, so robotcode decides: the call's paths, else the paths its merged
  configuration and selected profiles give, else the project root. This applies to `rf_run`, every `rf_discover`
  action that takes paths (`tests`, `tasks`, `suites`, `tags`, `metadata`, `all`, `files`), and `rf_debug`
  sessions. robotcode passes the option on to the session process.
- rf-mcp asks robotcode for the settings it needs itself: `robotcode -r <root> [-p <profile>] -f json profiles show`,
  run in the same environment as the call and kept until a config file in the root changes. This replaces its own
  TOML reader. It is used to:
  - create the output folder before a REPL or debug session starts, including robotcode's default `results`;
  - choose the default file for `rf_results action='merge'`. For a project without `output-dir`, this moves from
    `merged.xml` to `results/merged.xml`.
  - decide whether a single `.robot` file in `paths` lies inside the configured paths, for the selection warning,
    which now also takes the call's profile into account.

  A setting robotcode cannot evaluate, such as a failing `expr`, counts as unset.
- The minimum robotcode version becomes 2.9.0.dev230, the version CI tests. It applies to the package requirement,
  the check that decides whether a project's own robotcode is used, the install hints and the docs. `rf-mcp doctor`
  checks against the same minimum instead of only `2.9`. Its text output also shows the environment notes, such as
  which robotcode a project has when rf-mcp layers its own. The hints are derived from one constant, and a test keeps
  `pyproject.toml` and that constant in step. This replaces PR #154.
- The installability job's comment no longer mentions a `prerelease = "allow"` setting that `pyproject.toml` no longer
  has.

Client mode does not change: it still adds no default path. A run there without `paths` in a project without
configured paths remains an error from robotcode.

## Capabilities

### New Capabilities
None.

### Modified Capabilities
- `robotcode-mcp-tools`: adds a requirement that robotcode resolves the project configuration (paths, output folder,
  profiles), with scenarios for `pyproject.toml` `[tool.robot]`, profile paths, no configuration, session output
  folders, the merge default and the selection warning. "Sessions are reloaded by stop and start" gets its doctor
  scenario moved from robotcode 2.9.0.dev214, now below the minimum, to 2.9.0.dev230.
- `hybrid-execution-modes`: "The project's own robotcode is used when supported" names the minimum version
  2.9.0.dev230, and a new requirement says the package requirement, that check, `rf-mcp doctor` and the install
  hints name the same minimum.

## Impact

- `src/robotmcp/runner/cli_runner.py`: `_effective_paths`, `build_global_args`, `default_merge_output`,
  `selection_warning`, `_longnames_for_file`. `_load_project_config`, `configured_paths` and `configured_output_dir`
  are replaced by one cached `profiles show` lookup. The unused `ROBOTCODE_INSTALL_HINT` goes.
- `src/robotmcp/server.py`: `rf_run` and `rf_debug` pass their profile to the selection warning.
- `src/robotmcp/runner/session_runner.py`: `_ensure_output_dir`, and the debug-session paths.
- `src/robotmcp/runner/environment.py` (`MIN_ROBOTCODE`), `src/robotmcp/onboarding/cli.py` (doctor check, hints),
  `pyproject.toml`, `uv.lock`, README, `docs/GETTING_STARTED.md`, `docs/CONFIGURATION.md`, `.github/workflows/ci.yml`.
- Tests: `tests/test_runner.py` (asserts `.`), `tests/test_environment.py` (mocks robotcode versions below dev230),
  `tests/test_session_runner.py` (output folder).
- Behaviour: projects without configured paths still run the root. Projects with `pyproject.toml` `[tool.robot]` or
  profile paths now get their configured suites. Projects without `output-dir` get a `results` folder at session start
  and the merge default under it. A project environment with robotcode below dev230 now gets rf-mcp's robotcode
  layered on its interpreter.
- `-dp` is a hidden robotcode option whose help calls it internal, for the VS Code extension. The design covers what
  happens if it changes.
- After this merges, PR #154 can be closed as superseded.
