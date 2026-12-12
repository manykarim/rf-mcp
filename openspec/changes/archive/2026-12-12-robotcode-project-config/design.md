# Design

## Context

The motivation is in proposal.md. The current code:

- `cli_runner._load_project_config(root)` reads the first of `robot.toml` / `.robot.toml`, else
  `pyproject.toml` `[tool.robotcode]`, with tomlkit. Three functions are built on it:
  - `configured_paths` and `_has_configured_paths`, used by `_effective_paths` and `selection_warning`;
  - `configured_output_dir`, used by `session_runner._ensure_output_dir`; it handles profiles, but only for
    `output-dir`;
  - `default_merge_output`.
- `_effective_paths` returns the agent's paths, `[]` in client mode or when configured paths were found, else
  `["."]`. Its callers:
  - `build_discover_args`, for `files` and the listing actions;
  - `build_run_args`;
  - the debug-session start in `session_runner`;
  - the client-mode `robot-debug --plain` fallback, which always passes `mode="client"`.
- robotcode (`robotcode/robot/config/loader.py`, 2.9.0.dev230) loads its configuration in this order:
  1. the user-level `robot.toml`, which it creates with its defaults (`output-dir = "results"`,
     `python-path = ["./lib", "./resources"]`) when it is missing, or those defaults when it can't create it;
  2. `pyproject.toml` `[tool.robot]`;
  3. `robot.toml`;
  4. `.robot.toml`.

  `combine_profiles` then applies the selected profiles, or `default-profiles`. That step:
  - evaluates `enabled` conditions;
  - honours `inherits`, `precedence`, `detached` and the `extend-` settings;
  - writes each profile's `env` into `os.environ`.
- robotcode has a hidden global option `--default-path` / `-dp`. Its help says it is internal, for VS Code: "Default
  path to use if no path is given or defined in a profile". `robotcode robot` and `robotcode discover` read it.
  `robot-debug` hands its run to `robotcode robot`. `session start` passes the global options given on the command
  line to the session process.

Spike, robotcode 2.9.0.dev230, `discover tests` run from the project root:

| project | `-dp .` | no path | rf-mcp today |
|---|---|---|---|
| `pyproject.toml [tool.robot] paths=["suites"]` + stray file | `Suites.A.T` | `Suites.A.T` | appends `.`: whole project |
| no config | root's tests | error "Expected at least 1 argument" | `.`: root's tests |
| `robot.toml` default profile `ci` with `paths=["suites"]` + stray file | `Suites.A.T` | `Suites.A.T` | appends `.`: whole project |

`discover files` behaves the same. `robotcode -f json profiles show` prints the combined result, for example
`{"output-dir":"out1","paths":["suites"]}`. It evaluates `expr` values and applies `default-profiles`, or `-p` instead.
It takes about 1.1 s with the project's robotcode run directly. In a REPL session in a project without any
configuration, `${OUTPUT DIR}` is `<root>/results`, and the folder doesn't exist.

## Goals / Non-Goals

**Goals:**
- robotcode alone decides the paths whenever the agent gives none.
- The output folder and configured paths that rf-mcp uses itself are the ones robotcode reports, for the call's
  root, profile and environment.
- One minimum robotcode version: the one CI tests.

**Non-Goals:**
- Client mode: rf-mcp keeps adding no default path (`hybrid-execution-modes`, "Client-mode paths belong to the client
  machine").
- Reading robotcode configuration in rf-mcp's own process.
- Detecting changes to the user-level `robot.toml` while the server runs.

## Decisions

### D1. `-dp .` instead of rf-mcp's own `.`

In server mode, when the agent gives no `paths`, rf-mcp passes the global options `-dp .` and no positional path. This
applies to `rf_run`, every `rf_discover` action that takes paths (`tests`, `tasks`, `suites`, `tags`, `metadata`,
`all`, `files`), the `discover tests` call behind the selection warning's longname suggestion, and `rf_debug`
sessions. `analyze code`, `doc`, `rebot` and `results` don't read `-dp`, and rf-mcp gives them no default path today
either. robotcode then uses its merged configuration with profiles, and the root only when nothing is configured. That
is the same thing VS Code relies on. In server mode the working directory is the root, so `.` means the root.

Alternatives:
- **Fix the reader** to use `[tool.robot]` and merge the three files. It would still miss profile paths (including
  conditions and `inherits`) and the user-level config. It would also need to keep up with robotcode's config model.
- **Call robotcode's loader in rf-mcp's process.**
  - `combine_profiles` writes into the server's `os.environ`, which every later subprocess inherits.
  - It would also use rf-mcp's robotcode, not the project's.
- **Ask `profiles show` before every call.** That costs about 1.1 s per call, where `-dp` costs nothing.

### D2. One cached `profiles show` lookup for the settings rf-mcp uses itself

rf-mcp needs the resolved `output-dir` and `paths` for three things:
- creating the session output folder;
- the merge default;
- the selection warning.

It gets them with `robotcode -r <root> [-p <profile>] -f json profiles show`, built by the same global-args and
environment code as the call (`robotcode_command`), so the project's robotcode or the layered one answers. It runs
with the root as working directory and `build_agent_env()`, like every other call, because `profiles show` evaluates
`expr` values such as `Path.cwd() / 'out'` without changing directory. A leading BOM is stripped before the JSON is
parsed.

- **Profile:** the profile is the call's effective one: its `profile` argument, else the server's configured profile.
  `-p` replaces `default-profiles`, as it does for the call itself. The selection warning and its `discover tests`
  longname lookup get the call's profile too, so `rf_run` and `rf_debug` pass it on.
- **Values:** robotcode prints a setting it could not evaluate as `{"expr": ...}` and still exits 0. So the lookup
  accepts `output-dir` only as a non-empty string, and `paths` as a string or a list of non-empty strings. Anything
  else counts as unset.
- **Output folder:** the session start creates `<root>/<output-dir>`, or the absolute `output-dir`. The merge default
  stays root-relative, `PurePosixPath(output-dir) / "merged.xml"`, because rebot runs with `--outputdir .` in the root
  and the path is echoed back to the agent. When robotcode reports a `rebot` table with its own `output-dir`, the merge
  default uses that one, since robotcode's `rebot` lets it win.
- **Cache:** results live on the `CliRunner` instance. The key is the root, the effective profile and the environment's
  command prefix, together with `st_size` and `st_mtime_ns` of `pyproject.toml`, `robot.toml` and `.robot.toml` in the
  root. A changed file means a new lookup. Failed lookups are not cached, so a timeout or a repaired `.venv` gets
  retried on the next call.

This replaces `_load_project_config`, `configured_paths`, `_has_configured_paths` and `configured_output_dir`. tomlkit
stays a dependency for the hint loader and the agent config writer.

Alternative: keep the TOML reader for these three uses. That would still differ from robotcode, as D1 explains.

### D3. A failed lookup never fails the call

If `profiles show` can't be started, exits non-zero, times out (30 s) or prints no JSON object, the lookup returns
nothing and logs the reason at info level:
- the session starts without creating a folder;
- the merge default is `merged.xml`;
- the selection warning is skipped.

The call itself runs, and robotcode reports the configuration error there, as it does today.

### D4. Minimum robotcode 2.9.0.dev230 everywhere

- `pyproject.toml` requires `robotcode[all]>=2.9.0.dev230`, and `MIN_ROBOTCODE` is `2.9.0.dev230`.
- The install hints in `onboarding/cli.py` and `environment.py` and the doctor help text are built from
  `MIN_ROBOTCODE`. The unused `cli_runner.ROBOTCODE_INSTALL_HINT` is removed. The README and the docs name dev230,
  including the sample doctor output.
- A test reads `pyproject.toml` and checks that its robotcode floor equals `MIN_ROBOTCODE`. That is the drift PR #154
  would have caused.
- `rf-mcp doctor`'s `meets_min_version` uses `environment.supported()` on the version from `robotcode --version`
  (`2.9.0-dev.230`, which `packaging` reads as `2.9.0.dev230`), in place of today's `(major, minor) >= (2, 9)`. It
  still requires the `session` subcommands.
- Doctor's text output prints the environment notes, which so far appear only in `--json`. One of them names the
  robotcode a project has when rf-mcp layers its own.

This replaces PR #154, which changes only `pyproject.toml`. `-dp` and `profiles show` both exist in dev230, the version
CI tests.

### D5. Client mode and the `robot-debug --plain` fallback stay as they are

Both build client-side commands. Per the existing requirement, they carry no server-derived default path, so no `-dp`
either.

## Risks / Trade-offs

- [`-dp` is hidden and called internal] → VS Code depends on it, so it is unlikely to go away quietly. A test runs
  `discover tests` with the locked robotcode on a project whose paths are set only in `pyproject.toml`, so a lock bump
  that drops or changes `-dp` fails CI. If it ever goes, D1 falls back to the `profiles show` paths, at about 1 s per
  first call.
- [The first session start per root, profile and config state is about 1.1 s slower] → The answer is cached. A REPL or
  debug start already takes several seconds.
- [Projects without `output-dir` now get a `results` folder at session start] → robotcode writes there on any run,
  so the folder appears anyway. It is what `${OUTPUT DIR}` names in the session.
- [The merge default moves from `merged.xml` to `results/merged.xml` in projects without `output-dir`] → It now sits
  next to the result files it merges. An agent that passes `output_path` is not affected.
- [`profiles show` evaluates `expr` and `enabled` conditions] → It runs in robotcode's process in the project
  environment, like every other call rf-mcp makes for that project, and never in the server's process.
- [Edits to the user-level `robot.toml` are not seen until a project file changes or the server restarts] → That file
  rarely changes, and robotcode creates it with defaults. This is a documented non-goal.
- [An `output-dir` expression that depends on the time, which `expr` allows through `datetime`] → The cached value
  can differ from the one the run uses a moment later. rf-mcp would create a folder the run doesn't write to, and the
  merge default would point to the wrong place. This is rare; such projects should pass `output_path`.
- [Tests that expect `results` depend on the user-level `robot.toml` of the machine they run on] → These tests skip
  when that file sets another `output-dir`. The folder can't be redirected for a test: on Windows platformdirs asks
  the shell, not the environment, and with `USERPROFILE` changed robotcode wrote the file into the project instead.
- [A project environment with robotcode dev115 to dev229 is now layered] → The project keeps its own robotcode, and
  rf-mcp runs the tested version on the project interpreter (needs uv, as for any older robotcode). `rf-mcp doctor`
  shows it.

## Migration Plan

No data or config migration. On release, users whose projects set paths in `pyproject.toml` or in profiles get those
paths. The release notes say so, and also note the `results/merged.xml` default and the dev230 minimum. Rollback is
a revert. After merging, close PR #154 as superseded.
