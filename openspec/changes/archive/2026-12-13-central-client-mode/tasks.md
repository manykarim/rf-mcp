# Tasks

Apply after `secure-remote-http` (`caller_identity()`, client-mode lock) and `fix-command-and-hint-bugs` (batched
PowerShell commands).

## 1. Shared parsing and keyed streaks

- [x] 1.1 Split `run_outcome` into a function of exit code, stdout, failures and dry run, used by server-mode
  `rf_run`. Verify: the existing `rf_run` outcome tests in `tests/test_server_tools.py` and `tests/test_runner.py`
  pass unchanged.
- [x] 1.2 Key `FailureStreaks` by `(caller_identity(), project_key)`:
  - `project_key` is the resolved root in server mode, and the `root` argument or `""` in client mode;
  - at most 1024 keys, least recently used dropped.
  Verify with unit tests:
  - the existing third-failure message is unchanged;
  - two identities don't share counts, and two projects of one identity don't share counts;
  - the 1025th key drops the oldest.

## 2. rf_report

- [x] 2.1 Add `rf_report` in `server.py`:
  - arguments `exit_code`, `output`, `operation` (`run`, `repl`, `debug`), and optional `command`, `root` and
    `session_id`;
  - a "Use when" description of at most 600 characters naming the mistake of skipping it after a client-mode run;
  - the response: `mode`, `reported_by_client`, `outcome` and `failures` for runs, `hints` on failure, and
    `instruction`; no copy of the output;
  - a `rf_mcp.report` span.
  Verify: `tests/test_tool_reference.py` lists the tool, and its description passes the length and "Use when" checks.
- [x] 2.2 Parse at most 2 MB of output: the first 256 KB and the last 1.75 MB, with a `note` when the middle is
  skipped. Verify with a unit test: a 5 MB output with the totals at the end gives the right outcome and the note.
- [x] 2.3 Tests in `tests/test_server_tools.py`, with console outputs captured from real robotcode runs (the round-3
  outputs in the scratchpad are the model):
  - a failing run gives the outcome, failures and hints, and no echoed output;
  - a passing run gives `PASS: …` with no hints;
  - `--dryrun` in `command` gives the dry-run outcome;
  - a failed REPL send gets the same hints as the server-mode `rf_repl` for the same output;
  - three failing reports of one test give the streak instruction;
  - two identities (fake access tokens) keep separate streaks;
  - a rule in a `--hints-file` matches a reported output.

## 3. Client-mode instructions and hints

- [x] 3.1 Move the client-mode instruction texts in `cli_runner.py` and `session_runner.py` to constants built by one
  helper:
  - the environment sentence (PATH, `.venv/bin/robotcode`, `.venv\Scripts\robotcode.exe`, `uv run robotcode`; never
    install or upgrade; stop and tell the user when robotcode is missing or older than `MIN_ROBOTCODE`);
  - the `rf_report` request after runs and failed sends;
  - the stop request after starts;
  - the fallback rule naming `Can't create the files of the session`, `No session '<id>' is open` and
    `robotcode session list`.
  Verify with unit tests that check each client-mode response of `rf_run`, `rf_repl` and `rf_debug` for these
  sentences.
- [x] 3.2 Update `build_server_instructions` (`skills/provider.py`) for client mode with the three-step workflow, and
  replace the client-mode `rf_diagnose` mentions with `rf_report`. Verify: `tests/test_skills_provider.py`, or the
  server-instructions test, checks the client-mode text.
- [x] 3.3 Add the built-in hint `robotcode-too-old` for `No such command 'session'` and `No such command 'repl'`.
  Verify: a test in `tests/test_hints.py` gets the hint for both texts, and the hint names `MIN_ROBOTCODE` and tells
  the agent not to install.

## 4. Container target

- [x] 4.1 Add `--container-root` (default `/work`, `RF_MCP_CONTAINER_ROOT`) to `ServerConfig`. Verify with a test in
  `tests/test_config.py`.
- [x] 4.2 Parse `container` as `[docker|podman|wsl-docker:]name`, and reject names outside
  `[A-Za-z0-9][A-Za-z0-9_.-]*`. In `format_cli_command`, build the `exec` argv: the CLI prefix, `-i` only with stdin
  lines, `-e` for the three variables, `-w` with the working folder, then the name and the robotcode arguments. Quote
  it for the client shell with no environment prefix. Verify with unit tests in `tests/test_shell_roundtrip.py`:
  - the PowerShell and bash forms for each prefix;
  - the debug fallback with `-i` and piped lines;
  - `${x}` single-quoted;
  - an invalid name rejected.
- [x] 4.3 Add the `container` argument to `rf_discover`, `rf_analyze`, `rf_doc`, `rf_run`, `rf_results`, `rf_repl`
  and `rf_debug`:
  - in client mode, pass it to the command formatting, and use `root` as the in-container working folder instead of
    `-r`;
  - in server mode, raise a `ToolError`.
  Verify with tests in `tests/test_server_tools.py` for a client-mode command per tool and the server-mode error.
- [x] 4.4 Round-trip test, skipped when no Docker is available: start a `python:3.12-slim` container with
  `robotcode[all]` and a mounted fixture project, run the generated `rf_repl` start, two dependent sends and the stop
  through the shell, and check that `${y}` equals `${x}` reversed. Run it locally once with Docker in WSL through
  `wsl-docker:`.

## 5. Documentation

- [x] 5.1 Add a "Central server" section to `docs/CONFIGURATION.md`:
  - the deployment (`--mode client` with `--tokens-file` or JWT);
  - the workflow (command, `rf_report`, stop);
  - per agent, what the 2026-12-12 experiments found: runs and live sessions in Claude Code, OpenCode and Copilot;
    one-shot debugging in Antigravity and in sandboxed Codex; live sessions in Codex without its sandbox;
  - that reported results are the agent's report.
  Verify: the docs test (if one checks links and examples) passes, and the section names `rf_report`.
- [x] 5.2 Add a container section to `docs/DOCKER.md`:
  - a minimal image with `robotcode[all]` and the project's libraries;
  - `docker run -d --name rf-shop -v "$PWD:/work" -w /work <image> sleep infinity` and a compose service;
  - `container="rf-shop"`, `podman:` and `wsl-docker:`;
  - why `docker run --rm` loses sessions.
  Verify: the commands in the section were run once, as in 4.4.
- [x] 5.3 Add `rf_report` and the `container` argument to `docs/MCP_TOOLS.md`. Verify:
  `tests/test_tool_reference.py` passes.

## 6. Verification

- [x] 6.1 Run the full test suite, `ruff` and `mypy src`.
- [x] 6.2 Repeat the round-3 setup with the new server: a central server in client mode in WSL with a tokens file,
  five agents, and robotcode in each project's `.venv`. Check against the round-3 baseline:
  - each agent calls `rf_report` after its run, and the response has the outcome and failures;
  - no agent installs packages when robotcode is not on PATH;
  - sessions are stopped at the end;
  - a debug run uses the fallback only after a closed session is shown;
  - a third failing report gives the streak nudge, per developer.
- [x] 6.3 Add an eval case to the coding-agent eval harness: a client-mode run task that checks for an `rf_report`
  call after the run, and for no package-install command in the transcript. Verify: the case runs in the harness
  for at least one Claude and one Codex model.
