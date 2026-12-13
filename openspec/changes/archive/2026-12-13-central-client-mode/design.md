# Design

## Context

- **Client mode today** (`cli_runner.execute`, `session_runner._execute_session_cmd`):
  - It returns `command`, `shell_command` and an `instruction`, and starts nothing.
  - `run_outcome` returns `None` outside server mode. `parse_console_failures` and the hint engine run only on output
    the server captured itself.
  - `rf_diagnose` takes `error_text` and returns hints only.
- **Failure streaks:** `FailureStreaks` (`server.py`) holds one dict per server process, updated only by server-mode
  `rf_run`.
- **Shell formatting:** `format_cli_command` (`shell_escape.py`) quotes the arguments for PowerShell or bash. It
  prefixes the environment as `$env:X="1";` or `X=1`, and pipes `stdin_lines` for the debug fallback.
- **Identity:** `secure-remote-http` adds `caller_identity()`, which returns `anonymous` without authentication. This
  change is applied after it.
- **robotcode minimum:** `environment.MIN_ROBOTCODE` (2.9.0.dev230).
- **Evidence:** the 2026-12-12 experiments, see proposal.md. Logs are in the session scratchpad under `cmexp/`.

## Goals / Non-Goals

**Goals:**
- A client-mode central server gives the same verdict, failure list, hints and streak nudges as server mode, from the
  output the agent reports, with no new client software.
- Commands for a running container that keep `robotcode session` state, built by the same quoting code as today.

**Non-Goals:**
- **Verifying reported output.** The server parses what it is given. Signing results would need software on the
  client, which this deployment avoids.
- **Starting or managing containers.** rf-mcp only targets a container that is already running.
- **Reading files on the client,** such as `output.xml` or `hints.toml`.

## Decisions

1. **A separate `rf_report` tool,** not an extension of `rf_diagnose` or `rf_results`.
   - `rf_diagnose` answers "what does this error mean". `rf_report` closes a run, with outcome, failures, streaks and
     hints. Different "Use when" descriptions route agents better than one tool with modes.
   - `rf_results` reads result files on the server, and in client mode there are none.
   - **Arguments:**
     - `exit_code` (int) and `output` (str, stdout and stderr as printed);
     - `operation`: `run` (default), `repl` or `debug` (the project's tool schemas reserve the name `kind`);
     - optional `command`, the command that was run. `--dryrun` in it gives the dry-run outcome text.
     - optional `root`, the client's project root as a label for the streak key, and `session_id`.
   - **Response:**
     - `mode: "client"` and `reported_by_client: true`;
     - for `operation="run"`: `outcome` and `failures`;
     - `hints` on failure, and `instruction` for the streak nudge or the next step.
   - The output is not echoed. The agent already has it, and echoing would double the tokens.
   - **Parsing:** `run_outcome` is split into a function of (exit code, stdout, failures, dry run) that both server
     mode and `rf_report` call. `parse_console_failures` is reused as it is. Hints go through the same
     `HintEngine.diagnose` call as `execute` uses. The hint gate comes from the `operation`, as in server mode.
   - **Size:** the server parses at most 2 MB: the first 256 KB and the last 1.75 MB. The totals line and the last
     failures sit at the end of robot's console output. A failure listed only in the skipped middle is missed, and the
     response says that the middle was skipped.
   - **Telemetry:** a `rf_mcp.report` span with `operation=report.<operation>`, `execution_mode=client`, `exit_code`,
     `hints_count`, and the identity set by `secure-remote-http`.

2. **Streaks keyed by (identity, project).**
   - `FailureStreaks` becomes a map from `(caller_identity(), project_key)` to the per-test counts.
   - `project_key` is the resolved root in server mode. In client mode it is the `root` argument as given, or `""`;
     it is a label, not a path on the server.
   - The map keeps at most 1024 keys, dropping the least recently used, so a long-running central server stays
     bounded.
   - Server-mode `rf_run` and `rf_report operation="run"` update the same map. The message text stays as it is today.
   - *Alternative:* keying per MCP session. A developer's agent reconnects often, for example each `codex exec` or
     `claude -p`, and the streak would reset each time. Identity outlives sessions.

3. **Instruction texts, one place.**
   - Client-mode instructions become constants in `cli_runner.py` and `session_runner.py`, built from one helper that
     adds the environment sentence:
     - use robotcode from PATH, `.venv/bin/robotcode`, `.venv\Scripts\robotcode.exe` or `uv run robotcode`;
     - never install or upgrade packages;
     - stop and tell the user if robotcode is missing or older than `MIN_ROBOTCODE`.
   - Both venv paths are always named, because a Linux central server can't know the client's OS. The `shell`
     argument says only which syntax the agent asked for.
   - `rf_run` adds "then call `rf_report` with the exit code and the output". `rf_repl` and `rf_debug` sends add
     "if it failed, call `rf_report` with `operation`". Start responses add "stop the session with `action='stop'` when
     done".
   - The `rf_debug` fallback sentence names the two error texts that allow it, and `robotcode session list`.
   - Server instructions in client mode get a three-line workflow: run the command in the project environment, report
     with `rf_report`, stop sessions. Mentions of `rf_diagnose` for client-mode runs move to `rf_report`.
   - A built-in hint rule `robotcode-too-old` matches `No such command 'session'` and `No such command 'repl'`. It
     says the project's robotcode is older than `MIN_ROBOTCODE`, and that the user must update the project
     environment, not the agent.

4. **Container wrapping inside `format_cli_command`.**
   - **Parsing:** a `container` value parses as `[cli:]name`, where `cli` is `docker` (default), `podman` or
     `wsl-docker`. The name must match `[A-Za-z0-9][A-Za-z0-9_.-]*`, so it needs no quoting and can't inject options.
   - **The argv**, quoted for the client shell:
     - the prefix `docker` or `podman`, or `wsl --exec docker`;
     - then `exec`, with `-i` only when `stdin_lines` are piped;
     - `-e ROBOTCODE_FORCE_AI_AGENT=1 -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8`;
     - `-w <workdir>`, the name, and the robotcode arguments.
   - The shell environment prefix is left out, because it would set the client shell's environment, not the
     container's.
   - **`${x}` reaches robotcode unexpanded:** the client shell sees it single-quoted, and `exec` passes argv without a
     shell inside the container. `wsl --exec` skips the Linux shell that plain `wsl` would use; the experiments
     showed plain `wsl docker` empties `${x}`.
   - **Working folder:** `--container-root` (default `/work`), or the call's `root` when given. In container mode,
     `root` is a path inside the container and is not passed as `-r`. robotcode finds the project from the working
     folder.
   - **Server mode:** in server mode, `container` raises a `ToolError`.
   - *Alternative:* `docker run --rm` per command, with no running container needed. The experiments showed the
     session is lost with the container, so REPL and debug would not work.
   - *Alternative:* separate `container_cli` and `container_root` arguments. That adds two arguments to seven tool
     schemas. The prefix form and a server flag cover the cases seen so far.

## Risks / Trade-offs

- **[Reported output can be wrong or invented]** → It is marked `reported_by_client`, and the docs say so. In the
  experiments, all ten reports matched `output.xml`.
- **[Agents skip `rf_report`]** → The instruction asks for it after every run, and an eval case measures how often
  agents call it. Without it, client mode stays as it is today.
- **[Reporting doubles the tokens of a run's output]** → The response doesn't echo the output. Recommending
  `--console dotted` or a summary-only form can come later if the evals show the cost matters.
- **[Failures in the skipped middle of a huge output are missed]** → The response says that the middle was skipped,
  and the outcome line still comes from the totals.
- **[Streak state grows with developers × projects]** → It is limited to 1024 keys, least recently used dropped.
- **[Containers whose project is mounted elsewhere than `/work`]** → `--container-root` on the server, or `root` per
  call.
- **[Podman and WSL differences]** → The REPL check from the experiments becomes a manual verification task for Docker
  in WSL. Podman is covered by a unit test of the command only.

## Migration Plan

- No configuration is needed. Existing client-mode users see new instruction texts and can ignore `rf_report`.
- Streaks change from one per server to one per caller and project. On stdio, the caller is always `anonymous`, so
  local use doesn't change.
- **Rollback:** the previous version.
